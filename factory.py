"""
CircuitVision Benchmark — Synthetic Resistor-Network Generator & Renderer (Member A).

Generates deterministic resistor-network schematics (series-parallel trees and
Wheatstone-style bridges), solves them using two independent solvers
(recursive reduction / MNA nodal analysis / KVL fundamental-cycle mesh analysis),
renders orthogonal schematics in IEEE (zigzag) or IEC (rectangle) styles with
exact rendered-bounding-box collision checks, applies controlled visual
degradations with a non-OCR proxy legibility gate, and emits tasks.jsonl +
meta.jsonl + legibility_report.csv.

Core invariant: Answers are computed strictly from the circuit netlist/tree,
never from rendered image pixels.
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import re
from collections import deque
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageFilter
import yaml


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

QUESTION_TYPES = (
    "count",
    "value",
    "parallel",
    "series",
    "equivalent_resistance",
    "remove_one",
)

BRIDGE_VALID_TYPES = (
    "count",
    "value",
    "equivalent_resistance",
    "remove_one",
)

DIFFICULTIES = ("easy", "medium", "hard")
CONDITIONS = ("clean", "rotated", "noisy", "lowres")
STYLES = ("ieee", "iec")

DIFFICULTY_COUNTS = {
    "easy": (3, 4),
    "medium": (5, 7),
    "hard": (8, 10),
}

DEFAULT_CONFIG: dict[str, Any] = {
    "generation": {
        "n": 30,
        "seed": 1,
        "out_dir": "data",
        "bridge_fraction": 0.20,
        "include_balanced_question": False,
        "source_voltages_v": [5, 9, 12, 15, 24],
        "resistor_values_ohm": [
            10, 22, 33, 47, 68,
            100, 150, 220, 330, 470, 680,
            1000, 1500, 2200, 3300, 4700, 6800, 10000,
        ],
    },
    "rendering": {
        "style": "mix",
        "dpi": 150,
        "base_font_size": 11.0,
        "min_font_size": 8.5,
        "canvas_padding_units": 1.4,
        "unit_scale_px": 48.0,
        "line_width": 1.8,
        "max_layout_attempts": 6,
    },
    "degradation": {
        "severity": "mild",
        "presets": {
            "mild": {
                "rotated_min_deg": 5.0,
                "rotated_max_deg": 18.0,
                "rotated_flip_prob": 0.15,
                "noisy_gaussian_std": 12.0,
                "noisy_sp_prob": 0.004,
                "noisy_blur_radius": 0.55,
                "noisy_jpeg_quality": 72,
                "lowres_scale": 0.55,
                "lowres_upscale_back": True,
            },
            "moderate": {
                "rotated_min_deg": 8.0,
                "rotated_max_deg": 22.0,
                "rotated_flip_prob": 0.25,
                "noisy_gaussian_std": 22.0,
                "noisy_sp_prob": 0.012,
                "noisy_blur_radius": 0.85,
                "noisy_jpeg_quality": 52,
                "lowres_scale": 0.42,
                "lowres_upscale_back": True,
            },
        },
    },
    "legibility": {
        "min_text_height_px": 9.0,
        "min_contrast": 0.35,
        "min_snr": 3.5,
        "max_severity_stepdowns": 4,
    },
}


class LayoutError(RuntimeError):
    """Raised when a circuit layout cannot be rendered without collisions."""


# ---------------------------------------------------------------------------
# Configuration & Formatting Helpers
# ---------------------------------------------------------------------------

def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_config(config_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load YAML configuration merged over DEFAULT_CONFIG."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config_path is not None:
        p = Path(config_path)
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                user_cfg = yaml.safe_load(f) or {}
            cfg = _deep_merge(cfg, user_cfg)
    return cfg


def format_resistance(ohms: float) -> str:
    """Format a resistance value in Ohms into a clean label string (Ohm / kOhm)."""
    if ohms >= 1000.0:
        kval = ohms / 1000.0
        if abs(kval - round(kval)) < 1e-9:
            return f"{int(round(kval))} kOhm"
        return f"{kval:.2f}".rstrip("0").rstrip(".") + " kOhm"
    if abs(ohms - round(ohms)) < 1e-9:
        return f"{int(round(ohms))} Ohm"
    return f"{ohms:.2f}".rstrip("0").rstrip(".") + " Ohm"


def _spawn_rng(seed: Optional[int], rng: Optional[np.random.Generator]) -> np.random.Generator:
    """Return a numpy Generator from rng or seed without touching global RNG."""
    if rng is not None:
        return rng
    if seed is not None:
        return np.random.default_rng(int(seed))
    return np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Circuit Generation (Series-Parallel Trees & Wheatstone Bridges)
# ---------------------------------------------------------------------------

def _partition_count(total: int, parts: int, rng: np.random.Generator) -> list[int]:
    """Randomly partition `total` into `parts` positive integers >= 1."""
    if parts == 1:
        return [total]
    cuts = sorted(rng.choice(np.arange(1, total), size=parts - 1, replace=False).tolist())
    bounds = [0] + cuts + [total]
    return [bounds[i + 1] - bounds[i] for i in range(parts)]


def _build_sp_ast(
    count: int,
    kind_hint: str,
    rng: np.random.Generator,
    max_depth: int = 3,
    depth: int = 0,
) -> dict[str, Any]:
    """Recursively build a series-parallel AST with alternating node kinds."""
    if count == 1:
        return {"kind": "R"}

    if depth >= max_depth:
        num_children = count
    else:
        max_k = min(3 if kind_hint == "parallel" else 4, count)
        num_children = int(rng.integers(2, max_k + 1))

    sizes = _partition_count(count, num_children, rng)
    next_kind = "parallel" if kind_hint == "series" else "series"

    children: list[dict[str, Any]] = []
    for sz in sizes:
        child = _build_sp_ast(sz, next_kind, rng, max_depth=max_depth, depth=depth + 1)
        # Flatten consecutive same-kind nodes so AST siblinghood == electrical directness
        if child["kind"] == kind_hint:
            children.extend(child["children"])
        else:
            children.append(child)

    return {"kind": kind_hint, "children": children}


def _assign_sp_labels_and_netlist(
    node: dict[str, Any],
    n_start: str,
    n_end: str,
    resistors_out: list[dict[str, Any]],
    values_pool: list[float],
    rng: np.random.Generator,
    counter: list[int],
    node_counter: list[int],
) -> None:
    """Assign R1..Rk labels, values, and explicit netlist nodes to an SP tree."""
    kind = node["kind"]
    if kind == "R":
        idx = counter[0]
        counter[0] += 1
        label = f"R{idx}"
        val = float(values_pool[int(rng.integers(0, len(values_pool)))])
        node["label"] = label
        node["resistance_ohm"] = val
        node["display"] = format_resistance(val)
        node["n1"] = n_start
        node["n2"] = n_end
        resistors_out.append({
            "label": label,
            "n1": n_start,
            "n2": n_end,
            "resistance_ohm": val,
            "display": node["display"],
        })
        return

    children = node["children"]
    if kind == "parallel":
        for ch in children:
            _assign_sp_labels_and_netlist(
                ch, n_start, n_end, resistors_out, values_pool, rng, counter, node_counter
            )
    elif kind == "series":
        pts = [n_start]
        for _ in range(len(children) - 1):
            node_counter[0] += 1
            pts.append(f"N{node_counter[0]}")
        pts.append(n_end)
        for i, ch in enumerate(children):
            _assign_sp_labels_and_netlist(
                ch, pts[i], pts[i + 1], resistors_out, values_pool, rng, counter, node_counter
            )
    else:
        raise ValueError(f"Unknown AST node kind: {kind}")


def _ast_has_direct_pair(node: dict[str, Any], target_kind: str) -> bool:
    """Return True if any node of `target_kind` has >= 2 direct leaf resistor children."""
    if node["kind"] == "R":
        return False
    leaf_children = [ch for ch in node["children"] if ch["kind"] == "R"]
    if node["kind"] == target_kind and len(leaf_children) >= 2:
        return True
    return any(_ast_has_direct_pair(ch, target_kind) for ch in node["children"])


def _ast_has_parallel(node: dict[str, Any]) -> bool:
    """Return True if the AST contains at least one parallel node."""
    if node["kind"] == "R":
        return False
    if node["kind"] == "parallel":
        return True
    return any(_ast_has_parallel(ch) for ch in node["children"])


def _generate_sp_circuit(
    difficulty: str,
    rng: np.random.Generator,
    cfg: dict[str, Any],
    require_parallel: bool = False,
    require_series: bool = False,
    require_removable: bool = False,
) -> dict[str, Any]:
    """Generate a series-parallel circuit matching structural constraints."""
    lo, hi = DIFFICULTY_COUNTS[difficulty]
    values_pool = [float(v) for v in cfg["generation"]["resistor_values_ohm"]]
    voltages = cfg["generation"]["source_voltages_v"]

    for _ in range(100):
        count = int(rng.integers(lo, hi + 1))
        root_kind = "parallel" if (require_parallel and count <= 4) else str(rng.choice(["series", "parallel"]))
        tree = _build_sp_ast(count, root_kind, rng, max_depth=3)

        if require_parallel and not _ast_has_direct_pair(tree, "parallel"):
            continue
        if require_series and not _ast_has_direct_pair(tree, "series"):
            continue
        if require_removable and not _ast_has_parallel(tree):
            continue

        resistors: list[dict[str, Any]] = []
        _assign_sp_labels_and_netlist(
            tree, "A", "B", resistors, values_pool, rng, counter=[1], node_counter=[0]
        )
        nodes = sorted({r["n1"] for r in resistors} | {r["n2"] for r in resistors})
        source_v = int(voltages[int(rng.integers(0, len(voltages)))])
        return {
            "topology": "series_parallel",
            "difficulty": difficulty,
            "resistor_count": len(resistors),
            "source_voltage_v": source_v,
            "terminals": ["A", "B"],
            "nodes": nodes,
            "resistors": resistors,
            "tree": tree,
            "bridge_spec": None,
        }

    raise RuntimeError(
        f"Could not generate SP circuit for difficulty={difficulty} "
        f"(require_parallel={require_parallel}, require_series={require_series}, "
        f"require_removable={require_removable})"
    )


def _generate_bridge_circuit(
    difficulty: str,
    rng: np.random.Generator,
    cfg: dict[str, Any],
    force_balanced: Optional[bool] = None,
) -> dict[str, Any]:
    """
    Generate a Wheatstone-bridge topology circuit (5 core resistors + optional
    series leads and outer parallel branches up to the difficulty's max count).
    """
    if difficulty == "easy":
        # Bridge requires at least 5 resistors; bump minimum to 5 if explicitly requested
        lo, hi = 5, 5
    else:
        lo, hi = DIFFICULTY_COUNTS[difficulty]

    total = int(rng.integers(max(5, lo), hi + 1))
    extra = total - 5
    values_pool = [float(v) for v in cfg["generation"]["resistor_values_ohm"]]
    voltages = cfg["generation"]["source_voltages_v"]

    def pick_val() -> float:
        return float(values_pool[int(rng.integers(0, len(values_pool)))])

    # Partition extra resistors among left_series (0..2), right_series (0..2), parallel_branches
    n_left = 0
    n_right = 0
    parallel_counts: list[int] = []

    rem = extra
    if rem > 0:
        n_left = int(rng.integers(0, min(2, rem) + 1))
        rem -= n_left
    if rem > 0:
        n_right = int(rng.integers(0, min(2, rem) + 1))
        rem -= n_right
    while rem > 0:
        branch_len = int(rng.integers(1, min(2, rem) + 1))
        parallel_counts.append(branch_len)
        rem -= branch_len

    node_counter = [0]

    def new_node() -> str:
        node_counter[0] += 1
        return f"N{node_counter[0]}"

    resistors: list[dict[str, Any]] = []
    r_counter = [1]

    def add_res(n1: str, n2: str, val: Optional[float] = None) -> dict[str, Any]:
        idx = r_counter[0]
        r_counter[0] += 1
        v = pick_val() if val is None else float(val)
        item = {
            "label": f"R{idx}",
            "n1": n1,
            "n2": n2,
            "resistance_ohm": v,
            "display": format_resistance(v),
        }
        resistors.append(item)
        return item

    # Determine bridge entry/exit nodes
    n_left_bridge = "A" if n_left == 0 else new_node()
    n_right_bridge = "B" if n_right == 0 else new_node()
    n_top = new_node()
    n_bot = new_node()

    # Left series chain A -> n_left_bridge
    left_series: list[dict[str, Any]] = []
    if n_left > 0:
        pts = ["A"] + [new_node() for _ in range(n_left - 1)] + [n_left_bridge]
        for i in range(n_left):
            left_series.append(add_res(pts[i], pts[i + 1]))

    # Core 5 bridge resistors
    if force_balanced is True:
        v_tl = pick_val()
        v_bl = pick_val()
        scale = float(rng.choice([1.0, 2.0, 0.5]))
        v_tr = v_tl * scale
        v_br = v_bl * scale
        # Ensure clean displayable values by falling back to equal ratios if fractional < 1 Ohm
        if v_tr < 1.0 or v_br < 1.0:
            v_tr, v_br = v_tl, v_bl
        r_tl = add_res(n_left_bridge, n_top, v_tl)
        r_tr = add_res(n_top, n_right_bridge, v_tr)
        r_bl = add_res(n_left_bridge, n_bot, v_bl)
        r_br = add_res(n_bot, n_right_bridge, v_br)
        r_mid = add_res(n_top, n_bot)
    else:
        r_tl = add_res(n_left_bridge, n_top)
        r_tr = add_res(n_top, n_right_bridge)
        r_bl = add_res(n_left_bridge, n_bot)
        r_br = add_res(n_bot, n_right_bridge)
        r_mid = add_res(n_top, n_bot)
        if force_balanced is False and abs(r_tl["resistance_ohm"] * r_br["resistance_ohm"] - r_tr["resistance_ohm"] * r_bl["resistance_ohm"]) < 1e-9:
            # Perturb one arm slightly so bridge is guaranteed unbalanced
            alts = [v for v in values_pool if abs(v - r_br["resistance_ohm"]) > 1e-6]
            if alts:
                new_v = float(alts[int(rng.integers(0, len(alts)))])
                r_br["resistance_ohm"] = new_v
                r_br["display"] = format_resistance(new_v)

    # Extra parallel branches across n_left_bridge -- n_right_bridge
    parallel_branches: list[list[dict[str, Any]]] = []
    for blen in parallel_counts:
        pts = [n_left_bridge] + [new_node() for _ in range(blen - 1)] + [n_right_bridge]
        branch = [add_res(pts[i], pts[i + 1]) for i in range(blen)]
        parallel_branches.append(branch)

    # Right series chain n_right_bridge -> B
    right_series: list[dict[str, Any]] = []
    if n_right > 0:
        pts = [n_right_bridge] + [new_node() for _ in range(n_right - 1)] + ["B"]
        for i in range(n_right):
            right_series.append(add_res(pts[i], pts[i + 1]))

    nodes = sorted({r["n1"] for r in resistors} | {r["n2"] for r in resistors})
    source_v = int(voltages[int(rng.integers(0, len(voltages)))])
    bridge_spec = {
        "left_node": n_left_bridge,
        "right_node": n_right_bridge,
        "top_node": n_top,
        "bot_node": n_bot,
        "left_series": [r["label"] for r in left_series],
        "right_series": [r["label"] for r in right_series],
        "core": {
            "tl": r_tl["label"],
            "tr": r_tr["label"],
            "bl": r_bl["label"],
            "br": r_br["label"],
            "bridge": r_mid["label"],
        },
        "parallel_branches": [[r["label"] for r in br] for br in parallel_branches],
    }

    return {
        "topology": "bridge",
        "difficulty": difficulty,
        "resistor_count": len(resistors),
        "source_voltage_v": source_v,
        "terminals": ["A", "B"],
        "nodes": nodes,
        "resistors": resistors,
        "tree": None,
        "bridge_spec": bridge_spec,
    }


def generate_circuit(
    difficulty: str = "medium",
    topology: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
    config: Optional[dict[str, Any]] = None,
    require_parallel: bool = False,
    require_series: bool = False,
    require_removable: bool = False,
    force_balanced: Optional[bool] = None,
) -> dict[str, Any]:
    """
    Generate a resistor-network circuit dictionary containing both its structured
    representation (AST tree or bridge_spec) and an explicit netlist.
    """
    cfg = config if config is not None else load_config()
    rng_obj = _spawn_rng(seed, rng)

    if topology is None:
        bf = float(cfg["generation"].get("bridge_fraction", 0.20))
        if difficulty in ("medium", "hard") and rng_obj.random() < bf:
            topology = "bridge"
        else:
            topology = "series_parallel"

    if topology == "bridge":
        return _generate_bridge_circuit(difficulty, rng_obj, cfg, force_balanced=force_balanced)
    if topology == "series_parallel":
        return _generate_sp_circuit(
            difficulty,
            rng_obj,
            cfg,
            require_parallel=require_parallel,
            require_series=require_series,
            require_removable=require_removable,
        )
    raise ValueError(f"Unknown topology: {topology}")


# ---------------------------------------------------------------------------
# Independent Circuit Solvers
# ---------------------------------------------------------------------------

def _solve_sp_node(node: dict[str, Any]) -> float:
    """Recursive series/parallel reduction helper on an SP AST."""
    kind = node["kind"]
    if kind == "R":
        return float(node["resistance_ohm"])
    child_vals = [_solve_sp_node(ch) for ch in node["children"]]
    if kind == "series":
        return float(sum(child_vals))
    if kind == "parallel":
        return float(1.0 / sum(1.0 / v for v in child_vals))
    raise ValueError(f"Unknown node kind: {kind}")


def solve_recursive(circuit: dict[str, Any]) -> float:
    """
    Solve equivalent resistance via recursive series-parallel tree reduction.

    Raises ValueError on non-series-parallel (bridge) topologies.
    """
    if circuit.get("topology") != "series_parallel" or circuit.get("tree") is None:
        raise ValueError(
            "solve_recursive cannot solve non-series-parallel (bridge) topology; "
            "use solve_nodal or solve_mesh."
        )
    return _solve_sp_node(circuit["tree"])


def _active_component_resistors(
    circuit: dict[str, Any],
    open_label: Optional[str] = None,
) -> tuple[list[dict[str, Any]], set[str], bool]:
    """
    Filter out an optional open-circuited resistor and find the connected
    component containing terminal A. Returns (active_resistors, comp_nodes, b_reached).
    """
    edges = [r for r in circuit["resistors"] if r["label"] != open_label]
    adj: dict[str, list[str]] = {}
    for r in edges:
        adj.setdefault(r["n1"], []).append(r["n2"])
        adj.setdefault(r["n2"], []).append(r["n1"])

    term_a, term_b = circuit.get("terminals", ["A", "B"])
    visited: set[str] = {term_a}
    q = deque([term_a])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, []):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)

    b_reached = term_b in visited
    comp_edges = [r for r in edges if r["n1"] in visited and r["n2"] in visited]
    return comp_edges, visited, b_reached


def solve_nodal(circuit: dict[str, Any], open_label: Optional[str] = None) -> float:
    """
    Solve equivalent resistance between terminals A and B via Modified Nodal
    Analysis (KCL conductance matrix G * V = I, injecting 1 A into A with B grounded).

    Works for arbitrary topologies (series-parallel and bridge), and optionally
    supports opening one named resistor (`open_label`).
    """
    comp_edges, comp_nodes, b_reached = _active_component_resistors(circuit, open_label=open_label)
    term_a, term_b = circuit.get("terminals", ["A", "B"])
    if not b_reached or term_a == term_b:
        return float("inf")

    unknown_nodes = sorted(n for n in comp_nodes if n != term_b)
    idx_map = {n: i for i, n in enumerate(unknown_nodes)}
    n_dim = len(unknown_nodes)

    G = np.zeros((n_dim, n_dim), dtype=np.float64)
    for r in comp_edges:
        g = 1.0 / float(r["resistance_ohm"])
        u, v = r["n1"], r["n2"]
        if u != term_b:
            iu = idx_map[u]
            G[iu, iu] += g
        if v != term_b:
            iv = idx_map[v]
            G[iv, iv] += g
        if u != term_b and v != term_b:
            iu, iv = idx_map[u], idx_map[v]
            G[iu, iv] -= g
            G[iv, iu] -= g

    I_vec = np.zeros(n_dim, dtype=np.float64)
    I_vec[idx_map[term_a]] = 1.0
    V_vec = np.linalg.solve(G, I_vec)
    return float(V_vec[idx_map[term_a]])


def solve_mesh(circuit: dict[str, Any], open_label: Optional[str] = None) -> float:
    """
    Independent KVL solver using fundamental-cycle mesh current analysis.

    Builds a spanning tree T_R of the active resistor component, attaches a
    virtual 1 V source chord from terminal B to terminal A, assembles the
    symmetric positive-definite loop resistance matrix R_loop = B diag(R) B^T,
    and solves R_loop * I_loop = E_loop to obtain R_eq = 1 / I_source.
    """
    comp_edges, comp_nodes, b_reached = _active_component_resistors(circuit, open_label=open_label)
    term_a, term_b = circuit.get("terminals", ["A", "B"])
    if not b_reached or term_a == term_b:
        return float("inf")

    # Build a spanning tree of comp_nodes over comp_edges
    parent: dict[str, Optional[tuple[str, int, int]]] = {term_a: None}
    depth: dict[str, int] = {term_a: 0}
    adj: dict[str, list[tuple[str, int, int]]] = {}
    for e_idx, r in enumerate(comp_edges):
        # orientation +1 means traversing edge from n1 -> n2
        adj.setdefault(r["n1"], []).append((r["n2"], e_idx, +1))
        adj.setdefault(r["n2"], []).append((r["n1"], e_idx, -1))

    tree_edge_flags = [False] * len(comp_edges)
    q = deque([term_a])
    while q:
        u = q.popleft()
        for v, e_idx, sign in adj.get(u, []):
            if v not in parent:
                parent[v] = (u, e_idx, sign)
                depth[v] = depth[u] + 1
                tree_edge_flags[e_idx] = True
                q.append(v)

    def tree_path(u_start: str, v_end: str) -> list[tuple[int, int]]:
        """Return signed edges [(edge_idx, dir_sign)] along unique tree path u_start -> v_end."""
        up_steps: list[tuple[int, int]] = []
        down_steps: list[tuple[int, int]] = []
        u, v = u_start, v_end
        while depth[u] > depth[v]:
            p_node, e_idx, sign = parent[u]  # type: ignore[misc]
            # parent[u] traversed p_node -> u with `sign`, so u -> p_node is `-sign`
            up_steps.append((e_idx, -sign))
            u = p_node
        while depth[v] > depth[u]:
            p_node, e_idx, sign = parent[v]  # type: ignore[misc]
            down_steps.append((e_idx, sign))
            v = p_node
        while u != v:
            pu, eu, su = parent[u]  # type: ignore[misc]
            pv, ev, sv = parent[v]  # type: ignore[misc]
            up_steps.append((eu, -su))
            down_steps.append((ev, sv))
            u, v = pu, pv
        return up_steps + down_steps[::-1]

    # Each chord defines one loop; last loop is the virtual 1 V source chord (B -> A)
    chord_indices = [i for i, in_t in enumerate(tree_edge_flags) if not in_t]
    n_res = len(comp_edges)
    n_loops = len(chord_indices) + 1
    B = np.zeros((n_loops, n_res), dtype=np.float64)

    for l_idx, c_idx in enumerate(chord_indices):
        r = comp_edges[c_idx]
        # Loop goes n1 -> n2 via chord, then n2 -> n1 via tree
        B[l_idx, c_idx] = 1.0
        for e_idx, sgn in tree_path(r["n2"], r["n1"]):
            B[l_idx, e_idx] += sgn

    # Source loop: virtual source pushes from B -> A, returns A -> B through tree
    src_loop = n_loops - 1
    for e_idx, sgn in tree_path(term_a, term_b):
        B[src_loop, e_idx] += sgn

    R_diag = np.array([float(r["resistance_ohm"]) for r in comp_edges], dtype=np.float64)
    R_loop = (B * R_diag) @ B.T
    E_vec = np.zeros(n_loops, dtype=np.float64)
    E_vec[src_loop] = 1.0

    I_loop = np.linalg.solve(R_loop, E_vec)
    i_src = float(I_loop[src_loop])
    if abs(i_src) < 1e-18:
        return float("inf")
    return 1.0 / i_src


def verify_dual_solvers(
    circuit: dict[str, Any],
    open_label: Optional[str] = None,
    rel_tol: float = 1e-9,
) -> dict[str, Any]:
    """
    Verify two independent solvers agree within `rel_tol` relative error.

    For series_parallel (without open_label): compares solve_recursive and solve_nodal
    (and also cross-checks solve_mesh). For bridge or open_label subcircuits:
    compares solve_nodal and solve_mesh.
    """
    r_nodal = solve_nodal(circuit, open_label=open_label)
    if circuit["topology"] == "series_parallel" and open_label is None:
        r_second = solve_recursive(circuit)
        method = "recursive_vs_nodal"
    else:
        r_second = solve_mesh(circuit, open_label=open_label)
        method = "mesh_vs_nodal"

    if math.isinf(r_nodal) and math.isinf(r_second):
        rel_diff = 0.0
    elif math.isinf(r_nodal) or math.isinf(r_second):
        rel_diff = float("inf")
    else:
        denom = max(abs(r_nodal), abs(r_second), 1e-12)
        rel_diff = abs(r_nodal - r_second) / denom

    if rel_diff > rel_tol:
        raise AssertionError(
            f"Solver disagreement ({method}): nodal={r_nodal}, second={r_second}, rel_diff={rel_diff}"
        )

    return {
        "method": method,
        "solve_nodal_ohm": r_nodal,
        "solve_secondary_ohm": r_second,
        "rel_diff": rel_diff,
    }


# ---------------------------------------------------------------------------
# Orthogonal Layout Engine, Styles (IEEE & IEC), and Collision Detection
# ---------------------------------------------------------------------------

def _measure_sp_box(node: dict[str, Any], res_len: float, h_gap: float, v_gap: float, branch_pad: float) -> None:
    """Annotate every AST node with logical layout dimensions (w, h, y_mid_offset)."""
    kind = node["kind"]
    if kind == "R":
        node["_w"] = res_len
        node["_h"] = 1.25  # Vertical envelope covering resistor body + label space
        node["_ym"] = 0.625
        return

    for ch in node["children"]:
        _measure_sp_box(ch, res_len, h_gap, v_gap, branch_pad)

    if kind == "series":
        node["_w"] = sum(ch["_w"] for ch in node["children"]) + h_gap * (len(node["children"]) - 1)
        top_above = max(ch["_h"] - ch["_ym"] for ch in node["children"])
        bot_below = max(ch["_ym"] for ch in node["children"])
        node["_h"] = top_above + bot_below
        node["_ym"] = bot_below
    elif kind == "parallel":
        max_cw = max(ch["_w"] for ch in node["children"])
        node["_w"] = max_cw + 2.0 * branch_pad
        total_h = sum(ch["_h"] for ch in node["children"]) + v_gap * (len(node["children"]) - 1)
        node["_h"] = total_h
        # Anchor parallel rail midline at midpoint between first and last branch midlines
        y_curs = total_h
        mids: list[float] = []
        for ch in node["children"]:
            y_bot_ch = y_curs - ch["_h"]
            mids.append(y_bot_ch + ch["_ym"])
            y_curs = y_bot_ch - v_gap
        node["_ym"] = 0.5 * (mids[0] + mids[-1])
        node["_branch_mids"] = mids


def _place_sp_elements(
    node: dict[str, Any],
    x0: float,
    y_mid: float,
    wires: list[tuple[tuple[float, float], tuple[float, float]]],
    res_specs: list[dict[str, Any]],
    h_gap: float,
    v_gap: float,
    branch_pad: float,
    default_side: int = 1,
) -> None:
    """Recursively emit orthogonal wires and resistor placements for an SP AST."""
    kind = node["kind"]
    if kind == "R":
        p1 = (x0, y_mid)
        p2 = (x0 + node["_w"], y_mid)
        res_specs.append({
            "label": node["label"],
            "display": node["display"],
            "p1": p1,
            "p2": p2,
            "default_side": default_side,
            "kind": "horizontal",
        })
        return

    if kind == "series":
        cur_x = x0
        for idx, ch in enumerate(node["children"]):
            ch_side = 1 if (idx % 2 == 0) else -1
            _place_sp_elements(ch, cur_x, y_mid, wires, res_specs, h_gap, v_gap, branch_pad, default_side=ch_side)
            end_x = cur_x + ch["_w"]
            if idx < len(node["children"]) - 1:
                wires.append(((end_x, y_mid), (end_x + h_gap, y_mid)))
                cur_x = end_x + h_gap
        return

    if kind == "parallel":
        x_rail_l = x0 + 0.35 * branch_pad
        x_rail_r = x0 + node["_w"] - 0.35 * branch_pad
        wires.append(((x0, y_mid), (x_rail_l, y_mid)))
        wires.append(((x_rail_r, y_mid), (x0 + node["_w"], y_mid)))

        y_box_bot = y_mid - node["_ym"]
        mids = [y_box_bot + m for m in node["_branch_mids"]]

        # Vertical rails split at branch junctions so degree-3+ junction detection is exact
        rail_ys = sorted(set([y_mid] + mids))
        for i in range(len(rail_ys) - 1):
            wires.append(((x_rail_l, rail_ys[i]), (x_rail_l, rail_ys[i + 1])))
            wires.append(((x_rail_r, rail_ys[i]), (x_rail_r, rail_ys[i + 1])))

        inner_w = node["_w"] - 2.0 * branch_pad
        n_br = len(node["children"])
        for b_idx, (ch, br_y) in enumerate(zip(node["children"], mids)):
            pad_each = 0.5 * (inner_w - ch["_w"])
            ch_x0 = x0 + branch_pad + pad_each
            wires.append(((x_rail_l, br_y), (ch_x0, br_y)))
            wires.append(((ch_x0 + ch["_w"], br_y), (x_rail_r, br_y)))
            # Top branch prefers label above (+1), bottom branch prefers label below (-1)
            br_side = -1 if (b_idx == n_br - 1 and n_br >= 2) else 1
            _place_sp_elements(ch, ch_x0, br_y, wires, res_specs, h_gap, v_gap, branch_pad, default_side=br_side)


def _compute_junctions(
    wires: list[tuple[tuple[float, float], tuple[float, float]]],
    res_specs: list[dict[str, Any]],
) -> list[tuple[float, float, int]]:
    """
    Identify junction coordinates where 3 or more wire/component segments meet.
    Also splits any wire segment that passes through an endpoint of another segment.
    """
    def rpt(p: tuple[float, float]) -> tuple[float, float]:
        return (round(p[0], 4), round(p[1], 4))

    deg: dict[tuple[float, float], int] = {}
    for p1, p2 in wires:
        a, b = rpt(p1), rpt(p2)
        if a == b:
            continue
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1

    for rs in res_specs:
        a, b = rpt(rs["p1"]), rpt(rs["p2"])
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1

    return [(pt[0], pt[1], d) for pt, d in sorted(deg.items()) if d >= 3]


def _build_schematic_geometry(
    circuit: dict[str, Any],
    spacing_scale: float = 1.0,
) -> dict[str, Any]:
    """
    Build deterministic logical coordinates for all wires, resistors, junctions,
    terminals A/B, and the bottom-rail DC voltage source.
    """
    res_len = 3.0 * spacing_scale
    h_gap = 0.85 * spacing_scale
    v_gap = 1.05 * spacing_scale
    branch_pad = 1.55 * spacing_scale

    wires: list[tuple[tuple[float, float], tuple[float, float]]] = []
    res_specs: list[dict[str, Any]] = []
    res_lookup = {r["label"]: r for r in circuit["resistors"]}

    if circuit["topology"] == "series_parallel":
        tree = copy.deepcopy(circuit["tree"])
        _measure_sp_box(tree, res_len, h_gap, v_gap, branch_pad)
        net_x0 = 0.0
        net_w = tree["_w"]
        net_y_mid = 0.0
        _place_sp_elements(tree, net_x0, net_y_mid, wires, res_specs, h_gap, v_gap, branch_pad)
        y_top_content = net_y_mid + (tree["_h"] - tree["_ym"])
        y_bot_content = net_y_mid - tree["_ym"]
    else:
        bspec = circuit["bridge_spec"]
        cur_x = 0.0
        y0 = 0.0

        # Left series resistors (alternate above/below labels)
        for s_idx, lbl in enumerate(bspec["left_series"]):
            r = res_lookup[lbl]
            p1 = (cur_x, y0)
            p2 = (cur_x + res_len, y0)
            res_specs.append({
                "label": r["label"],
                "display": r["display"],
                "p1": p1,
                "p2": p2,
                "default_side": 1 if s_idx % 2 == 0 else -1,
                "kind": "horizontal",
            })
            cur_x += res_len
            wires.append(((cur_x, y0), (cur_x + h_gap, y0)))
            cur_x += h_gap

        xL = cur_x
        diag_half_w = 5.2 * spacing_scale
        diamond_h = 2.9 * spacing_scale
        xM = xL + diag_half_w
        xR = xM + diag_half_w

        # Core 5 diamond resistors
        core = bspec["core"]
        core_defs = [
            (core["tl"], (xL, y0), (xM, y0 + diamond_h), +1, "diag_tl"),
            (core["tr"], (xM, y0 + diamond_h), (xR, y0), +1, "diag_tr"),
            (core["bl"], (xL, y0), (xM, y0 - diamond_h), -1, "diag_bl"),
            (core["br"], (xM, y0 - diamond_h), (xR, y0), -1, "diag_br"),
            (core["bridge"], (xM, y0 + diamond_h), (xM, y0 - diamond_h), -1, "vertical_bridge"),
        ]
        for lbl, p1, p2, side, rkind in core_defs:
            r = res_lookup[lbl]
            res_specs.append({
                "label": r["label"],
                "display": r["display"],
                "p1": p1,
                "p2": p2,
                "default_side": side,
                "kind": rkind,
            })

        y_top_content = y0 + diamond_h + 0.9 * spacing_scale
        y_bot_content = y0 - diamond_h - 0.9 * spacing_scale

        # Optional extra parallel branches below the diamond between xL and xR
        par_branches = bspec["parallel_branches"]
        if par_branches:
            rail_ys = [y0]
            cur_br_y = y0 - diamond_h - 1.35 * spacing_scale
            for br in par_branches:
                rail_ys.append(cur_br_y)
                n_br = len(br)
                span = xR - xL
                seg_w = res_len * n_br + h_gap * (n_br - 1)
                pad_lr = 0.5 * (span - seg_w)
                wires.append(((xL, cur_br_y), (xL + pad_lr, cur_br_y)))
                bx = xL + pad_lr
                for i, lbl in enumerate(br):
                    r = res_lookup[lbl]
                    res_specs.append({
                        "label": r["label"],
                        "display": r["display"],
                        "p1": (bx, cur_br_y),
                        "p2": (bx + res_len, cur_br_y),
                        "default_side": 1,
                        "kind": "horizontal",
                    })
                    bx += res_len
                    if i < n_br - 1:
                        wires.append(((bx, cur_br_y), (bx + h_gap, cur_br_y)))
                        bx += h_gap
                wires.append(((bx, cur_br_y), (xR, cur_br_y)))
                cur_br_y -= 1.35 * spacing_scale

            # Connect vertical rails from y0 down through each parallel branch
            rail_ys_sorted = sorted(rail_ys)
            for i in range(len(rail_ys_sorted) - 1):
                wires.append(((xL, rail_ys_sorted[i]), (xL, rail_ys_sorted[i + 1])))
                wires.append(((xR, rail_ys_sorted[i]), (xR, rail_ys_sorted[i + 1])))
            y_bot_content = rail_ys_sorted[0] - 0.75 * spacing_scale

        # Right series resistors (alternate above/below labels)
        cur_x = xR
        for s_idx, lbl in enumerate(bspec["right_series"]):
            wires.append(((cur_x, y0), (cur_x + h_gap, y0)))
            cur_x += h_gap
            r = res_lookup[lbl]
            res_specs.append({
                "label": r["label"],
                "display": r["display"],
                "p1": (cur_x, y0),
                "p2": (cur_x + res_len, y0),
                "default_side": 1 if s_idx % 2 == 0 else -1,
                "kind": "horizontal",
            })
            cur_x += res_len

        net_x0 = 0.0
        net_w = cur_x
        net_y_mid = y0

    # Outer source loop connecting terminal A (left) and terminal B (right)
    stub = 0.95 * spacing_scale
    x_term_a = net_x0 - stub
    x_term_b = net_x0 + net_w + stub
    y_source = y_bot_content - 1.35 * spacing_scale

    # Terminal leads from network to A and B
    wires.append(((x_term_a, net_y_mid), (net_x0, net_y_mid)))
    wires.append(((net_x0 + net_w, net_y_mid), (x_term_b, net_y_mid)))

    # Vertical drops down to source rail
    wires.append(((x_term_a, net_y_mid), (x_term_a, y_source)))
    wires.append(((x_term_b, net_y_mid), (x_term_b, y_source)))

    # Bottom rail leaving gap in the middle for the battery symbol
    x_src_mid = 0.5 * (x_term_a + x_term_b)
    src_gap = 0.55 * spacing_scale
    wires.append(((x_term_a, y_source), (x_src_mid - src_gap, y_source)))
    wires.append(((x_src_mid + src_gap, y_source), (x_term_b, y_source)))

    junctions = _compute_junctions(wires, res_specs)

    return {
        "wires": wires,
        "resistors": res_specs,
        "junctions": junctions,
        "terminal_a": (x_term_a, net_y_mid),
        "terminal_b": (x_term_b, net_y_mid),
        "source_pos": (x_src_mid, y_source),
        "source_gap": src_gap,
        "source_voltage_v": circuit["source_voltage_v"],
        "bounds": (
            x_term_a - 0.85 * spacing_scale,
            y_source - 1.15 * spacing_scale,
            x_term_b + 0.85 * spacing_scale,
            y_top_content + 0.85 * spacing_scale,
        ),
    }


def _seg_intersects_box(
    p1: tuple[float, float],
    p2: tuple[float, float],
    box: tuple[float, float, float, float],
) -> bool:
    """Liang-Barsky line segment vs axis-aligned bounding box intersection."""
    x0, y0, x1, y1 = box
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    p = (-dx, dx, -dy, dy)
    q = (p1[0] - x0, x1 - p1[0], p1[1] - y0, y1 - p1[1])
    t0, t1 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-12:
            if qi < 0.0:
                return False
        else:
            t = qi / pi
            if pi < 0.0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 <= t1


def _box_to_poly(b: tuple[float, float, float, float], margin: float = 0.0) -> list[tuple[float, float]]:
    """Convert an AABB (x0, y0, x1, y1) expanded by `margin` into a 4-corner polygon."""
    x0, y0, x1, y1 = b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _polys_overlap(
    poly1: list[tuple[float, float]],
    poly2: list[tuple[float, float]],
) -> bool:
    """Separating Axis Theorem (SAT) overlap test for two convex polygons."""
    for poly in (poly1, poly2):
        n = len(poly)
        for i in range(n):
            p1 = poly[i]
            p2 = poly[(i + 1) % n]
            ax, ay = -(p2[1] - p1[1]), p2[0] - p1[0]
            norm = math.hypot(ax, ay)
            if norm < 1e-12:
                continue
            ax /= norm
            ay /= norm
            p1_vals = [q[0] * ax + q[1] * ay for q in poly1]
            p2_vals = [q[0] * ax + q[1] * ay for q in poly2]
            if max(p1_vals) <= min(p2_vals) or max(p2_vals) <= min(p1_vals):
                return False
    return True


def _boxes_overlap(
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
    margin: float = 1.5,
) -> bool:
    """Return True if two AABBs overlap when expanded by `margin` pixels."""
    return not (
        b1[2] + margin <= b2[0]
        or b2[2] + margin <= b1[0]
        or b1[3] + margin <= b2[1]
        or b2[3] + margin <= b1[1]
    )


def _segments_properly_cross(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if two segments cross strictly in their interiors."""
    def cross(o: tuple[float, float], p: tuple[float, float], q: tuple[float, float]) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1 = cross(b1, b2, a1)
    d2 = cross(b1, b2, a2)
    d3 = cross(a1, a2, b1)
    d4 = cross(a1, a2, b2)
    eps = 1e-6
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    )


def check_layout(layout: dict[str, Any]) -> list[str]:
    """
    Verify rendered schematic geometry has zero collisions or clipping:
    - All labels and components inside canvas bounds
    - No label-label, label-component, or label-wire overlaps
    - No component-component or non-attached wire-component overlaps
    - No un-dotted wire-wire crossings
    Returns a list of human-readable problem descriptions (empty == valid).
    """
    problems: list[str] = []
    W, H = layout["canvas_size"]
    pad = 4.0

    label_boxes: list[tuple[str, tuple[float, float, float, float]]] = layout["label_boxes"]
    comp_boxes: list[tuple[str, tuple[float, float, float, float]]] = layout["component_boxes"]
    comp_polys: dict[str, list[tuple[float, float]]] = layout.get("component_polys", {})
    wire_segs: list[tuple[tuple[float, float], tuple[float, float], Optional[str]]] = layout["wire_segments"]

    # 1. Canvas bounds
    for name, box in label_boxes:
        if box[0] < pad or box[1] < pad or box[2] > W - pad or box[3] > H - pad:
            problems.append(f"out_of_bounds:label:{name}")
    for name, box in comp_boxes:
        if box[0] < pad or box[1] < pad or box[2] > W - pad or box[3] > H - pad:
            problems.append(f"out_of_bounds:component:{name}")

    # 2. Label-Label
    for i in range(len(label_boxes)):
        n1, b1 = label_boxes[i]
        for j in range(i + 1, len(label_boxes)):
            n2, b2 = label_boxes[j]
            if _boxes_overlap(b1, b2, margin=2.0):
                problems.append(f"label_label:{n1}<->{n2}")

    # 3. Label-Component (use exact oriented polygon via SAT when available)
    for ln, lb in label_boxes:
        lb_poly = _box_to_poly(lb, margin=2.0)
        for cn, cb in comp_boxes:
            if cn in comp_polys:
                if _polys_overlap(lb_poly, comp_polys[cn]):
                    problems.append(f"label_component:{ln}<->{cn}")
            elif _boxes_overlap(lb, cb, margin=2.0):
                problems.append(f"label_component:{ln}<->{cn}")

    # 4. Label-Wire
    for ln, lb in label_boxes:
        padded_lb = (lb[0] - 2.0, lb[1] - 2.0, lb[2] + 2.0, lb[3] + 2.0)
        for p1, p2, _owner in wire_segs:
            if _seg_intersects_box(p1, p2, padded_lb):
                problems.append(f"label_wire:{ln}")
                break

    # 5. Component-Component
    for i in range(len(comp_boxes)):
        n1, b1 = comp_boxes[i]
        for j in range(i + 1, len(comp_boxes)):
            n2, b2 = comp_boxes[j]
            if _boxes_overlap(b1, b2, margin=2.0):
                problems.append(f"component_component:{n1}<->{n2}")

    # 6. Wire-Component (excluding lead wires owned by that component, and terminal nodes)
    for cn, cb in comp_boxes:
        if cn.startswith("term_"):
            continue
        shrunk_cb = (cb[0] + 1.5, cb[1] + 1.5, cb[2] - 1.5, cb[3] - 1.5)
        if shrunk_cb[2] <= shrunk_cb[0] or shrunk_cb[3] <= shrunk_cb[1]:
            shrunk_cb = cb
        for p1, p2, owner in wire_segs:
            if owner == cn:
                continue
            if _seg_intersects_box(p1, p2, shrunk_cb):
                problems.append(f"wire_component:{cn}")
                break

    # 7. Un-dotted wire crossings
    for i in range(len(wire_segs)):
        a1, a2, _ = wire_segs[i]
        for j in range(i + 1, len(wire_segs)):
            b1, b2, _ = wire_segs[j]
            if _segments_properly_cross(a1, a2, b1, b2):
                problems.append(f"wire_crossing:{i}<->{j}")

    return problems


def _draw_resistor_symbol(
    ax: Any,
    p1: tuple[float, float],
    p2: tuple[float, float],
    style: str,
    body_len: float,
    body_hw: float,
    lw: float,
) -> tuple[tuple[float, float], tuple[float, float], list[tuple[float, float]]]:
    """
    Draw a resistor between logical points p1 and p2 in IEEE (zigzag) or IEC
    (rectangle) style, returning lead endpoints (c1, c2) and body polygon points.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux

    lead_len = 0.5 * (dist - body_len)
    c1 = (p1[0] + lead_len * ux, p1[1] + lead_len * uy)
    c2 = (p2[0] - lead_len * ux, p2[1] - lead_len * uy)

    # Draw lead wires only outside the resistor body
    ax.plot([p1[0], c1[0]], [p1[1], c1[1]], color="black", linewidth=lw, solid_capstyle="round", zorder=2)
    ax.plot([c2[0], p2[0]], [c2[1], p2[1]], color="black", linewidth=lw, solid_capstyle="round", zorder=2)

    if style == "ieee":
        n_peaks = 6
        pts = [c1]
        for k in range(1, n_peaks + 1):
            frac = (k - 0.5) / n_peaks
            amp = body_hw if (k % 2 == 1) else -body_hw
            px = c1[0] + frac * body_len * ux + amp * nx
            py = c1[1] + frac * body_len * uy + amp * ny
            pts.append((px, py))
        pts.append(c2)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="black", linewidth=lw, solid_joinstyle="miter", zorder=3)
    elif style == "iec":
        corners = [
            (c1[0] + body_hw * nx, c1[1] + body_hw * ny),
            (c2[0] + body_hw * nx, c2[1] + body_hw * ny),
            (c2[0] - body_hw * nx, c2[1] - body_hw * ny),
            (c1[0] - body_hw * nx, c1[1] - body_hw * ny),
        ]
        patch = Polygon(
            corners,
            closed=True,
            facecolor="white",
            edgecolor="black",
            linewidth=lw,
            zorder=3,
        )
        ax.add_patch(patch)
    else:
        raise ValueError(f"Unknown style: {style}")

    corners_bbox = [
        (c1[0] + body_hw * nx, c1[1] + body_hw * ny),
        (c2[0] + body_hw * nx, c2[1] + body_hw * ny),
        (c2[0] - body_hw * nx, c2[1] - body_hw * ny),
        (c1[0] - body_hw * nx, c1[1] - body_hw * ny),
    ]
    return c1, c2, corners_bbox


def _label_candidate_pose(
    rs: dict[str, Any],
    cand_idx: int,
    spacing_scale: float,
) -> tuple[float, float, str, str]:
    """Compute (x, y, ha, va) for resistor label placement candidate `cand_idx`."""
    p1, p2 = rs["p1"], rs["p2"]
    mx = 0.5 * (p1[0] + p2[0])
    my = 0.5 * (p1[1] + p2[1])
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux

    # Candidate progression: side flip -> extra normal offset -> tangent shift
    side_mult = 1 if cand_idx % 2 == 0 else -1
    side = rs["default_side"] * side_mult
    tier = cand_idx // 2
    n_off = (0.42 if tier == 0 else 0.62) * spacing_scale
    t_off = (0.30 * spacing_scale) if tier >= 2 else 0.0
    if tier == 3:
        t_off = -0.30 * spacing_scale

    kind = rs["kind"]
    if kind == "horizontal":
        lx = mx + t_off
        ly = my + side * n_off
        ha = "center"
        va = "bottom" if side > 0 else "top"
        return lx, ly, ha, va

    if kind == "vertical_bridge":
        # +x is inside right half of diamond; -x is inside left half
        x_dir = 1.0 if side < 0 else -1.0
        lx = mx + x_dir * (0.34 if tier == 0 else 0.48) * spacing_scale
        ly = my + t_off
        ha = "left" if x_dir > 0 else "right"
        va = "center"
        return lx, ly, ha, va

    # Diagonal bridge arms: always keep outward from diamond interior,
    # keeping labels on the outward normal and shifted slightly toward apex xM
    # so bl/br labels stay clear of both diagonal arms and vertical rails.
    outward = rs["default_side"]
    n_dists = (0.56, 0.72, 0.60, 0.78, 0.64, 0.84, 0.68, 0.90)
    apex_dir = 1.0 if kind in ("diag_tl", "diag_bl") else -1.0
    if kind in ("diag_bl", "diag_br"):
        t_shifts = (0.85, 1.00, 0.70, 1.15, 0.50, 1.25, 0.30, 1.35)
    else:
        t_shifts = (0.05, 0.05, 0.30, 0.30, -0.15, -0.15, 0.55, 0.55)
    idx_c = min(cand_idx, len(n_dists) - 1)
    n_off_d = n_dists[idx_c] * spacing_scale
    t_off_d = apex_dir * t_shifts[idx_c] * spacing_scale

    lx = mx + outward * (n_off_d * nx) + t_off_d * ux
    ly = my + outward * (n_off_d * ny) + t_off_d * uy
    nx_dir = outward * nx
    ny_dir = outward * ny
    ha = "right" if nx_dir < -0.1 else ("left" if nx_dir > 0.1 else "center")
    va = "bottom" if ny_dir > 0.1 else ("top" if ny_dir < -0.1 else "center")
    return lx, ly, ha, va


def _render_once(
    circuit: dict[str, Any],
    style: str,
    spacing_scale: float,
    font_size: float,
    label_cands: dict[str, int],
    cfg: dict[str, Any],
) -> tuple[Image.Image, dict[str, Any], list[str]]:
    """Render one trial layout and return (PIL Image, layout_meta, collision_problems)."""
    rcfg = cfg["rendering"]
    dpi = int(rcfg["dpi"])
    px_per_unit = float(rcfg["unit_scale_px"])
    lw = float(rcfg["line_width"])
    pad_u = float(rcfg["canvas_padding_units"])

    geom = _build_schematic_geometry(circuit, spacing_scale=spacing_scale)
    bx0, by0, bx1, by1 = geom["bounds"]
    x_min, y_min = bx0 - pad_u, by0 - pad_u
    x_max, y_max = bx1 + pad_u, by1 + pad_u

    w_u = x_max - x_min
    h_u = y_max - y_min
    w_px = int(round(w_u * px_per_unit))
    h_px = int(round(h_u * px_per_unit))
    # Ensure exact integer pixel canvas size
    w_in = w_px / dpi
    h_in = h_px / dpi

    fig = Figure(figsize=(w_in, h_in), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_facecolor("white")
    ax.axis("off")

    def to_pil_px(x_u: float, y_u: float) -> tuple[float, float]:
        xp = (x_u - x_min) / w_u * w_px
        yp_bl = (y_u - y_min) / h_u * h_px
        return (xp, h_px - yp_bl)

    wire_segments_px: list[tuple[tuple[float, float], tuple[float, float], Optional[str]]] = []

    # 1. Draw main interconnecting wires
    for p1, p2 in geom["wires"]:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=lw, solid_capstyle="round", zorder=2)
        wire_segments_px.append((to_pil_px(*p1), to_pil_px(*p2), None))

    # 2. Draw resistors & collect component body boxes + label artists
    body_len = 1.25 * spacing_scale
    body_hw = 0.24 * spacing_scale
    comp_boxes_px: list[tuple[str, tuple[float, float, float, float]]] = []
    comp_polys_px: dict[str, list[tuple[float, float]]] = {}
    text_artists: list[tuple[str, Any, bool]] = []  # (name, artist, is_value_label)

    for rs in geom["resistors"]:
        c1, c2, poly = _draw_resistor_symbol(ax, rs["p1"], rs["p2"], style, body_len, body_hw, lw)
        wire_segments_px.append((to_pil_px(*rs["p1"]), to_pil_px(*c1), rs["label"]))
        wire_segments_px.append((to_pil_px(*c2), to_pil_px(*rs["p2"]), rs["label"]))

        poly_px = [to_pil_px(px, py) for px, py in poly]
        xs = [p[0] for p in poly_px]
        ys = [p[1] for p in poly_px]
        comp_boxes_px.append((rs["label"], (min(xs), min(ys), max(xs), max(ys))))
        comp_polys_px[rs["label"]] = poly_px

        c_idx = label_cands.get(rs["label"], 0)
        lx, ly, ha, va = _label_candidate_pose(rs, c_idx, spacing_scale)
        txt = ax.text(
            lx,
            ly,
            f"{rs['label']} = {rs['display']}",
            fontsize=font_size,
            fontweight="normal",
            color="black",
            ha=ha,
            va=va,
            zorder=5,
        )
        text_artists.append((rs["label"], txt, True))

    # 3. Draw junction dots (only degree >= 3)
    for jx, jy, _deg in geom["junctions"]:
        dot = Circle((jx, jy), radius=0.085 * spacing_scale, facecolor="black", edgecolor="black", zorder=4)
        ax.add_patch(dot)

    # 4. Draw terminals A and B (open circles + bold labels)
    term_r = 0.11 * spacing_scale
    for tname, tpos in (("A", geom["terminal_a"]), ("B", geom["terminal_b"])):
        circ = Circle(tpos, radius=term_r, facecolor="white", edgecolor="black", linewidth=lw, zorder=5)
        ax.add_patch(circ)
        offset_x = -0.25 * spacing_scale if tname == "A" else 0.25 * spacing_scale
        ha = "right" if tname == "A" else "left"
        txt = ax.text(
            tpos[0] + offset_x,
            tpos[1] + 0.20 * spacing_scale,
            tname,
            fontsize=font_size + 1.0,
            fontweight="bold",
            color="black",
            ha=ha,
            va="bottom",
            zorder=5,
        )
        text_artists.append((f"term_{tname}", txt, False))
        px, py = to_pil_px(*tpos)
        r_px = term_r / w_u * w_px
        comp_boxes_px.append((f"term_{tname}", (px - r_px, py - r_px, px + r_px, py + r_px)))

    # 5. Draw DC Voltage Source on bottom rail
    sx, sy = geom["source_pos"]
    sgap = geom["source_gap"]
    plate_sep = 0.22 * spacing_scale
    long_h = 0.48 * spacing_scale
    short_h = 0.25 * spacing_scale
    x_pos = sx - 0.5 * plate_sep
    x_neg = sx + 0.5 * plate_sep

    # Lead wires into source plates
    ax.plot([sx - sgap, x_pos], [sy, sy], color="black", linewidth=lw, zorder=2)
    ax.plot([x_neg, sx + sgap], [sy, sy], color="black", linewidth=lw, zorder=2)
    wire_segments_px.append((to_pil_px(sx - sgap, sy), to_pil_px(x_pos, sy), "Vs"))
    wire_segments_px.append((to_pil_px(x_neg, sy), to_pil_px(sx + sgap, sy), "Vs"))

    # Long (+) plate and thick short (-) plate
    ax.plot([x_pos, x_pos], [sy - long_h, sy + long_h], color="black", linewidth=lw, zorder=3)
    ax.plot([x_neg, x_neg], [sy - short_h, sy + short_h], color="black", linewidth=lw * 1.9, zorder=3)

    # Polarity markers + voltage label
    ax.text(x_pos - 0.16 * spacing_scale, sy + 0.28 * spacing_scale, "+", fontsize=max(8.0, font_size - 1.5), ha="right", va="bottom", color="black", zorder=5)
    ax.text(x_neg + 0.16 * spacing_scale, sy + 0.28 * spacing_scale, "-", fontsize=max(8.0, font_size - 1.5), ha="left", va="bottom", color="black", zorder=5)
    vs_txt = ax.text(
        sx,
        sy - long_h - 0.22 * spacing_scale,
        f"Vs = {geom['source_voltage_v']} V",
        fontsize=font_size,
        fontweight="normal",
        color="black",
        ha="center",
        va="top",
        zorder=5,
    )
    text_artists.append(("Vs", vs_txt, True))
    p_s1 = to_pil_px(x_pos - 0.08 * spacing_scale, sy + long_h)
    p_s2 = to_pil_px(x_neg + 0.08 * spacing_scale, sy - long_h)
    comp_boxes_px.append(("Vs", (min(p_s1[0], p_s2[0]), min(p_s1[1], p_s2[1]), max(p_s1[0], p_s2[0]), max(p_s1[1], p_s2[1]))))

    # Draw canvas to measure exact rendered text bounding boxes
    canvas.draw()
    renderer = canvas.get_renderer()

    label_boxes_px: list[tuple[str, tuple[float, float, float, float]]] = []
    value_label_boxes: list[dict[str, Any]] = []

    for name, txt, is_val in text_artists:
        bbox = txt.get_window_extent(renderer=renderer)
        # Convert matplotlib bottom-left pixel coords to PIL top-left pixel coords
        x0_p = float(bbox.x0)
        x1_p = float(bbox.x1)
        y0_p = float(h_px - bbox.y1)
        y1_p = float(h_px - bbox.y0)
        box_tup = (x0_p, y0_p, x1_p, y1_p)
        label_boxes_px.append((name, box_tup))
        if is_val:
            value_label_boxes.append({
                "name": name,
                "bbox": box_tup,
                "font_size_pt": float(font_size),
                "cap_height_px": float(font_size * dpi / 72.0),
            })

    rgba = np.asarray(canvas.buffer_rgba())
    pil_img = Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")

    layout_meta = {
        "canvas_size": (pil_img.width, pil_img.height),
        "dpi": dpi,
        "style": style,
        "font_size_pt": float(font_size),
        "spacing_scale": float(spacing_scale),
        "label_boxes": label_boxes_px,
        "value_label_boxes": value_label_boxes,
        "component_boxes": comp_boxes_px,
        "component_polys": comp_polys_px,
        "wire_segments": wire_segments_px,
        "junctions": geom["junctions"],
    }
    problems = check_layout(layout_meta)
    return pil_img, layout_meta, problems


def render(
    circuit: dict[str, Any],
    style: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """
    Render a circuit schematic to a crisp RGB PIL Image with automatic collision
    resolution (flip label -> shift label -> enlarge canvas spacing -> shrink font).

    Raises LayoutError if zero-collision layout cannot be achieved within bounds.
    """
    cfg = config if config is not None else load_config()
    rcfg = cfg["rendering"]
    chosen_style = style if style is not None else str(rcfg["style"])
    if chosen_style == "mix":
        rng_obj = _spawn_rng(seed, rng)
        chosen_style = STYLES[int(rng_obj.integers(0, 2))]
    if chosen_style not in STYLES:
        raise ValueError(f"Unsupported drawing style: {chosen_style}")

    base_font = float(rcfg["base_font_size"])
    min_font = float(rcfg["min_font_size"])

    label_cands: dict[str, int] = {r["label"]: 0 for r in circuit["resistors"]}
    relayout_steps = 0
    font_shrinks = 0
    canvas_scales = 0

    # Fix hierarchy:
    # 1. Enlarge canvas spacing if needed; inside each spacing level try label flips/offsets
    # 2. Shrink font down to min_font_size if still colliding
    font_sizes = [base_font]
    f = base_font - 0.5
    while f >= min_font - 1e-6:
        font_sizes.append(round(f, 2))
        f -= 0.5

    spacing_levels = [1.0, 1.18, 1.38]

    for f_idx, fsize in enumerate(font_sizes):
        if f_idx > 0:
            font_shrinks += 1
        for s_idx, sp in enumerate(spacing_levels):
            if s_idx > 0 and f_idx == 0:
                canvas_scales += 1
            # Reset candidate offsets for each spacing/font pass
            cands = dict(label_cands)
            for _pass in range(8):
                img, layout_meta, problems = _render_once(
                    circuit, chosen_style, sp, fsize, cands, cfg
                )
                if not problems:
                    layout_meta["layout_stats"] = {
                        "relayout_steps": relayout_steps,
                        "canvas_scales": canvas_scales,
                        "font_shrinks": font_shrinks,
                        "final_font_size_pt": fsize,
                        "final_spacing_scale": sp,
                    }
                    return img, layout_meta

                # Identify colliding resistor labels and advance their placement candidate
                bumped = False
                for prob in problems:
                    for r in circuit["resistors"]:
                        lbl = r["label"]
                        if f":{lbl}" in prob or f">{lbl}" in prob:
                            if cands[lbl] < 7:
                                cands[lbl] += 1
                                bumped = True
                relayout_steps += 1
                if not bumped:
                    break

    raise LayoutError(f"Could not resolve layout collisions for circuit: last problems={problems}")


# ---------------------------------------------------------------------------
# Visual Degradation & Non-OCR Proxy Legibility Gate
# ---------------------------------------------------------------------------

def _transform_box_rotated(
    box: tuple[float, float, float, float],
    w_orig: int,
    h_orig: int,
    w_rot: int,
    h_rot: int,
    angle_ccw_deg: float,
) -> tuple[float, float, float, float]:
    """Transform an axis-aligned bbox through PIL rotate(angle, expand=True)."""
    x0, y0, x1, y1 = box
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    th = math.radians(angle_ccw_deg)
    cos_t, sin_t = math.cos(th), math.sin(th)
    cx0, cy0 = w_orig / 2.0, h_orig / 2.0
    cx1, cy1 = w_rot / 2.0, h_rot / 2.0
    xs: list[float] = []
    ys: list[float] = []
    for px, py in corners:
        dx, dy = px - cx0, py - cy0
        rx = dx * cos_t + dy * sin_t + cx1
        ry = -dx * sin_t + dy * cos_t + cy1
        xs.append(rx)
        ys.append(ry)
    return (min(xs), min(ys), max(xs), max(ys))


def legibility_report(
    image_meta: dict[str, Any],
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Compute non-OCR proxy legibility metrics for an emitted (clean or degraded) image.

    Returns a dictionary containing:
      id, condition, min_text_height_px, min_contrast, min_snr, all_inside,
      passed, severity_steps_reduced
    """
    cfg = config if config is not None else load_config()
    lcfg = cfg["legibility"]

    if "legibility" in image_meta and "_image_arr" not in image_meta:
        return dict(image_meta["legibility"])

    arr = image_meta["_image_arr"]
    gray = arr.mean(axis=2) if arr.ndim == 3 else arr.astype(np.float64)
    H, W = gray.shape[:2]

    boxes = image_meta["transformed_boxes"]
    eff_scale = float(image_meta.get("effective_scale", 1.0))

    min_h = float("inf")
    min_contrast = float("inf")
    min_snr = float("inf")
    all_inside = True

    for item in boxes:
        x0, y0, x1, y1 = item["bbox"]
        cap_h = float(item["cap_height_px"]) * eff_scale
        min_h = min(min_h, cap_h)

        if x0 < 0.0 or y0 < 0.0 or x1 > W or y1 > H:
            all_inside = False

        ix0 = max(0, int(math.floor(x0)))
        iy0 = max(0, int(math.floor(y0)))
        ix1 = min(W, int(math.ceil(x1)))
        iy1 = min(H, int(math.ceil(y1)))
        if ix1 <= ix0 or iy1 <= iy0:
            all_inside = False
            min_contrast = 0.0
            min_snr = 0.0
            continue

        patch = gray[iy0:iy1, ix0:ix1]
        if patch.shape[0] >= 2 and patch.shape[1] >= 2:
            smooth = 0.25 * (
                patch[:-1, :-1] + patch[:-1, 1:] + patch[1:, :-1] + patch[1:, 1:]
            )
        else:
            smooth = patch
        p85 = float(np.percentile(smooth, 85))
        p05 = float(np.percentile(smooth, 5))
        q25 = float(np.percentile(patch, 25))
        bg_pixels = patch[patch >= q25]
        bg_rms = float(np.sqrt(np.mean((255.0 - bg_pixels) ** 2))) if bg_pixels.size > 0 else 0.0

        contrast = (p85 - p05) / 255.0
        snr = (p85 - p05) / max(bg_rms, 1.0)
        min_contrast = min(min_contrast, contrast)
        min_snr = min(min_snr, snr)

    if not boxes:
        min_h = 0.0
        min_contrast = 0.0
        min_snr = 0.0

    passed = (
        all_inside
        and (min_h >= float(lcfg["min_text_height_px"]))
        and (min_contrast >= float(lcfg["min_contrast"]))
        and (min_snr >= float(lcfg["min_snr"]))
    )

    return {
        "id": image_meta.get("id", ""),
        "condition": image_meta.get("condition", "clean"),
        "min_text_height_px": round(float(min_h), 3),
        "min_contrast": round(float(min_contrast), 4),
        "min_snr": round(float(min_snr), 3),
        "all_inside": bool(all_inside),
        "passed": bool(passed),
        "severity_steps_reduced": int(image_meta.get("severity_steps_reduced", 0)),
    }


def _apply_degrade_step(
    image: Image.Image,
    layout_meta: dict[str, Any],
    condition: str,
    preset: dict[str, Any],
    step: int,
    rng: np.random.Generator,
) -> tuple[Image.Image, dict[str, Any], dict[str, Any]]:
    """Apply one deterministic degradation attempt at stepdown level `step`."""
    w_orig, h_orig = image.size
    orig_boxes = layout_meta["value_label_boxes"]

    if condition == "clean":
        out_img = image.copy()
        t_boxes = [dict(b) for b in orig_boxes]
        params = {"condition": "clean", "severity": "none"}
        eff_scale = 1.0

    elif condition == "rotated":
        min_d = float(preset["rotated_min_deg"])
        max_d = float(preset["rotated_max_deg"])
        sign = -1.0 if rng.random() < 0.5 else 1.0
        small_ang = sign * float(rng.uniform(min_d, max_d))
        flip_ang = 0.0
        if rng.random() < float(preset["rotated_flip_prob"]):
            flip_ang = float(rng.choice([90.0, -90.0, 180.0]))
        # Reduce small angle if stepdown needed
        angle = flip_ang + small_ang * (0.75 ** step)
        out_img = image.rotate(
            angle,
            expand=True,
            fillcolor=(255, 255, 255),
            resample=Image.Resampling.BICUBIC,
        )
        w_rot, h_rot = out_img.size
        t_boxes = []
        for b in orig_boxes:
            nb = dict(b)
            nb["bbox"] = _transform_box_rotated(b["bbox"], w_orig, h_orig, w_rot, h_rot, angle)
            t_boxes.append(nb)
        params = {
            "condition": "rotated",
            "angle_ccw_deg": round(angle, 3),
            "expand": True,
        }
        eff_scale = 1.0

    elif condition == "noisy":
        factor = 0.7 ** step
        g_std = float(preset["noisy_gaussian_std"]) * factor
        sp_prob = float(preset["noisy_sp_prob"]) * factor
        blur_r = float(preset["noisy_blur_radius"]) * factor
        jpeg_q = min(95, int(round(float(preset["noisy_jpeg_quality"]) + (95 - float(preset["noisy_jpeg_quality"])) * (1.0 - factor))))

        work = image.filter(ImageFilter.GaussianBlur(radius=blur_r)) if blur_r > 0.05 else image.copy()
        arr = np.asarray(work, dtype=np.float32)
        if g_std > 0:
            arr = arr + rng.normal(0.0, g_std, size=arr.shape).astype(np.float32)
        if sp_prob > 0:
            mask = rng.random((h_orig, w_orig))
            arr[mask < (0.5 * sp_prob)] = 0.0
            arr[(mask >= 0.5 * sp_prob) & (mask < sp_prob)] = 255.0
        arr_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        tmp_img = Image.fromarray(arr_u8, mode="RGB")

        buf = io.BytesIO()
        tmp_img.save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        out_img = Image.open(buf).convert("RGB")
        t_boxes = [dict(b) for b in orig_boxes]
        params = {
            "condition": "noisy",
            "gaussian_std": round(g_std, 3),
            "sp_prob": round(sp_prob, 5),
            "blur_radius": round(blur_r, 3),
            "jpeg_quality": jpeg_q,
        }
        eff_scale = 1.0

    elif condition == "lowres":
        base_scale = float(preset["lowres_scale"])
        factor = 0.7 ** step
        scale = 1.0 - (1.0 - base_scale) * factor
        small_w = max(16, int(round(w_orig * scale)))
        small_h = max(16, int(round(h_orig * scale)))
        small_img = image.resize((small_w, small_h), resample=Image.Resampling.BILINEAR)
        upscale_back = bool(preset.get("lowres_upscale_back", True))
        if upscale_back:
            out_img = small_img.resize((w_orig, h_orig), resample=Image.Resampling.BICUBIC)
            box_scale = 1.0
        else:
            out_img = small_img
            box_scale = scale

        t_boxes = []
        for b in orig_boxes:
            nb = dict(b)
            x0, y0, x1, y1 = b["bbox"]
            nb["bbox"] = (x0 * box_scale, y0 * box_scale, x1 * box_scale, y1 * box_scale)
            t_boxes.append(nb)
        params = {
            "condition": "lowres",
            "scale": round(scale, 4),
            "small_size": [small_w, small_h],
            "upscale_back": upscale_back,
        }
        eff_scale = scale

    else:
        raise ValueError(f"Unknown condition: {condition}")

    meta_in = {
        "condition": condition,
        "transformed_boxes": t_boxes,
        "effective_scale": eff_scale,
        "severity_steps_reduced": step,
        "_image_arr": np.asarray(out_img, dtype=np.float64),
    }
    return out_img, params, meta_in


def degrade(
    image: Image.Image,
    layout_meta: dict[str, Any],
    condition: str = "clean",
    rng: Optional[np.random.Generator] = None,
    config: Optional[dict[str, Any]] = None,
    item_id: str = "",
) -> tuple[Image.Image, dict[str, Any]]:
    """
    Apply a visual degradation condition (`clean`, `rotated`, `noisy`, `lowres`)
    to a rendered schematic and enforce the proxy legibility gate.

    If the legibility gate fails, automatically steps down severity up to
    `max_severity_stepdowns` times deterministically.
    """
    cfg = config if config is not None else load_config()
    rng_obj = _spawn_rng(0, rng)
    dcfg = cfg["degradation"]
    severity = str(dcfg["severity"])
    preset = dcfg["presets"][severity]
    max_steps = int(cfg["legibility"]["max_severity_stepdowns"])

    steps_to_try = [0] if condition == "clean" else list(range(max_steps + 1))

    # Derive child seeds per step so stepdown retries remain deterministic
    step_seeds = rng_obj.integers(0, 2**31 - 1, size=len(steps_to_try))

    last_out = image
    last_params: dict[str, Any] = {}
    last_report: dict[str, Any] = {}
    last_boxes: list[dict[str, Any]] = []
    last_eff_scale = 1.0

    for idx, step in enumerate(steps_to_try):
        step_rng = np.random.default_rng(int(step_seeds[idx]))
        out_img, params, meta_in = _apply_degrade_step(
            image, layout_meta, condition, preset, step, step_rng
        )
        meta_in["id"] = item_id
        params["severity_preset"] = severity
        params["severity_steps_reduced"] = step
        report = legibility_report(meta_in, config=cfg)

        last_out = out_img
        last_params = params
        last_report = report
        last_boxes = meta_in["transformed_boxes"]
        last_eff_scale = meta_in["effective_scale"]

        if report["passed"]:
            break

    degrade_meta = {
        "id": item_id,
        "condition": condition,
        "degrade_params": last_params,
        "transformed_boxes": last_boxes,
        "effective_scale": last_eff_scale,
        "legibility": last_report,
    }
    return last_out, degrade_meta


# ---------------------------------------------------------------------------
# Question Builder, Answer Parser, and Scorer
# ---------------------------------------------------------------------------

def _collect_direct_pairs(node: dict[str, Any], target_kind: str) -> list[tuple[str, str]]:
    """Collect pairs of leaf resistor labels that are direct siblings in a `target_kind` node."""
    pairs: list[tuple[str, str]] = []
    if node["kind"] == "R":
        return pairs
    leaf_labels = [ch["label"] for ch in node["children"] if ch["kind"] == "R"]
    if node["kind"] == target_kind and len(leaf_labels) >= 2:
        for i in range(len(leaf_labels)):
            for j in range(i + 1, len(leaf_labels)):
                pairs.append((leaf_labels[i], leaf_labels[j]))
    for ch in node["children"]:
        pairs.extend(_collect_direct_pairs(ch, target_kind))
    return pairs


def _removable_resistors(circuit: dict[str, Any]) -> list[dict[str, Any]]:
    """Return resistors whose removal (open circuit) keeps A and B connected."""
    out: list[dict[str, Any]] = []
    for r in circuit["resistors"]:
        _, _, b_reached = _active_component_resistors(circuit, open_label=r["label"])
        if b_reached:
            out.append(r)
    return out


def build_questions(
    circuit: dict[str, Any],
    qtype: str,
    rng: Optional[np.random.Generator] = None,
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Build a question, ground-truth answer, and answer_format strictly from the
    circuit netlist/AST (never from image pixels).
    """
    rng_obj = _spawn_rng(0, rng)
    resistors = circuit["resistors"]
    topology = circuit["topology"]

    if topology == "bridge" and qtype in ("parallel", "series"):
        raise ValueError(f"Question type '{qtype}' is ill-defined for bridge circuits.")

    if qtype == "count":
        return {
            "type": "count",
            "question": (
                "How many resistors are in this circuit? "
                "Reply ONLY with JSON: {\"answer\": <integer>}"
            ),
            "answer": int(len(resistors)),
            "answer_format": "int",
        }

    if qtype == "value":
        r = resistors[int(rng_obj.integers(0, len(resistors)))]
        val = float(r["resistance_ohm"])
        ans_val: int | float = int(round(val)) if abs(val - round(val)) < 1e-9 else val
        return {
            "type": "value",
            "question": (
                f"What is the resistance of {r['label']} in Ohms? "
                "(Note: 1 kOhm = 1000 Ohms.) "
                "Reply ONLY with JSON: {\"answer\": <number>}"
            ),
            "answer": ans_val,
            "answer_format": "float_tol1pct",
        }

    if qtype in ("parallel", "series"):
        tree = circuit["tree"]
        same_pairs = _collect_direct_pairs(tree, qtype)
        opp_kind = "series" if qtype == "parallel" else "parallel"
        opp_pairs = _collect_direct_pairs(tree, opp_kind)

        want_yes = bool(rng_obj.random() < 0.5)
        if want_yes and same_pairs:
            p = same_pairs[int(rng_obj.integers(0, len(same_pairs)))]
            ans_yn = "yes"
        elif (not want_yes) and opp_pairs:
            p = opp_pairs[int(rng_obj.integers(0, len(opp_pairs)))]
            ans_yn = "no"
        elif same_pairs:
            p = same_pairs[int(rng_obj.integers(0, len(same_pairs)))]
            ans_yn = "yes"
        elif opp_pairs:
            p = opp_pairs[int(rng_obj.integers(0, len(opp_pairs)))]
            ans_yn = "no"
        else:
            raise ValueError(f"No valid resistor pairs found for question type '{qtype}'.")

        rel_phrase = "in parallel" if qtype == "parallel" else "in series"
        return {
            "type": qtype,
            "question": (
                f"Are {p[0]} and {p[1]} connected directly {rel_phrase} with each other? "
                "Reply ONLY with JSON: {\"answer\": \"yes\" or \"no\"}"
            ),
            "answer": ans_yn,
            "answer_format": "yes_no",
        }

    if qtype == "equivalent_resistance":
        check = verify_dual_solvers(circuit)
        r_eq = float(check["solve_nodal_ohm"])
        return {
            "type": "equivalent_resistance",
            "question": (
                "What is the total equivalent resistance of the resistor network between "
                "terminals A and B, in Ohms (excluding the voltage source)? "
                "Reply ONLY with JSON: {\"answer\": <number>}"
            ),
            "answer": r_eq,
            "answer_format": "float_tol1pct",
            "_solver_check": check,
        }

    if qtype == "remove_one":
        candidates = _removable_resistors(circuit)
        if not candidates:
            raise ValueError("Circuit has no resistor whose removal keeps A and B connected.")
        # Prefer core bridge arms if bridge, else uniform among removable resistors
        chosen = candidates[int(rng_obj.integers(0, len(candidates)))]
        check = verify_dual_solvers(circuit, open_label=chosen["label"])
        r_new = float(check["solve_nodal_ohm"])
        return {
            "type": "remove_one",
            "question": (
                f"If resistor {chosen['label']} is removed (open-circuited), what is the new "
                "equivalent resistance of the resistor network between terminals A and B, in Ohms? "
                "Reply ONLY with JSON: {\"answer\": <number>}"
            ),
            "answer": r_new,
            "answer_format": "float_tol1pct",
            "_solver_check": check,
            "_removed_label": chosen["label"],
        }

    if qtype == "balanced":
        if topology != "bridge":
            raise ValueError("'balanced' question type applies only to bridge circuits.")
        res_map = {r["label"]: float(r["resistance_ohm"]) for r in resistors}
        core = circuit["bridge_spec"]["core"]
        lhs = res_map[core["tl"]] * res_map[core["br"]]
        rhs = res_map[core["tr"]] * res_map[core["bl"]]
        is_bal = abs(lhs - rhs) <= 1e-9 * max(lhs, rhs, 1.0)
        return {
            "type": "balanced",
            "question": (
                f"Is the Wheatstone bridge ({core['tl']}, {core['tr']}, {core['bl']}, {core['br']}, "
                f"with bridge arm {core['bridge']}) balanced? "
                "Reply ONLY with JSON: {\"answer\": \"yes\" or \"no\"}"
            ),
            "answer": "yes" if is_bal else "no",
            "answer_format": "yes_no",
        }

    raise ValueError(f"Unknown question type: {qtype}")


def _extract_json_answer(text: str) -> Any:
    """Extract the 'answer' field from a JSON object inside `text` if present."""
    stripped = text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        stripped = fence.group(1).strip()

    # Try full parse first, then substring `{...}`
    candidates = [stripped]
    brace = re.search(r"\{[^{}]*\}", stripped, flags=re.DOTALL)
    if brace:
        candidates.append(brace.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "answer" in obj:
                return obj["answer"]
            return obj
        except json.JSONDecodeError:
            continue
    return stripped


def parse_answer(raw_response: Any, answer_format: Optional[str] = None) -> Any:
    """
    Parse a model response (JSON string, dict, or raw value) into a normalized
    Python value compatible with `score()`.
    """
    if isinstance(raw_response, dict) and "answer" in raw_response:
        val = raw_response["answer"]
    elif isinstance(raw_response, str):
        val = _extract_json_answer(raw_response)
    else:
        val = raw_response

    if val is None:
        return None

    if answer_format == "int":
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return int(round(val))
        m = re.search(r"-?\d+", str(val))
        return int(m.group(0)) if m else None

    if answer_format == "float_tol1pct":
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val).strip()
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        if not m:
            return None
        num = float(m.group(0))
        tail = s[m.end():].lower()
        if "kohm" in tail or "kω" in tail or re.match(r"^\s*k\b", tail):
            num *= 1000.0
        elif "mohm" in tail and "meg" in tail:
            num *= 1e6
        return num

    if answer_format == "yes_no":
        if isinstance(val, bool):
            return "yes" if val else "no"
        s = str(val).strip().lower()
        if s in ("yes", "y", "true", "1"):
            return "yes"
        if s in ("no", "n", "false", "0"):
            return "no"
        if re.search(r"\byes\b", s):
            return "yes"
        if re.search(r"\bno\b", s):
            return "no"
        return None

    return str(val).strip()


def score(prediction: Any, ground_truth: Any, answer_format: str) -> float:
    """
    Score a predicted answer against `ground_truth` using `answer_format`.

    Returns 1.0 for a match, 0.0 otherwise.
    - int: exact integer match
    - float_tol1pct: within +/- 1% relative tolerance
    - yes_no: exact normalized yes/no match
    - string: case-insensitive stripped string match
    """
    pred = parse_answer(prediction, answer_format)
    if pred is None:
        return 0.0

    if answer_format == "int":
        return 1.0 if int(pred) == int(ground_truth) else 0.0

    if answer_format == "float_tol1pct":
        gt = float(ground_truth)
        pv = float(pred)
        if math.isnan(pv) or math.isinf(pv):
            return 0.0
        tol = 0.01 * max(abs(gt), 1e-12)
        return 1.0 if abs(pv - gt) <= tol else 0.0

    if answer_format == "yes_no":
        gt_yn = parse_answer(ground_truth, "yes_no")
        return 1.0 if pred == gt_yn else 0.0

    return 1.0 if str(pred).strip().lower() == str(ground_truth).strip().lower() else 0.0


# ---------------------------------------------------------------------------
# Dataset Scheduling & Generation Pipeline
# ---------------------------------------------------------------------------

def _build_balanced_schedule(
    n: int,
    rng: np.random.Generator,
    cfg: dict[str, Any],
) -> list[dict[str, str]]:
    """
    Create a deterministic stratified schedule balancing the full Cartesian
    type x difficulty x condition grid (max cell imbalance <= 1) and balancing
    styles 50/50 when `rendering.style == 'mix'`. Assigns `bridge_fraction` of
    tasks (on medium/hard valid bridge types) to Wheatstone bridge topology.
    """
    include_bal = bool(cfg["generation"].get("include_balanced_question", False))
    qtypes = list(QUESTION_TYPES) + (["balanced"] if include_bal else [])

    all_cells = [
        (qt, df, cond)
        for qt in qtypes
        for df in DIFFICULTIES
        for cond in CONDITIONS
    ]
    n_cells = len(all_cells)
    full_reps = n // n_cells
    rem = n % n_cells

    chosen_cells: list[tuple[str, str, str]] = []
    for _ in range(full_reps):
        chosen_cells.extend(all_cells)
    if rem > 0:
        rem_perm = rng.permutation(n_cells)[:rem]
        for idx in rem_perm:
            chosen_cells.append(all_cells[int(idx)])

    # Assign 50/50 styles when style == "mix", else fixed style
    style_cfg = str(cfg["rendering"]["style"])
    if style_cfg == "mix":
        style_pool = [STYLES[i % 2] for i in range(n)]
        style_perm = rng.permutation(n)
        styles_assigned = [style_pool[int(i)] for i in style_perm]
    else:
        styles_assigned = [style_cfg] * n

    combos: list[dict[str, str]] = []
    for i, (qt, df, cond) in enumerate(chosen_cells):
        if qt == "balanced" and df == "easy":
            df = "medium"
        combos.append({
            "type": qt,
            "difficulty": df,
            "condition": cond,
            "topology": "series_parallel",
            "style": styles_assigned[i],
        })

    # Shuffle joint task order deterministically
    perm = rng.permutation(n)
    combos = [combos[int(i)] for i in perm]

    # Assign bridge topology to eligible slots (medium/hard + bridge-valid type),
    # stratified evenly across valid bridge types and conditions.
    bridge_target = int(round(n * float(cfg["generation"].get("bridge_fraction", 0.20))))
    forced = [i for i, item in enumerate(combos) if item["type"] == "balanced"]
    for i in forced:
        combos[i]["topology"] = "bridge"

    remaining_bridge = max(0, bridge_target - len(forced))
    eligible = [
        i for i in range(n)
        if i not in forced
        and combos[i]["difficulty"] in ("medium", "hard")
        and combos[i]["type"] in BRIDGE_VALID_TYPES
    ]
    if remaining_bridge > 0 and eligible:
        chosen_idx = rng.choice(
            eligible,
            size=min(remaining_bridge, len(eligible)),
            replace=False,
        )
        for i in chosen_idx:
            combos[int(i)]["topology"] = "bridge"

    return combos


def generate_dataset(
    n: int,
    seed: int,
    out_dir: str | Path,
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Generate `n` synthetic circuit benchmark tasks into `out_dir`, writing:
      - tasks.jsonl (strict 8-field contract)
      - meta.jsonl (rich metadata: netlist, topology, style, degrade_params, legibility)
      - legibility_report.csv
      - images/<id>_<condition>.png
    """
    cfg = config if config is not None else load_config()
    out_path = Path(out_dir)
    images_dir = out_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(int(seed))
    schedule = _build_balanced_schedule(n, master_rng, cfg)
    item_seeds = master_rng.integers(0, 2**31 - 1, size=n)

    max_attempts = int(cfg["rendering"].get("max_layout_attempts", 6))
    style_cfg = str(cfg["rendering"]["style"])

    tasks_records: list[dict[str, Any]] = []
    meta_records: list[dict[str, Any]] = []
    legibility_rows: list[dict[str, Any]] = []

    relayout_count = 0
    regenerated_count = 0

    for idx in range(n):
        item_id = f"{idx:06d}"
        slot = schedule[idx]
        qtype = slot["type"]
        difficulty = slot["difficulty"]
        condition = slot["condition"]
        topology = slot["topology"]
        base_item_seed = int(item_seeds[idx])

        # Determine structural constraints for question validity
        req_par = qtype == "parallel"
        req_ser = qtype == "series"
        req_rem = (qtype == "remove_one") and (topology == "series_parallel")

        success = False
        for attempt in range(max_attempts):
            attempt_rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), base_item_seed, attempt])
            )
            gen_rng = attempt_rng.spawn(1)[0]
            style_rng = attempt_rng.spawn(1)[0]
            q_rng = attempt_rng.spawn(1)[0]
            deg_rng = attempt_rng.spawn(1)[0]

            force_bal = None
            if qtype == "balanced":
                force_bal = bool(idx % 2 == 0)

            circuit = generate_circuit(
                difficulty=difficulty,
                topology=topology,
                rng=gen_rng,
                config=cfg,
                require_parallel=req_par,
                require_series=req_ser,
                require_removable=req_rem,
                force_balanced=force_bal,
            )

            chosen_style = slot["style"] if style_cfg == "mix" else style_cfg

            try:
                clean_img, layout_meta = render(
                    circuit, style=chosen_style, config=cfg, rng=style_rng
                )
            except LayoutError:
                regenerated_count += 1
                continue

            if layout_meta["layout_stats"]["relayout_steps"] > 0:
                relayout_count += 1

            # Build question & answer strictly from netlist/tree BEFORE/INDEPENDENT OF image
            q_info = build_questions(circuit, qtype=qtype, rng=q_rng, config=cfg)

            # Degrade & verify legibility gate
            final_img, deg_meta = degrade(
                clean_img,
                layout_meta,
                condition=condition,
                rng=deg_rng,
                config=cfg,
                item_id=item_id,
            )

            if not deg_meta["legibility"]["passed"]:
                regenerated_count += 1
                continue

            # Always record full dual-solver verification in meta.jsonl
            solver_check = q_info.get("_solver_check") or verify_dual_solvers(circuit)

            rel_img_path = f"images/{item_id}_{condition}.png"
            final_img.save(out_path / rel_img_path, format="PNG", compress_level=6)

            task_row = {
                "id": item_id,
                "image": rel_img_path,
                "type": q_info["type"],
                "difficulty": difficulty,
                "condition": condition,
                "question": q_info["question"],
                "answer": q_info["answer"],
                "answer_format": q_info["answer_format"],
            }
            tasks_records.append(task_row)

            meta_row = {
                "id": item_id,
                "seed": base_item_seed,
                "attempt": attempt,
                "topology": circuit["topology"],
                "style": chosen_style,
                "difficulty": difficulty,
                "condition": condition,
                "type": q_info["type"],
                "source_voltage_v": circuit["source_voltage_v"],
                "resistor_count": circuit["resistor_count"],
                "netlist": {
                    "terminals": circuit["terminals"],
                    "nodes": circuit["nodes"],
                    "resistors": circuit["resistors"],
                },
                "tree": circuit["tree"],
                "bridge_spec": circuit["bridge_spec"],
                "removed_label": q_info.get("_removed_label"),
                "solver_check": solver_check,
                "layout_stats": layout_meta["layout_stats"],
                "degrade_params": deg_meta["degrade_params"],
                "legibility": deg_meta["legibility"],
            }
            meta_records.append(meta_row)
            legibility_rows.append(deg_meta["legibility"])
            success = True
            break

        if not success:
            raise RuntimeError(
                f"Failed to generate valid circuit & legible image for id={item_id} "
                f"after {max_attempts} attempts."
            )

    # Verify scorer achieves 100% on reference answers
    ref_scores = [
        score(json.dumps({"answer": row["answer"]}), row["answer"], row["answer_format"])
        for row in tasks_records
    ]
    if tasks_records and sum(ref_scores) / len(ref_scores) < 1.0:
        raise AssertionError("Self-check failed: reference answers did not score 100%!")

    # Write tasks.jsonl (strict contract)
    with (out_path / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for row in tasks_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Write meta.jsonl
    with (out_path / "meta.jsonl").open("w", encoding="utf-8") as f:
        for row in meta_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Write legibility_report.csv
    leg_fields = [
        "id",
        "condition",
        "min_text_height_px",
        "min_contrast",
        "min_snr",
        "all_inside",
        "passed",
        "severity_steps_reduced",
    ]
    with (out_path / "legibility_report.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=leg_fields)
        writer.writeheader()
        for r in legibility_rows:
            writer.writerow({k: r.get(k) for k in leg_fields})

    summary = _summarize_run(tasks_records, meta_records, relayout_count, regenerated_count)
    return summary


def _summarize_run(
    tasks: list[dict[str, Any]],
    metas: list[dict[str, Any]],
    relayout_count: int,
    regenerated_count: int,
) -> dict[str, Any]:
    """Compute distribution summaries for logging."""
    by_type: dict[str, int] = {}
    by_diff: dict[str, int] = {}
    by_cond: dict[str, int] = {}
    by_topo: dict[str, int] = {}
    by_style: dict[str, int] = {}

    for t, m in zip(tasks, metas):
        by_type[t["type"]] = by_type.get(t["type"], 0) + 1
        by_diff[t["difficulty"]] = by_diff.get(t["difficulty"], 0) + 1
        by_cond[t["condition"]] = by_cond.get(t["condition"], 0) + 1
        by_topo[m["topology"]] = by_topo.get(m["topology"], 0) + 1
        by_style[m["style"]] = by_style.get(m["style"], 0) + 1

    return {
        "total": len(tasks),
        "relayout_count": relayout_count,
        "regenerated_count": regenerated_count,
        "by_type": by_type,
        "by_difficulty": by_diff,
        "by_condition": by_cond,
        "by_topology": by_topo,
        "by_style": by_style,
    }


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point: python factory.py --n 30 --seed 1 --out data [--config config.yaml]."""
    parser = argparse.ArgumentParser(description="CircuitVision Benchmark Task Factory")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--n", type=int, default=None, help="Number of tasks to generate")
    parser.add_argument("--seed", type=int, default=None, help="Master random seed")
    parser.add_argument("--out", type=str, default=None, help="Output directory")
    parser.add_argument("--style", type=str, choices=["ieee", "iec", "mix"], default=None, help="Override drawing style")
    parser.add_argument("--severity", type=str, choices=["mild", "moderate"], default=None, help="Override degradation severity")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    n = args.n if args.n is not None else int(cfg["generation"]["n"])
    seed = args.seed if args.seed is not None else int(cfg["generation"]["seed"])
    out_dir = args.out if args.out is not None else str(cfg["generation"]["out_dir"])
    if args.style is not None:
        cfg["rendering"]["style"] = args.style
    if args.severity is not None:
        cfg["degradation"]["severity"] = args.severity

    summary = generate_dataset(n=n, seed=seed, out_dir=out_dir, config=cfg)
    print(f"Generated {summary['total']} tasks into '{out_dir}' (seed={seed}).")
    print(f"Re-laid out circuits: {summary['relayout_count']} | Regenerated circuits: {summary['regenerated_count']}")
    print("By type      :", summary["by_type"])
    print("By difficulty:", summary["by_difficulty"])
    print("By condition :", summary["by_condition"])
    print("By topology  :", summary["by_topology"])
    print("By style     :", summary["by_style"])


if __name__ == "__main__":
    main()


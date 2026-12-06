"""common.py - small helpers shared by validate.py and analyze.py.

Nothing here depends on factory.py except where a scoring function is passed in,
so these helpers act as an independent second implementation for the checks.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

INF = float("inf")
TYPE_ORDER = ["count", "value", "parallel", "series", "equivalent_resistance", "remove_one", "balanced"]
DIFFICULTY_ORDER = ["easy", "medium", "hard"]
CONDITION_ORDER = ["clean", "rotated", "noisy", "lowres"]


# --------------------------------------------------------------------- file IO
def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_csv(path, rows: list[dict], fields: list[str] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_data(data_dir) -> tuple[list[dict], dict[str, dict]]:
    """Return (tasks, metas_by_id). metas is empty if meta.jsonl is missing."""
    d = Path(data_dir)
    tasks = read_jsonl(d / "tasks.jsonl")
    metas = {m["id"]: m for m in read_jsonl(d / "meta.jsonl")}
    return tasks, metas


# ------------------------------------------------------------------ statistics
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rel_diff(a: float, b: float) -> float:
    if math.isinf(a) and math.isinf(b):
        return 0.0
    if math.isinf(a) or math.isinf(b):
        return INF
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def best_constant_accuracy(tasks: list[dict], score_fn) -> tuple[float, object]:
    """Accuracy of the single best constant guess (chosen with hindsight, so it is a
    generous upper bound for a model that never sees the image)."""
    if not tasks:
        return 0.0, None
    cands = {json.dumps(t["answer"]): t["answer"] for t in tasks}
    best_k, best_ans = -1, None
    for ans in cands.values():
        k = sum(score_fn(json.dumps({"answer": ans}), t["answer"], t["answer_format"]) >= 1.0
                for t in tasks)
        if k > best_k:
            best_k, best_ans = k, ans
    return best_k / len(tasks), best_ans


# ------------------------------------------------- independent circuit solver
def mna(resistors: list[dict], terminals=("A", "B"), open_label: str | None = None,
        values: dict | None = None) -> dict:
    """Nodal analysis with 1 A injected at terminal A and terminal B grounded.

    resistors: [{label, n1, n2, resistance_ohm}, ...]
    values:    optional {label: ohms} overriding the stored values
    Returns {"req": ohms or inf, "voltages": {...}, "currents": {label: amps}}.
    This is a separate implementation from factory.solve_nodal / solve_mesh.
    """
    a, b = terminals
    es = []
    for r in resistors:
        if r["label"] == open_label:
            continue
        ohms = float(values[r["label"]]) if values and r["label"] in values else float(r["resistance_ohm"])
        es.append((r["label"], r["n1"], r["n2"], ohms))
    adj: dict[str, set] = {}
    for _, u, v, _ in es:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    seen, stack = {a}, [a]
    while stack:
        u = stack.pop()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if b not in seen:
        return {"req": INF, "voltages": {}, "currents": {}}
    nodes = sorted(seen - {b})
    idx = {n: i for i, n in enumerate(nodes)}
    G = np.zeros((len(nodes), len(nodes)))
    for _, u, v, ohms in es:
        if u not in seen:
            continue
        g = 1.0 / ohms
        for x, y in ((u, v), (v, u)):
            if x in idx:
                G[idx[x], idx[x]] += g
                if y in idx:
                    G[idx[x], idx[y]] -= g
    rhs = np.zeros(len(nodes))
    rhs[idx[a]] = 1.0
    sol = np.linalg.solve(G, rhs)
    volt = {n: float(sol[idx[n]]) for n in nodes}
    volt[b] = 0.0
    cur = {lab: (volt[u] - volt[v]) / ohms for lab, u, v, ohms in es if u in seen}
    return {"req": volt[a], "voltages": volt, "currents": cur}
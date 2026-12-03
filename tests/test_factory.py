"""Tests for CircuitVision Benchmark factory.py (Member A)."""

import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

import factory


def _hash_dir(root: Path) -> dict[str, str]:
    """Compute SHA-256 hashes of all files under `root` keyed by relative path."""
    hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_dual_solvers_agree_on_500_random_circuits():
    """Both independent solvers agree within 1e-9 relative error on 500 circuits including bridges."""
    cfg = factory.load_config()
    rng = np.random.default_rng(12345)

    bridge_count = 0
    sp_count = 0
    for i in range(500):
        diff = ("easy", "medium", "hard")[i % 3]
        if i % 4 == 0 and diff != "easy":
            topo = "bridge"
            bridge_count += 1
        else:
            topo = "series_parallel"
            sp_count += 1

        circuit = factory.generate_circuit(difficulty=diff, topology=topo, rng=rng, config=cfg)
        res = factory.verify_dual_solvers(circuit, rel_tol=1e-9)
        assert res["rel_diff"] < 1e-9

        if topo == "series_parallel":
            # Also verify mesh solver agrees with nodal & recursive on SP circuits
            res_mesh = factory.verify_dual_solvers(circuit, open_label=None, rel_tol=1e-9)
            assert res_mesh["rel_diff"] < 1e-9
            r_mesh = factory.solve_mesh(circuit)
            r_rec = factory.solve_recursive(circuit)
            assert abs(r_mesh - r_rec) / max(r_mesh, r_rec, 1e-12) < 1e-9
        else:
            # Recursive reduction must reject bridge circuits
            with pytest.raises(ValueError):
                factory.solve_recursive(circuit)

        # Also test remove_one dual-solver agreement when removable resistors exist
        removables = factory._removable_resistors(circuit)
        if removables:
            r_rem = factory.verify_dual_solvers(
                circuit, open_label=removables[0]["label"], rel_tol=1e-9
            )
            assert r_rem["rel_diff"] < 1e-9

    assert bridge_count >= 80
    assert sp_count >= 350


def test_zero_layout_collisions_across_200_per_style():
    """Zero layout collisions across 200 rendered circuits per style (ieee and iec)."""
    cfg = factory.load_config()
    rng = np.random.default_rng(999)

    for style in ("ieee", "iec"):
        for i in range(200):
            diff = ("easy", "medium", "hard")[i % 3]
            topo = "bridge" if (i % 5 == 0 and diff != "easy") else "series_parallel"
            circuit = factory.generate_circuit(difficulty=diff, topology=topo, rng=rng, config=cfg)
            img, layout_meta = factory.render(circuit, style=style, config=cfg, rng=rng)
            assert img.width > 0 and img.height > 0
            problems = factory.check_layout(layout_meta)
            assert problems == [], f"Collisions on {style} #{i} ({topo}/{diff}): {problems}"


def test_check_layout_detects_synthetic_collisions():
    """check_layout must flag label-label, label-wire, and out-of-bounds problems."""
    bad_layout = {
        "canvas_size": (200, 200),
        "label_boxes": [
            ("R1", (20.0, 20.0, 80.0, 40.0)),
            ("R2", (70.0, 25.0, 120.0, 45.0)),
            ("R3", (1.0, 100.0, 50.0, 120.0)),
        ],
        "component_boxes": [
            ("R1", (25.0, 35.0, 75.0, 55.0)),
        ],
        "wire_segments": [
            ((10.0, 30.0), (190.0, 30.0), None),
        ],
        "junctions": [],
    }
    probs = factory.check_layout(bad_layout)
    assert any(p.startswith("label_label:") for p in probs)
    assert any(p.startswith("label_component:") for p in probs)
    assert any(p.startswith("label_wire:") for p in probs)
    assert any(p.startswith("out_of_bounds:") for p in probs)


def test_scorer_100_percent_and_parsing_edge_cases(tmp_path):
    """Scorer gives 100% on reference answers and handles tolerance & JSON formats cleanly."""
    cfg = factory.load_config()
    out_dir = tmp_path / "ds"
    factory.generate_dataset(n=24, seed=7, out_dir=out_dir, config=cfg)

    tasks = [json.loads(line) for line in (out_dir / "tasks.jsonl").read_text().splitlines()]
    assert len(tasks) == 24
    expected_keys = {"id", "image", "type", "difficulty", "condition", "question", "answer", "answer_format"}

    for t in tasks:
        assert set(t.keys()) == expected_keys
        raw = json.dumps({"answer": t["answer"]})
        assert factory.score(raw, t["answer"], t["answer_format"]) == 1.0
        assert factory.score(f"```json\n{raw}\n```", t["answer"], t["answer_format"]) == 1.0

    # Unit & tolerance checks
    assert factory.score('{"answer": "4.7 kOhm"}', 4700.0, "float_tol1pct") == 1.0
    assert factory.score('{"answer": 4740}', 4700.0, "float_tol1pct") == 1.0
    assert factory.score('{"answer": 4800}', 4700.0, "float_tol1pct") == 0.0
    assert factory.score('{"answer": "YES"}', "yes", "yes_no") == 1.0
    assert factory.score('{"answer": "no"}', "yes", "yes_no") == 0.0
    assert factory.score('{"answer": 5}', 5, "int") == 1.0
    assert factory.score('{"answer": 6}', 5, "int") == 0.0


def test_legibility_gate_passes_noisy_and_lowres(tmp_path):
    """Every emitted noisy, lowres, rotated, and clean image passes the legibility gate."""
    cfg = factory.load_config()
    out_dir = tmp_path / "leg"
    factory.generate_dataset(n=24, seed=42, out_dir=out_dir, config=cfg)

    metas = [json.loads(line) for line in (out_dir / "meta.jsonl").read_text().splitlines()]
    for m in metas:
        rep = factory.legibility_report(m, config=cfg)
        assert rep["passed"] is True
        assert rep["all_inside"] is True
        assert rep["min_text_height_px"] >= cfg["legibility"]["min_text_height_px"]
        assert rep["min_contrast"] >= cfg["legibility"]["min_contrast"]
        assert rep["min_snr"] >= cfg["legibility"]["min_snr"]

    assert (out_dir / "legibility_report.csv").exists()


def test_determinism_hash_equality(tmp_path):
    """Same seed + same config produces byte-identical JSONL, CSV, and PNG files."""
    cfg = factory.load_config()
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"

    factory.generate_dataset(n=16, seed=101, out_dir=d1, config=cfg)
    factory.generate_dataset(n=16, seed=101, out_dir=d2, config=cfg)

    h1 = _hash_dir(d1)
    h2 = _hash_dir(d2)
    assert h1 == h2


def test_answers_never_read_from_pixels(monkeypatch):
    """Static and dynamic check that question/answer logic never touches rendered pixels."""
    pixel_symbols = {"render", "degrade", "_render_once", "Image", "Figure", "FigureCanvasAgg"}
    for fn in (factory.build_questions, factory.solve_recursive, factory.solve_nodal, factory.solve_mesh):
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        used_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        used_attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        assert pixel_symbols.isdisjoint(used_names | used_attrs), (
            f"{fn.__name__} references visual/pixel symbols: {pixel_symbols & (used_names | used_attrs)}"
        )

    # Dynamic check: poison render & degrade and verify answers are still computed cleanly
    def fail(*args, **kwargs):
        raise RuntimeError("Pixel functions must not be called by answer generation!")

    monkeypatch.setattr(factory, "render", fail)
    monkeypatch.setattr(factory, "degrade", fail)

    rng = np.random.default_rng(7)
    circuit = factory.generate_circuit(difficulty="medium", topology="bridge", rng=rng)
    q = factory.build_questions(circuit, "equivalent_resistance", rng=rng)
    assert isinstance(q["answer"], float) and q["answer"] > 0


def test_legibility_gate_harsh_degradation_steps_down_or_regenerates(tmp_path):
    """
    Deliberately harsh degradation must either trigger automatic severity step-down
    until legibility passes, or fail the gate so unreadable images are never emitted.
    """
    cfg = factory.load_config()
    rng = np.random.default_rng(314)
    circuit = factory.generate_circuit(difficulty="easy", topology="series_parallel", rng=rng, config=cfg)
    clean_img, layout_meta = factory.render(circuit, style="iec", config=cfg, rng=rng)

    # Case 1: Harsh noisy + lowres that fails at step 0, recovers via step-down
    harsh_cfg = factory.load_config()
    harsh_cfg["degradation"]["presets"]["mild"]["noisy_gaussian_std"] = 95.0
    harsh_cfg["degradation"]["presets"]["mild"]["noisy_sp_prob"] = 0.28
    harsh_cfg["degradation"]["presets"]["mild"]["noisy_blur_radius"] = 3.2
    harsh_cfg["degradation"]["presets"]["mild"]["noisy_jpeg_quality"] = 12
    harsh_cfg["degradation"]["presets"]["mild"]["lowres_scale"] = 0.15
    harsh_cfg["legibility"]["max_severity_stepdowns"] = 6

    _, noisy_meta = factory.degrade(
        clean_img, layout_meta, condition="noisy", rng=np.random.default_rng(11), config=harsh_cfg, item_id="stress_noisy"
    )
    assert noisy_meta["legibility"]["passed"] is True
    assert noisy_meta["legibility"]["severity_steps_reduced"] > 0

    _, lowres_meta = factory.degrade(
        clean_img, layout_meta, condition="lowres", rng=np.random.default_rng(12), config=harsh_cfg, item_id="stress_lowres"
    )
    assert lowres_meta["legibility"]["passed"] is True
    assert lowres_meta["legibility"]["severity_steps_reduced"] > 0
    assert lowres_meta["legibility"]["min_text_height_px"] >= harsh_cfg["legibility"]["min_text_height_px"]

    # Case 2: Unrecoverable extreme lowres (stepdown capped at 1) must fail gate and refuse emission
    extreme_cfg = factory.load_config()
    extreme_cfg["degradation"]["presets"]["mild"]["lowres_scale"] = 0.05
    extreme_cfg["legibility"]["max_severity_stepdowns"] = 1

    _, bad_meta = factory.degrade(
        clean_img, layout_meta, condition="lowres", rng=np.random.default_rng(13), config=extreme_cfg, item_id="stress_fail"
    )
    assert bad_meta["legibility"]["passed"] is False
    assert bad_meta["legibility"]["min_text_height_px"] < extreme_cfg["legibility"]["min_text_height_px"]

    extreme_cfg["rendering"]["max_layout_attempts"] = 2
    with pytest.raises(RuntimeError, match="Failed to generate valid circuit & legible image"):
        factory.generate_dataset(n=4, seed=1, out_dir=tmp_path / "unreadable", config=extreme_cfg)


"""validate.py (Member C) - evidence that the reference answers are correct and the tasks fair.

Every check is independent of any model being evaluated.

  solver     factory's nodal / mesh / recursive solvers and common.mna agree on N random circuits
  rederive   every reference answer in tasks.jsonl is re-derived from the stored netlist by a
             separate implementation (common.mna + graph rules) and compared
  perturb    changing one resistor changes the answer exactly as the solvers predict
             (add --render to also confirm the rendered picture changes)
  evidence   questions only mention resistors that exist, images open, legibility-gate results
  balance    class balance, grid coverage, duplicates, best-constant (chance) baselines
  blind      blind-mode accuracy vs the chance baseline (needs results/predictions.jsonl)
  audit      writes a human audit sheet WITHOUT answers plus a hidden key; --score-audit scores it

Usage
  python validate.py --all
  python validate.py --solver --solver-n 500
  python validate.py --perturb --perturb-k 20 --render
  python validate.py --score-audit audit/human_audit_sheet.csv

Writes results/validation_report.json and prints a PASS / WARN / FAIL summary.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import factory as F
from common import (INF, best_constant_accuracy, load_data, mna, read_jsonl, rel_diff, wilson_ci,
                    write_csv)

RE_VALUE = re.compile(r"resistance of (R\d+)")
RE_PAIR = re.compile(r"Are (R\d+) and (R\d+) connected directly in (parallel|series)")
RE_REMOVE = re.compile(r"resistor (R\d+) is removed")
RE_BAL = re.compile(r"\((R\d+), (R\d+), (R\d+), (R\d+), with bridge arm (R\d+)\)")
RE_LABEL = re.compile(r"\bR\d+\b")
TOL = 1e-6


# ----------------------------------------------------------------- 1. solvers
def check_solver_agreement(n: int, seed: int, cfg) -> dict:
    """Compare factory.solve_nodal / solve_mesh / solve_recursive with common.mna."""
    rng = np.random.default_rng(seed)
    diffs = ("easy", "medium", "hard")
    stats = defaultdict(lambda: {"circuits": 0, "agree": 0, "max_rel_diff": 0.0})
    failures, open_cases = [], 0
    for i in range(n):
        diff = diffs[i % 3]
        topo = "bridge" if (diff != "easy" and i % 4 == 3) else "series_parallel"
        c = F.generate_circuit(difficulty=diff, topology=topo, rng=rng, config=cfg)
        try:
            vals = {"nodal": F.solve_nodal(c), "mesh": F.solve_mesh(c),
                    "common_mna": mna(c["resistors"], tuple(c["terminals"]))["req"]}
            if c["topology"] == "series_parallel":
                vals["recursive"] = F.solve_recursive(c)
            # also the "remove one resistor" cases (up to 3 per circuit)
            extra = []
            for r in c["resistors"][:3]:
                own = mna(c["resistors"], tuple(c["terminals"]), open_label=r["label"])["req"]
                if math.isinf(own):
                    continue
                open_cases += 1
                extra.append((F.solve_nodal(c, open_label=r["label"]),
                              F.solve_mesh(c, open_label=r["label"]), own))
        except Exception as e:  # noqa: BLE001
            failures.append({"circuit": i, "error": f"{type(e).__name__}: {e}"})
            stats[c["topology"]]["circuits"] += 1
            continue
        ref = vals["nodal"]
        worst = max(rel_diff(v, ref) for v in vals.values())
        for tup in extra:
            worst = max(worst, rel_diff(tup[0], tup[2]), rel_diff(tup[1], tup[2]))
        s = stats[c["topology"]]
        s["circuits"] += 1
        s["agree"] += int(worst < 1e-9)
        s["max_rel_diff"] = max(s["max_rel_diff"], worst)
        if worst >= 1e-9:
            failures.append({"circuit": i, "topology": c["topology"], "max_rel_diff": worst})
    total = sum(s["circuits"] for s in stats.values())
    agree = sum(s["agree"] for s in stats.values())
    return {"circuits": total, "agree": agree, "agreement_rate": agree / total if total else None,
            "max_rel_diff": max((s["max_rel_diff"] for s in stats.values()), default=0.0),
            "open_resistor_cases_checked": open_cases, "by_topology": dict(stats),
            "failures": failures[:10], "solvers_compared": ["factory.solve_nodal", "factory.solve_mesh",
                                                            "factory.solve_recursive (series-parallel)",
                                                            "common.mna"]}


# --------------------------------------------- 2. re-derive every reference answer
def _series_strict(res, a, b, terms) -> bool:
    """Share an internal node that exactly these two resistors touch."""
    ra = next(r for r in res if r["label"] == a)
    rb = next(r for r in res if r["label"] == b)
    for node in {ra["n1"], ra["n2"]} & {rb["n1"], rb["n2"]}:
        if node in terms:
            continue
        if sum(node in (r["n1"], r["n2"]) for r in res) == 2:
            return True
    return False


def _series_same_current(res, a, b, terms, rng: random.Random) -> bool:
    """Carry identical current under 3 different random value assignments."""
    for _ in range(3):
        vals = {r["label"]: 10 ** rng.uniform(1, 4) for r in res}
        cur = mna(res, terms, values=vals)["currents"]
        if a not in cur or b not in cur:
            return False
        ia, ib = abs(cur[a]), abs(cur[b])
        if min(ia, ib) < 1e-12 or abs(ia - ib) / max(ia, ib) > 1e-7:
            return False
    return True


def _parallel(res, a, b) -> bool:
    ra = next(r for r in res if r["label"] == a)
    rb = next(r for r in res if r["label"] == b)
    return {ra["n1"], ra["n2"]} == {rb["n1"], rb["n2"]}


def rederive(task: dict, meta: dict, rng: random.Random):
    """Return (derived_answer, extra) computed only from the stored netlist."""
    res = meta["netlist"]["resistors"]
    terms = tuple(meta["netlist"]["terminals"])
    q, t = task["question"], task["type"]
    if t == "count":
        return len(res), {}
    if t == "value":
        lab = RE_VALUE.search(q).group(1)
        return float(next(r for r in res if r["label"] == lab)["resistance_ohm"]), {}
    if t == "equivalent_resistance":
        return mna(res, terms)["req"], {}
    if t == "remove_one":
        return mna(res, terms, open_label=RE_REMOVE.search(q).group(1))["req"], {}
    if t == "parallel":
        a, b, _ = RE_PAIR.search(q).groups()
        return ("yes" if _parallel(res, a, b) else "no"), {}
    if t == "series":
        a, b, _ = RE_PAIR.search(q).groups()
        strict = _series_strict(res, a, b, terms)
        same = _series_same_current(res, a, b, terms, rng)
        return ("yes" if same else "no"), {"strict": "yes" if strict else "no", "pair": (a, b)}
    if t == "balanced":
        tl, tr, bl, br, _ = RE_BAL.search(q).groups()
        v = {r["label"]: float(r["resistance_ohm"]) for r in res}
        return ("yes" if abs(v[tl] * v[br] - v[tr] * v[bl]) <= 1e-9 * max(v[tl] * v[br], 1.0) else "no"), {}
    raise KeyError(f"unknown task type {t}")


def _matches(task: dict, derived) -> bool:
    ans = task["answer"]
    if task["answer_format"] == "yes_no":
        return derived == ans
    if task["answer_format"] == "int":
        return int(derived) == int(ans)
    return rel_diff(float(derived), float(ans)) < TOL


def check_rederive(tasks, metas, seed: int) -> dict:
    if not metas:
        return {"skipped": "meta.jsonl not found"}
    rng = random.Random(seed)
    per_type = defaultdict(lambda: {"n": 0, "pass": 0, "fail_ids": []})
    series = {"n": 0, "reference_agrees_with_same_current": 0, "reference_agrees_with_strict_adjacent": 0,
              "definitions_disagree_ids": []}
    errors = []
    for t in tasks:
        m = metas.get(t["id"])
        if m is None:
            errors.append({"id": t["id"], "error": "no meta record"})
            continue
        try:
            derived, extra = rederive(t, m, rng)
        except Exception as e:  # noqa: BLE001
            errors.append({"id": t["id"], "type": t["type"], "error": f"{type(e).__name__}: {e}"})
            continue
        ok = _matches(t, derived)
        s = per_type[t["type"]]
        s["n"] += 1
        s["pass"] += int(ok)
        if not ok:
            s["fail_ids"].append({"id": t["id"], "reference": t["answer"], "derived": derived})
        if t["type"] == "series":
            series["n"] += 1
            series["reference_agrees_with_same_current"] += int(t["answer"] == derived)
            series["reference_agrees_with_strict_adjacent"] += int(t["answer"] == extra["strict"])
            if extra["strict"] != derived:
                series["definitions_disagree_ids"].append(
                    {"id": t["id"], "pair": list(extra["pair"]), "reference": t["answer"],
                     "same_current": derived, "strict_adjacent": extra["strict"]})
    n = sum(s["n"] for s in per_type.values())
    p = sum(s["pass"] for s in per_type.values())
    return {"tasks_checked": n, "pass": p, "pass_rate": p / n if n else None,
            "by_type": {k: {"n": v["n"], "pass": v["pass"], "fail_ids": v["fail_ids"][:10]}
                        for k, v in per_type.items()},
            "series_definition_check": series, "errors": errors[:10]}


# ------------------------------------------------------------- 3. perturbation
def circuit_from_meta(m: dict) -> dict:
    return {"topology": m["topology"], "difficulty": m["difficulty"],
            "resistor_count": m["resistor_count"], "source_voltage_v": m["source_voltage_v"],
            "terminals": list(m["netlist"]["terminals"]), "nodes": list(m["netlist"]["nodes"]),
            "resistors": copy.deepcopy(m["netlist"]["resistors"]),
            "tree": copy.deepcopy(m["tree"]), "bridge_spec": copy.deepcopy(m["bridge_spec"])}


def _set_tree_value(node, label, ohms, display) -> None:
    if node is None:
        return
    if node["kind"] == "R":
        if node["label"] == label:
            node["resistance_ohm"], node["display"] = ohms, display
        return
    for ch in node["children"]:
        _set_tree_value(ch, label, ohms, display)


def set_resistance(circuit: dict, label: str, ohms: float) -> dict:
    c = copy.deepcopy(circuit)
    disp = F.format_resistance(ohms)
    for r in c["resistors"]:
        if r["label"] == label:
            r["resistance_ohm"], r["display"] = ohms, disp
    _set_tree_value(c["tree"], label, ohms, disp)
    return c


def check_perturbation(metas, k: int, seed: int, cfg, render: bool) -> dict:
    if not metas:
        return {"skipped": "meta.jsonl not found"}
    rng = random.Random(seed)
    sample = rng.sample(list(metas.values()), min(k, len(metas)))
    rows, passed, render_ok, render_skipped = [], 0, 0, 0
    for m in sample:
        c0 = circuit_from_meta(m)
        terms = tuple(c0["terminals"])
        label = rng.choice([r["label"] for r in c0["resistors"]])
        old = next(r["resistance_ohm"] for r in c0["resistors"] if r["label"] == label)
        c1 = set_resistance(c0, label, float(old) * rng.choice([2.0, 0.5, 3.0]))
        base = mna(c0["resistors"], terms)
        own = mna(c1["resistors"], terms)["req"]
        sols = {"nodal": F.solve_nodal(c1), "mesh": F.solve_mesh(c1)}
        if c1["topology"] == "series_parallel":
            sols["recursive"] = F.solve_recursive(c1)
        agree = all(rel_diff(v, own) < 1e-9 for v in sols.values())
        changed = rel_diff(base["req"], own) > 1e-9
        no_current = abs(base["currents"].get(label, 0.0)) < 1e-12   # e.g. balanced-bridge arm
        ok = agree and (changed or no_current)
        row = {"id": m["id"], "topology": m["topology"], "resistor": label, "old_ohms": old,
               "new_ohms": c1["resistors"][[r["label"] for r in c1["resistors"]].index(label)]["resistance_ohm"],
               "solvers_agree": agree, "answer_changed": changed, "zero_current_resistor": no_current,
               "pass": ok}
        if render:
            try:
                im0, _ = F.render(c0, style="ieee", config=cfg, seed=int(m["id"]))
                im1, _ = F.render(c1, style="ieee", config=cfg, seed=int(m["id"]))
                row["image_changed"] = not np.array_equal(np.asarray(im0), np.asarray(im1))
                render_ok += int(row["image_changed"])
            except Exception as e:  # noqa: BLE001
                row["image_changed"] = None
                row["render_note"] = f"{type(e).__name__}"
                render_skipped += 1
        passed += int(ok)
        rows.append(row)
    out = {"tested": len(rows), "pass": passed, "pass_rate": passed / len(rows) if rows else None,
           "cases": rows[:30],
           "note": "pass = all solvers agree on the new value AND the answer changed (or the resistor "
                   "carried no current, e.g. the arm of a balanced bridge)"}
    if render:
        out["render_changed"] = render_ok
        out["render_skipped"] = render_skipped
    return out


# ------------------------------------------------------------------ 4. evidence
def check_evidence(data_dir: Path, tasks, metas) -> dict:
    missing_labels, bad_images = [], []
    for t in tasks:
        m = metas.get(t["id"])
        if m:
            have = {r["label"] for r in m["netlist"]["resistors"]}
            used = set(RE_LABEL.findall(t["question"]))
            if not used <= have:
                missing_labels.append({"id": t["id"], "missing": sorted(used - have)})
        try:
            from PIL import Image
            with Image.open(data_dir / t["image"]) as im:
                if min(im.size) < 16:
                    bad_images.append(t["id"])
        except Exception:  # noqa: BLE001
            bad_images.append(t["id"])
    leg_rows = []
    leg_path = data_dir / "legibility_report.csv"
    if leg_path.exists():
        with leg_path.open(encoding="utf-8", newline="") as f:
            leg_rows = list(csv.DictReader(f))
    leg = {"skipped": "legibility_report.csv not found"}
    if leg_rows:
        truthy = lambda v: str(v).strip().lower() == "true"  # noqa: E731
        by_cond = defaultdict(lambda: [0, 0])
        for r in leg_rows:
            by_cond[r["condition"]][0] += 1
            by_cond[r["condition"]][1] += int(truthy(r["passed"]))
        leg = {"images": len(leg_rows),
               "passed": sum(truthy(r["passed"]) for r in leg_rows),
               "all_labels_inside_image": sum(truthy(r["all_inside"]) for r in leg_rows),
               "min_text_height_px": min(float(r["min_text_height_px"]) for r in leg_rows),
               "min_contrast": min(float(r["min_contrast"]) for r in leg_rows),
               "min_snr": min(float(r["min_snr"]) for r in leg_rows),
               "severity_stepdowns_used": sum(int(float(r["severity_steps_reduced"])) > 0 for r in leg_rows),
               "pass_by_condition": {c: {"n": v[0], "passed": v[1]} for c, v in by_cond.items()}}
    return {"tasks": len(tasks), "questions_naming_missing_resistors": missing_labels[:10],
            "n_missing_label_tasks": len(missing_labels), "unreadable_or_missing_images": bad_images[:10],
            "n_bad_images": len(bad_images), "legibility_gate": leg,
            "note": "Legibility is a pixel-statistics proxy, not OCR. Eyeball ~20 images per condition."}


# ------------------------------------------------------------------- 5. balance
def check_balance(tasks) -> dict:
    types = sorted({t["type"] for t in tasks})
    diffs = sorted({t["difficulty"] for t in tasks})
    conds = sorted({t["condition"] for t in tasks})
    grid = Counter((t["type"], t["difficulty"], t["condition"]) for t in tasks)
    cells = len(types) * len(diffs) * len(conds)
    yn = Counter(t["answer"] for t in tasks if t["answer_format"] == "yes_no")
    baselines = {}
    for ty in types:
        sub = [t for t in tasks if t["type"] == ty]
        acc, ans = best_constant_accuracy(sub, F.score)
        baselines[ty] = {"n": len(sub), "best_constant_accuracy": round(acc, 4), "best_constant_answer": ans}
    overall = sum(b["n"] * b["best_constant_accuracy"] for b in baselines.values()) / max(len(tasks), 1)
    return {"tasks": len(tasks), "by_type": dict(Counter(t["type"] for t in tasks)),
            "by_difficulty": dict(Counter(t["difficulty"] for t in tasks)),
            "by_condition": dict(Counter(t["condition"] for t in tasks)),
            "grid_cells_total": cells, "grid_cells_empty": cells - len(grid),
            "grid_min_count": min(grid.values()) if grid else 0, "grid_max_count": max(grid.values()) if grid else 0,
            "yes_no_balance": dict(yn), "duplicate_image_paths": len(tasks) - len({t["image"] for t in tasks}),
            "chance_baselines": baselines, "overall_best_constant_accuracy": round(overall, 4),
            "note": "best constant = hindsight-optimal fixed answer per type; a generous ceiling for a "
                    "model that cannot see the image"}


# ----------------------------------------------------------- 6. blind vs chance
def check_blind(tasks, predictions, include_mock: bool, baselines) -> dict:
    if not predictions:
        return {"skipped": "results/predictions.jsonl not found or empty"}
    by_id = {t["id"]: t for t in tasks}
    models = sorted({p["model"] for p in predictions if include_mock or p["model"] != "mock"})
    if not models:
        return {"skipped": "only mock-model results found; run a real model, or pass --include-mock to test"}
    out = {}
    for model in models:
        blind = [p for p in predictions if p["model"] == model and p["mode"] == "blind" and not p.get("error")]
        image = [p for p in predictions if p["model"] == model and p["mode"] == "image" and not p.get("error")]
        if not blind:
            continue
        per_type = {}
        for ty in sorted({by_id[p["id"]]["type"] for p in blind if p["id"] in by_id}):
            rs = [p for p in blind if p["id"] in by_id and by_id[p["id"]]["type"] == ty]
            k, n = sum(bool(p["correct"]) for p in rs), len(rs)
            lo, hi = wilson_ci(k, n)
            base = baselines.get(ty, {}).get("best_constant_accuracy", 0.0)
            per_type[ty] = {"n": n, "blind_accuracy": round(k / n, 4), "ci": [round(lo, 4), round(hi, 4)],
                            "chance_baseline": base, "significantly_above_baseline": lo > base}
        kb, nb = sum(bool(p["correct"]) for p in blind), len(blind)
        lo, hi = wilson_ci(kb, nb)
        entry = {"blind_accuracy": round(kb / nb, 4), "n_blind": nb, "ci": [round(lo, 4), round(hi, 4)],
                 "by_type": per_type}
        if image:
            ki = sum(bool(p["correct"]) for p in image)
            entry["image_accuracy"] = round(ki / len(image), 4)
            entry["n_image"] = len(image)
        out[model] = entry
    return out or {"skipped": "no blind-mode results yet (run evaluate.py --modes blind)"}


# --------------------------------------------------------------------- 7. audit
def write_audit(tasks, n: int, seed: int, audit_dir: Path, force: bool) -> dict:
    sheet, key = audit_dir / "human_audit_sheet.csv", audit_dir / "human_audit_key.csv"
    if sheet.exists() and not force:
        return {"skipped": f"{sheet} already exists (use --force-audit to overwrite)"}
    rng = random.Random(seed)
    groups = defaultdict(list)
    for t in tasks:
        groups[t["type"]].append(t)
    for g in groups.values():
        rng.shuffle(g)
    chosen, order = [], sorted(groups)
    while len(chosen) < min(n, len(tasks)):
        for ty in order:
            if groups[ty] and len(chosen) < n:
                chosen.append(groups[ty].pop())
    rng.shuffle(chosen)
    write_csv(sheet, [{"id": t["id"], "image": t["image"], "question": t["question"], "human_answer": ""}
                      for t in chosen], ["id", "image", "question", "human_answer"])
    write_csv(key, [{"id": t["id"], "reference_answer": t["answer"], "answer_format": t["answer_format"],
                     "type": t["type"]} for t in chosen], ["id", "reference_answer", "answer_format", "type"])
    return {"sample_size": len(chosen), "sheet": str(sheet), "key": str(key),
            "instructions": "Give the sheet (not the key) to the auditor. They open each image, answer "
                            "the question by hand, and fill human_answer. Then run --score-audit."}


def score_human_audit(sheet_path: Path, key_path: Path) -> dict:
    with sheet_path.open(encoding="utf-8", newline="") as f:
        sheet = {r["id"]: r for r in csv.DictReader(f)}
    with key_path.open(encoding="utf-8", newline="") as f:
        key = {r["id"]: r for r in csv.DictReader(f)}
    answered = agree = 0
    mismatches = []
    for i, k in key.items():
        h = (sheet.get(i, {}).get("human_answer") or "").strip()
        if not h:
            continue
        answered += 1
        ref = k["reference_answer"]
        if k["answer_format"] != "yes_no":
            ref = float(ref)
        ok = F.score(json.dumps({"answer": h}), ref, k["answer_format"]) >= 1.0
        agree += int(ok)
        if not ok:
            mismatches.append({"id": i, "type": k["type"], "human": h, "reference": k["reference_answer"]})
    lo, hi = wilson_ci(agree, answered)
    return {"audited": len(key), "answered": answered, "agree": agree,
            "agreement_rate": round(agree / answered, 4) if answered else None,
            "ci": [round(lo, 4), round(hi, 4)], "mismatches": mismatches,
            "note": "Check each mismatch by hand: it is either a human slip or a genuinely bad task."}


# -------------------------------------------------------------------- reporting
def _status(ok: bool | None, warn: bool = False) -> str:
    return "SKIP" if ok is None else ("PASS" if ok else ("WARN" if warn else "FAIL"))


def summarize(rep: dict) -> tuple[list[str], bool]:
    lines, failed = [], False

    def add(status, text):
        nonlocal failed
        failed |= status == "FAIL"
        lines.append(f"[{status}] {text}")

    s = rep.get("solver_agreement")
    if s:
        add(_status(s["agreement_rate"] == 1.0),
            f"solvers agree on {s['agree']}/{s['circuits']} random circuits "
            f"(max relative difference {s['max_rel_diff']:.1e}, {s['open_resistor_cases_checked']} open-resistor cases)")
    r = rep.get("rederived_answers")
    if r:
        if "skipped" in r:
            add("SKIP", f"re-derivation: {r['skipped']}")
        else:
            add(_status(r["pass_rate"] == 1.0),
                f"re-derived {r['pass']}/{r['tasks_checked']} reference answers from the stored netlist")
            sd = r["series_definition_check"]
            if sd["n"]:
                bad = len(sd["definitions_disagree_ids"])
                add(_status(bad == 0, warn=True),
                    f"series questions: {bad}/{sd['n']} are ambiguous (adjacent-only vs same-current definitions "
                    f"disagree); consider filtering them")
    p = rep.get("perturbation")
    if p:
        if "skipped" in p:
            add("SKIP", f"perturbation: {p['skipped']}")
        else:
            extra = f", picture changed in {p['render_changed']}/{p['tested']}" if "render_changed" in p else ""
            add(_status(p["pass_rate"] == 1.0), f"perturbation test passed {p['pass']}/{p['tested']}{extra}")
    e = rep.get("evidence")
    if e:
        add(_status(e["n_missing_label_tasks"] == 0 and e["n_bad_images"] == 0),
            f"evidence: {e['n_missing_label_tasks']} questions name a missing resistor, "
            f"{e['n_bad_images']} unreadable images")
        lg = e["legibility_gate"]
        if "images" in lg:
            add(_status(lg["passed"] == lg["images"], warn=True),
                f"legibility gate passed {lg['passed']}/{lg['images']} images (proxy metric, not OCR)")
    b = rep.get("balance")
    if b:
        add(_status(b["grid_cells_empty"] == 0, warn=True),
            f"grid coverage: {b['grid_cells_empty']}/{b['grid_cells_total']} type x difficulty x condition "
            f"cells empty; overall chance baseline {b['overall_best_constant_accuracy']:.1%}")
    bl = rep.get("blind_baseline")
    if bl and "skipped" not in bl:
        for model, v in bl.items():
            above = [t for t, x in v["by_type"].items() if x["significantly_above_baseline"]]
            add(_status(not above, warn=True),
                f"blind baseline {model}: {v['blind_accuracy']:.1%} (n={v['n_blind']})"
                + (f"; above chance on: {', '.join(above)}" if above else "; at chance level"))
    elif bl:
        add("SKIP", f"blind baseline: {bl['skipped']}")
    a = rep.get("audit")
    if a and "sample_size" in a:
        add("SKIP", f"human audit sheet written ({a['sample_size']} tasks): {a['sheet']}")
    ha = rep.get("human_audit_score")
    if ha:
        add(_status(ha["agreement_rate"] is not None and ha["agreement_rate"] >= 0.95, warn=True),
            f"human audit agreement {ha['agree']}/{ha['answered']}")
    return lines, failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir"); ap.add_argument("--results-dir"); ap.add_argument("--audit-dir", default="audit")
    ap.add_argument("--all", action="store_true", help="run every check")
    for name in ("solver", "rederive", "perturb", "evidence", "balance", "blind", "audit"):
        ap.add_argument(f"--{name}", action="store_true")
    ap.add_argument("--solver-n", type=int, default=500)
    ap.add_argument("--perturb-k", type=int, default=20)
    ap.add_argument("--render", action="store_true", help="perturbation test also re-renders images (slower)")
    ap.add_argument("--audit-n", type=int, default=40)
    ap.add_argument("--force-audit", action="store_true")
    ap.add_argument("--score-audit", metavar="SHEET_CSV", help="score a filled human audit sheet")
    ap.add_argument("--audit-key", default=None)
    ap.add_argument("--include-mock", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = F.load_config(cfg_path) if cfg_path.exists() else F.load_config(None)
    data_dir = Path(args.data_dir or cfg.get("data_dir") or cfg["generation"]["out_dir"])
    res_dir = Path(args.results_dir or cfg.get("results_dir", "results"))
    audit_dir = Path(args.audit_dir)
    chosen = [n for n in ("solver", "rederive", "perturb", "evidence", "balance", "blind", "audit")
              if getattr(args, n)]
    run_all = args.all or (not chosen and not args.score_audit)
    want = lambda n: run_all or n in chosen  # noqa: E731

    tasks, metas = load_data(data_dir)
    rep: dict = {"data_dir": str(data_dir), "n_tasks": len(tasks), "seed": args.seed}
    if (want("rederive") or want("perturb") or want("evidence") or want("balance") or want("blind")
            or want("audit")) and not tasks:
        print(f"No tasks found in {data_dir}/tasks.jsonl. Run: python factory.py --n 72 --seed 1 --out {data_dir}")
        return 2

    if want("solver"):
        print(f"solver agreement on {args.solver_n} random circuits ...")
        rep["solver_agreement"] = check_solver_agreement(args.solver_n, args.seed, cfg)
    if want("rederive"):
        rep["rederived_answers"] = check_rederive(tasks, metas, args.seed)
    if want("perturb"):
        print("perturbation test ...")
        rep["perturbation"] = check_perturbation(metas, args.perturb_k, args.seed, cfg, args.render)
    if want("evidence"):
        rep["evidence"] = check_evidence(data_dir, tasks, metas)
    if want("balance") or want("blind"):
        rep["balance"] = check_balance(tasks)
    if want("blind"):
        rep["blind_baseline"] = check_blind(tasks, read_jsonl(res_dir / "predictions.jsonl"),
                                            args.include_mock, rep["balance"]["chance_baselines"])
    if want("audit"):
        rep["audit"] = write_audit(tasks, args.audit_n, args.seed, audit_dir, args.force_audit)
    if args.score_audit:
        sheet = Path(args.score_audit)
        key = Path(args.audit_key) if args.audit_key else sheet.with_name("human_audit_key.csv")
        rep["human_audit_score"] = score_human_audit(sheet, key)

    res_dir.mkdir(parents=True, exist_ok=True)
    out = res_dir / "validation_report.json"
    # Merge into any earlier report so running one check (e.g. --blind) never erases the others.
    merged = {}
    if out.exists():
        try:
            merged = json.loads(out.read_text(encoding="utf-8"))
        except ValueError:
            merged = {}
    merged.update(rep)
    out.write_text(json.dumps(merged, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    lines, failed = summarize(rep)
    print("\nVALIDATION SUMMARY")
    print("\n".join(lines) if lines else "(no checks were run)")
    print(f"\nFull report: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
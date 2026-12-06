"""analyze.py (Member D) - turn results/predictions.jsonl into tables, plots and findings.

Reads   data/tasks.jsonl, data/meta.jsonl (optional), results/predictions.jsonl
Writes  results/tables/*.csv, results/plots/*.png, results/tables/summary.txt

Mock-model rows are ignored unless --include-mock is given, so test runs never leak
into the report. Rows with an API error are excluded and counted separately.

Usage
  python analyze.py
  python analyze.py --include-mock        # only for testing the pipeline
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import factory as F
from common import (CONDITION_ORDER, DIFFICULTY_ORDER, TYPE_ORDER, best_constant_accuracy, load_data, mna,
                    read_jsonl, wilson_ci, write_csv)

MODE_ORDER = ["image", "blind", "netlist"]


# --------------------------------------------------------------------- loading
def load_predictions(path: Path, include_mock: bool):
    rows, errors = [], Counter()
    for r in read_jsonl(path):
        if r["model"] == "mock" and not include_mock:
            continue
        if r.get("error"):
            errors[(r["model"], r["mode"])] += 1
            continue
        rows.append(r)
    return rows, errors


def join(rows, tasks_by_id, metas):
    out = []
    for r in rows:
        t = tasks_by_id.get(r["id"])
        if t is None:
            continue
        m = metas.get(r["id"], {})
        d = dict(r)
        d.update(type=t["type"], difficulty=t["difficulty"], condition=t["condition"], answer=t["answer"],
                 answer_format=t["answer_format"], question=t["question"],
                 topology=m.get("topology", "unknown"), style=m.get("style", "unknown"),
                 n_resistors=m.get("resistor_count"), correct=bool(r["correct"]))
        out.append(d)
    return out


def _order_key(value, order):
    return (order.index(value) if value in order else len(order), str(value))


def group_acc(rows, keys: list[str], orders: dict | None = None) -> list[dict]:
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        k = tuple(r[x] for x in keys)
        g[k][0] += 1
        g[k][1] += int(r["correct"])
    orders = orders or {}

    def sort_key(item):
        return tuple(_order_key(v, orders.get(name, [])) for name, v in zip(keys, item[0]))

    out = []
    for k, (n, c) in sorted(g.items(), key=sort_key):
        lo, hi = wilson_ci(c, n)
        out.append({**dict(zip(keys, k)), "n": n, "correct": c, "accuracy": round(c / n, 4),
                    "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    return out


ORDERS = {"type": TYPE_ORDER, "difficulty": DIFFICULTY_ORDER, "condition": CONDITION_ORDER, "mode": MODE_ORDER}


# --------------------------------------------------------------- error taxonomy
def _near(x, y, tol=0.02):
    return y != 0 and abs(x - y) <= tol * abs(y)


def classify_failure(row, meta) -> tuple[str, str]:
    """Return (category, detail) for one wrong prediction."""
    fmt, truth, pred = row["answer_format"], row["answer"], row["parsed_answer"]
    if pred is None:
        return "unparseable_reply", ""
    if fmt == "yes_no":
        return ("false_positive" if pred == "yes" else "false_negative"), f"said {pred}, truth {truth}"
    try:
        pred = float(pred)
    except (TypeError, ValueError):
        return "unparseable_reply", ""
    if fmt == "int":
        d = int(round(pred)) - int(truth)
        return ("undercount" if d < 0 else "overcount"), f"off by {d:+d}"
    res = meta.get("netlist", {}).get("resistors", []) if meta else []
    vals = [float(r["resistance_ohm"]) for r in res]
    t = row["type"]
    if t == "value":
        if any(_near(pred, v) for v in vals if abs(v - float(truth)) > 1e-9):
            return "read_other_resistor", "answer equals a different resistor's value"
        if any(_near(pred, float(truth) * f, 0.01) for f in (10, 100, 1000, 0.1, 0.01, 0.001)):
            return "unit_or_magnitude_error", "off by a power of ten"
        return "misread_value", ""
    if vals:
        if _near(pred, sum(vals)):
            return "treated_all_series", "answer equals the sum of every resistor"
        if _near(pred, 1.0 / sum(1.0 / v for v in vals)):
            return "treated_all_parallel", "answer equals all resistors in parallel"
        if t == "remove_one":
            orig = mna(res, tuple(meta["netlist"]["terminals"]))["req"]
            if _near(pred, orig, 0.01):
                return "ignored_removal", "answer equals the circuit before removal"
    if _near(pred, float(truth), 0.05):
        return "near_miss_1_to_5pct", "close but outside the 1% tolerance"
    if _near(pred, float(truth) * 2, 0.02) or _near(pred, float(truth) / 2, 0.02):
        return "factor_of_two", ""
    return "other_numeric", ""


# ------------------------------------------------------------------------ plots
def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def plot_heatmap(rows, model, mode, path):
    sub = [r for r in rows if r["model"] == model and r["mode"] == mode]
    types = [t for t in TYPE_ORDER if any(r["type"] == t for r in sub)]
    diffs = [d for d in DIFFICULTY_ORDER if any(r["difficulty"] == d for r in sub)]
    if not types or not diffs:
        return False
    mat, cnt = np.full((len(types), len(diffs)), np.nan), np.zeros((len(types), len(diffs)), int)
    for i, t in enumerate(types):
        for j, d in enumerate(diffs):
            cell = [r for r in sub if r["type"] == t and r["difficulty"] == d]
            if cell:
                mat[i, j], cnt[i, j] = sum(r["correct"] for r in cell) / len(cell), len(cell)
    fig, ax = plt.subplots(figsize=(1.6 * len(diffs) + 3, 0.65 * len(types) + 1.6))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(diffs)), diffs)
    ax.set_yticks(range(len(types)), types)
    for i in range(len(types)):
        for j in range(len(diffs)):
            if cnt[i, j]:
                ax.text(j, i, f"{mat[i, j]:.0%}\n(n={cnt[i, j]})", ha="center", va="center", fontsize=8)
    ax.set_title(f"{model} / {mode}: accuracy by task type and difficulty")
    fig.colorbar(im, ax=ax, label="accuracy")
    _save(fig, path)
    return True


def plot_grouped(table, cat_key, series_key, cat_order, title, path, ylabel="accuracy"):
    cats = sorted({r[cat_key] for r in table}, key=lambda v: _order_key(v, cat_order))
    series = sorted({r[series_key] for r in table})
    if not cats or not series:
        return False
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cats) * max(1, len(series) * 0.6)), 4.2))
    w = 0.8 / len(series)
    for k, s in enumerate(series):
        accs, errs = [], [[], []]
        for c in cats:
            r = next((x for x in table if x[cat_key] == c and x[series_key] == s), None)
            accs.append(r["accuracy"] if r else 0)
            errs[0].append(r["accuracy"] - r["ci_low"] if r else 0)
            errs[1].append(r["ci_high"] - r["accuracy"] if r else 0)
        ax.bar(np.arange(len(cats)) + k * w, accs, w, yerr=errs, capsize=2, label=str(s))
    ax.set_xticks(np.arange(len(cats)) + w * (len(series) - 1) / 2, cats, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    _save(fig, path)
    return True


def plot_gap(rows, model, path):
    img = {r["type"]: r for r in group_acc([x for x in rows if x["model"] == model and x["mode"] == "image"], ["type"])}
    net = {r["type"]: r for r in group_acc([x for x in rows if x["model"] == model and x["mode"] == "netlist"], ["type"])}
    types = [t for t in TYPE_ORDER if t in img and t in net]
    if not types:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(types))
    ax.bar(x - 0.2, [img[t]["accuracy"] for t in types], 0.4, label="image (perception + reasoning)")
    ax.bar(x + 0.2, [net[t]["accuracy"] for t in types], 0.4, label="netlist text (reasoning only)")
    ax.set_xticks(x, types, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy")
    ax.set_title(f"{model}: perception vs reasoning")
    ax.legend(fontsize=8)
    _save(fig, path)
    return True


def plot_blind(rows, baselines, path):
    blind = [r for r in rows if r["mode"] == "blind"]
    types = [t for t in TYPE_ORDER if any(r["type"] == t for r in blind)]
    models = sorted({r["model"] for r in blind})
    if not types:
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    w = 0.8 / max(len(models), 1)
    for k, m in enumerate(models):
        accs = []
        for t in types:
            cell = [r for r in blind if r["model"] == m and r["type"] == t]
            accs.append(sum(r["correct"] for r in cell) / len(cell) if cell else 0)
        ax.bar(np.arange(len(types)) + k * w, accs, w, label=f"{m} (blind)")
    ax.scatter(np.arange(len(types)) + w * (len(models) - 1) / 2, [baselines.get(t, 0) for t in types],
               marker="_", s=900, color="black", label="best constant guess", zorder=5)
    ax.set_xticks(np.arange(len(types)) + w * (len(models) - 1) / 2, types, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy")
    ax.set_title("Without the image, models stay near chance")
    ax.legend(fontsize=8)
    _save(fig, path)
    return True


# --------------------------------------------------------------------- findings
def _acc(rows):
    return (sum(r["correct"] for r in rows) / len(rows)) if rows else None


def build_findings(rows, errors, tasks, baselines, failures) -> list[str]:
    out = []
    models = sorted({r["model"] for r in rows})
    for m in models:
        for mode in MODE_ORDER:
            sub = [r for r in rows if r["model"] == m and r["mode"] == mode]
            if not sub:
                continue
            k, n = sum(r["correct"] for r in sub), len(sub)
            lo, hi = wilson_ci(k, n)
            out.append(f"{m} / {mode}: {k / n:.1%} correct ({k}/{n}, 95% CI {lo:.0%}-{hi:.0%})"
                       + (f"; {errors[(m, mode)]} API errors excluded" if errors.get((m, mode)) else ""))
        img = [r for r in rows if r["model"] == m and r["mode"] == "image"]
        if img:
            bt = group_acc(img, ["type"], ORDERS)
            if len(bt) > 1:
                best, worst = max(bt, key=lambda r: r["accuracy"]), min(bt, key=lambda r: r["accuracy"])
                out.append(f"  {m} image mode: strongest on '{best['type']}' ({best['accuracy']:.0%}), "
                           f"weakest on '{worst['type']}' ({worst['accuracy']:.0%})")
            bd = {r["difficulty"]: r for r in group_acc(img, ["difficulty"], ORDERS)}
            if "easy" in bd and "hard" in bd:
                out.append(f"  {m} image mode: easy {bd['easy']['accuracy']:.0%} -> hard {bd['hard']['accuracy']:.0%} "
                           f"(drop of {100 * (bd['easy']['accuracy'] - bd['hard']['accuracy']):.0f} points)")
            bc = {r["condition"]: r for r in group_acc(img, ["condition"], ORDERS)}
            if "clean" in bc and len(bc) > 1:
                deg = [r for r in img if r["condition"] != "clean"]
                out.append(f"  {m} image mode: clean {bc['clean']['accuracy']:.0%} vs degraded {_acc(deg):.0%} "
                           f"(rotated/noisy/lowres)")
            bt2 = {r["topology"]: r for r in group_acc(img, ["topology"])}
            if "bridge" in bt2 and "series_parallel" in bt2:
                out.append(f"  {m} image mode: series-parallel {bt2['series_parallel']['accuracy']:.0%} vs "
                           f"bridge {bt2['bridge']['accuracy']:.0%}")
        net = [r for r in rows if r["model"] == m and r["mode"] == "netlist"]
        if img and net:
            gap = _acc(net) - _acc(img)
            out.append(f"  {m} perception-vs-reasoning gap: netlist text {_acc(net):.0%} vs image {_acc(img):.0%} "
                       f"({100 * gap:+.0f} points); a large positive gap means the picture is the bottleneck")
        blind = [r for r in rows if r["model"] == m and r["mode"] == "blind"]
        if blind:
            tmap = {t["id"]: t for t in tasks}
            w = sum(baselines.get(tmap[r["id"]]["type"], {}).get("best_constant_accuracy", 0) for r in blind if r["id"] in tmap) / len(blind)
            out.append(f"  {m} blind accuracy {_acc(blind):.0%} vs best-constant baseline {w:.0%}")
    cats = Counter((f["model"], f["mode"], f["category"]) for f in failures)
    for m in models:
        for mode in ("image", "netlist"):
            top = [(c, k) for (mm, md, c), k in cats.most_common() if mm == m and md == mode][:3]
            if top:
                out.append(f"  {m} / {mode} most common failure types: " + ", ".join(f"{c} ({k})" for c, k in top))
    return out


# ------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir"); ap.add_argument("--results-dir")
    ap.add_argument("--include-mock", action="store_true")
    args = ap.parse_args()

    cfg = F.load_config(args.config if Path(args.config).exists() else None)
    data_dir = Path(args.data_dir or cfg.get("data_dir") or cfg["generation"]["out_dir"])
    res_dir = Path(args.results_dir or cfg.get("results_dir", "results"))
    tables, plots = res_dir / "tables", res_dir / "plots"

    tasks, metas = load_data(data_dir)
    if not tasks:
        print(f"No tasks in {data_dir}/tasks.jsonl. Run factory.py first.")
        return 2
    preds, errors = load_predictions(res_dir / "predictions.jsonl", args.include_mock)
    if not preds:
        print("No usable predictions yet. Run: python evaluate.py --models <name> --modes image,blind,netlist"
              "\n(mock results are ignored unless you pass --include-mock)")
        return 2
    tasks_by_id = {t["id"]: t for t in tasks}
    rows = join(preds, tasks_by_id, metas)
    models = sorted({r["model"] for r in rows})

    # tables
    write_csv(tables / "accuracy_overall.csv", group_acc(rows, ["model", "mode"], ORDERS))
    write_csv(tables / "accuracy_by_type.csv", group_acc(rows, ["model", "mode", "type"], ORDERS))
    write_csv(tables / "accuracy_by_difficulty.csv", group_acc(rows, ["model", "mode", "difficulty"], ORDERS))
    write_csv(tables / "accuracy_by_condition.csv", group_acc(rows, ["model", "mode", "condition"], ORDERS))
    write_csv(tables / "accuracy_by_type_difficulty.csv",
              group_acc(rows, ["model", "mode", "type", "difficulty"], ORDERS))
    if metas:
        write_csv(tables / "accuracy_by_topology.csv", group_acc(rows, ["model", "mode", "topology"], ORDERS))
        write_csv(tables / "accuracy_by_style.csv", group_acc(rows, ["model", "mode", "style"], ORDERS))
    write_csv(tables / "error_counts.csv",
              [{"model": m, "mode": md, "api_errors": n} for (m, md), n in sorted(errors.items())],
              ["model", "mode", "api_errors"])

    # perception vs reasoning gap
    gap_rows = []
    for m in models:
        for ty in TYPE_ORDER:
            i = [r for r in rows if r["model"] == m and r["mode"] == "image" and r["type"] == ty]
            n = [r for r in rows if r["model"] == m and r["mode"] == "netlist" and r["type"] == ty]
            if i and n:
                gap_rows.append({"model": m, "type": ty, "image_accuracy": round(_acc(i), 4),
                                 "netlist_accuracy": round(_acc(n), 4),
                                 "gap_netlist_minus_image": round(_acc(n) - _acc(i), 4),
                                 "n_image": len(i), "n_netlist": len(n)})
    write_csv(tables / "perception_reasoning_gap.csv", gap_rows,
              ["model", "type", "image_accuracy", "netlist_accuracy", "gap_netlist_minus_image", "n_image", "n_netlist"])

    # chance baselines
    baselines = {}
    for ty in TYPE_ORDER:
        sub = [t for t in tasks if t["type"] == ty]
        if sub:
            acc, ans = best_constant_accuracy(sub, F.score)
            baselines[ty] = {"best_constant_accuracy": acc}
    write_csv(tables / "chance_baselines.csv",
              [{"type": t, "best_constant_accuracy": round(v["best_constant_accuracy"], 4)} for t, v in baselines.items()])

    # failure taxonomy (image and netlist modes)
    failures = []
    for r in rows:
        if r["correct"] or r["mode"] == "blind":
            continue
        cat, detail = classify_failure(r, metas.get(r["id"]))
        failures.append({"model": r["model"], "mode": r["mode"], "id": r["id"], "type": r["type"],
                         "difficulty": r["difficulty"], "condition": r["condition"], "truth": r["answer"],
                         "predicted": r["parsed_answer"], "category": cat, "detail": detail,
                         "reply": (r.get("raw_response") or "")[:80].replace("\n", " ")})
    write_csv(tables / "failures_labeled.csv", failures,
              ["model", "mode", "id", "type", "difficulty", "condition", "truth", "predicted", "category", "detail", "reply"])
    cat_counts = Counter((f["model"], f["mode"], f["type"], f["category"]) for f in failures)
    write_csv(tables / "error_taxonomy_summary.csv",
              [{"model": a, "mode": b, "type": c, "category": d, "count": n}
               for (a, b, c, d), n in sorted(cat_counts.items())], ["model", "mode", "type", "category", "count"])

    # plots
    made = []
    for m in models:
        for mode in MODE_ORDER:
            if plot_heatmap(rows, m, mode, plots / f"heatmap_type_difficulty_{m}_{mode}.png"):
                made.append(f"heatmap_type_difficulty_{m}_{mode}.png")
        if plot_gap(rows, m, plots / f"perception_vs_reasoning_{m}.png"):
            made.append(f"perception_vs_reasoning_{m}.png")
    img_rows = [r for r in rows if r["mode"] == "image"]
    if plot_grouped(group_acc(img_rows, ["model", "condition"], ORDERS), "condition", "model", CONDITION_ORDER,
                    "Image mode: accuracy by visual condition", plots / "accuracy_by_condition.png"):
        made.append("accuracy_by_condition.png")
    if plot_grouped(group_acc(img_rows, ["model", "difficulty"], ORDERS), "difficulty", "model", DIFFICULTY_ORDER,
                    "Image mode: accuracy by difficulty", plots / "accuracy_by_difficulty.png"):
        made.append("accuracy_by_difficulty.png")
    if plot_grouped(group_acc(img_rows, ["model", "type"], ORDERS), "type", "model", TYPE_ORDER,
                    "Image mode: accuracy by task type", plots / "accuracy_by_type.png"):
        made.append("accuracy_by_type.png")
    if plot_grouped(group_acc(rows, ["model", "mode"], ORDERS), "mode", "model", MODE_ORDER,
                    "Overall accuracy by evaluation mode", plots / "accuracy_by_mode.png"):
        made.append("accuracy_by_mode.png")
    if plot_blind(rows, {t: v["best_constant_accuracy"] for t, v in baselines.items()}, plots / "blind_vs_chance.png"):
        made.append("blind_vs_chance.png")

    findings = build_findings(rows, errors, tasks, baselines, failures)
    header = ["CIRCUITVISION BENCHMARK - KEY FINDINGS",
              f"{len(rows)} scored predictions from {len(models)} model(s): {', '.join(models)}"]
    if args.include_mock:
        header.append("WARNING: mock results included. These are random guesses, not model performance.")
    text = "\n".join(header + [""] + findings)
    (tables / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nTables: {tables}\nPlots ({len(made)}): {plots}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
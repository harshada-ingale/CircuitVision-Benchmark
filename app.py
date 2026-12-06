"""Streamlit interface for exploring CircuitVision Benchmark tasks, validation, and results."""
from __future__ import annotations

import base64
import csv
import html
import io
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import evaluate as E
import factory as F
import validate as V
from common import (
    CONDITION_ORDER,
    DIFFICULTY_ORDER,
    TYPE_ORDER,
    best_constant_accuracy,
    load_data,
    read_jsonl,
    wilson_ci,
)

ACCENT_ORANGE = "#E8913A"
VERIFIED_GREEN = "#2E9E5B"
INCORRECT_RED = "#D9383A"
NEUTRAL_GRAY = "#6B7280"
MODES = ("image", "blind", "netlist")
_USE_WIDTH_STRETCH = tuple(int(p) for p in st.__version__.split(".")[:2]) >= (1, 48)
_STRETCH_KW: dict[str, Any] = {"width": "stretch"} if _USE_WIDTH_STRETCH else {"use_container_width": True}


@st.cache_resource
def _pandas_available() -> bool:
    """Return True if pandas imports cleanly (False if blocked by an Application Control policy)."""
    try:
        import pandas  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _inject_styles() -> None:
    """Inject theme-safe custom CSS for the task card, badges, pills, and chips."""
    st.markdown(
        f"""
        <style>
        .cv-image-card {{
            background: #F4F5F7;
            border: 1px solid #D8DCE3;
            border-radius: 14px;
            padding: 14px 16px 16px 16px;
            margin-bottom: 12px;
        }}
        .cv-image-label {{
            color: {ACCENT_ORANGE};
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }}
        .cv-image-wrap {{
            background: #FFFFFF;
            border-radius: 10px;
            padding: 8px;
            border: 1px solid #E5E7EB;
        }}
        .cv-image-wrap img {{
            display: block;
            width: 100%;
            max-height: 460px;
            object-fit: contain;
            margin: 0 auto;
            border-radius: 6px;
        }}
        .cv-qa-grid {{
            display: grid;
            grid-template-columns: minmax(0, 1fr) minmax(210px, auto);
            gap: 12px;
            align-items: stretch;
            margin-bottom: 12px;
        }}
        @media (max-width: 720px) {{
            .cv-qa-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .cv-question-card {{
            background: #1B1F27;
            border: 1px solid #2E3440;
            border-radius: 12px;
            padding: 16px 18px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        .cv-question-label {{
            color: #9CA3AF;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }}
        .cv-question-text {{
            color: #F9FAFB;
            font-size: 1.04rem;
            line-height: 1.48;
            font-weight: 500;
        }}
        .cv-verified-badge {{
            background: #FFFFFF;
            border: 1.5px solid #D1D5DB;
            border-radius: 12px;
            padding: 16px 20px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: flex-start;
            min-width: 190px;
        }}
        .cv-verified-label {{
            color: {VERIFIED_GREEN};
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }}
        .cv-verified-value {{
            color: #111827;
            font-size: 1.45rem;
            font-weight: 800;
            line-height: 1.2;
        }}
        .cv-pills-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            align-items: center;
            margin-bottom: 12px;
        }}
        .cv-pill {{
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 7px 15px;
            font-size: 0.88rem;
            font-weight: 700;
            line-height: 1.2;
        }}
        .cv-pill-orange {{
            background: {ACCENT_ORANGE};
            color: #140D04;
            border: 1px solid #C87624;
        }}
        .cv-pill-green {{
            background: {VERIFIED_GREEN};
            color: #FFFFFF;
            border: 1px solid #227D47;
        }}
        .cv-pill-red {{
            background: {INCORRECT_RED};
            color: #FFFFFF;
            border: 1px solid #B02527;
        }}
        .cv-pill-gray {{
            background: {NEUTRAL_GRAY};
            color: #FFFFFF;
            border: 1px solid #4B5563;
        }}
        .cv-chips-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 14px;
        }}
        .cv-chip {{
            background: rgba(232, 145, 58, 0.14);
            border: 1px solid rgba(232, 145, 58, 0.45);
            border-radius: 8px;
            padding: 4px 10px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .cv-val-row {{
            border-radius: 8px;
            padding: 8px 12px;
            margin-bottom: 6px;
            font-size: 0.9rem;
            border: 1px solid transparent;
        }}
        .cv-val-PASS {{
            background: rgba(46, 158, 91, 0.14);
            border-color: rgba(46, 158, 91, 0.45);
        }}
        .cv-val-WARN {{
            background: rgba(232, 145, 58, 0.16);
            border-color: rgba(232, 145, 58, 0.55);
        }}
        .cv-val-FAIL {{
            background: rgba(217, 56, 58, 0.16);
            border-color: rgba(217, 56, 58, 0.55);
        }}
        .cv-val-SKIP {{
            background: rgba(107, 114, 128, 0.14);
            border-color: rgba(107, 114, 128, 0.4);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _file_mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


@st.cache_data
def load_config_cached(config_path: str, mtime: int) -> dict[str, Any]:
    """Load config.yaml merged with factory defaults."""
    _ = mtime
    p = Path(config_path)
    return F.load_config(p if p.exists() else None)


@st.cache_data
def load_tasks_cached(data_dir: str, tasks_mtime: int, meta_mtime: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load tasks.jsonl and meta.jsonl from data_dir."""
    _ = (tasks_mtime, meta_mtime)
    return load_data(data_dir)


@st.cache_data
def load_legibility_cached(csv_path: str, mtime: int) -> list[dict[str, str]]:
    """Load legibility_report.csv rows if present."""
    _ = mtime
    p = Path(csv_path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data
def load_predictions_cached(pred_path: str, mtime: int) -> list[dict[str, Any]]:
    """Load predictions.jsonl rows if present."""
    _ = mtime
    return read_jsonl(pred_path)


@st.cache_data
def load_validation_cached(report_path: str, mtime: int) -> dict[str, Any] | None:
    """Load validation_report.json if present and valid."""
    _ = mtime
    p = Path(report_path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data
def load_image_b64(img_path: str, mtime: int) -> str | None:
    """Read an image file and return its base64 string."""
    _ = mtime
    p = Path(img_path)
    if not p.exists():
        return None
    try:
        return base64.b64encode(p.read_bytes()).decode("ascii")
    except OSError:
        return None


def clean_question(text: str) -> str:
    """Strip JSON formatting instructions starting at 'Reply ONLY with JSON'."""
    return re.split(r"Reply ONLY with JSON", text, maxsplit=1)[0].strip()


def format_answer(value: Any, answer_format: str) -> str:
    """Format an answer cleanly according to answer_format."""
    if value is None:
        return "None"
    if answer_format == "int":
        try:
            return f"{int(round(float(value))):,}"
        except (TypeError, ValueError):
            return str(value)
    if answer_format == "float_tol1pct":
        try:
            return f"{float(value):,.2f} \u03a9"
        except (TypeError, ValueError):
            return str(value)
    if answer_format == "yes_no":
        s = str(value).strip().lower()
        if s in ("yes", "y", "true", "1"):
            return "Yes"
        if s in ("no", "n", "false", "0"):
            return "No"
        return str(value).strip().capitalize()
    return str(value)


def render_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    """Render a table with st.dataframe when pandas works, else clean markdown."""
    if not rows:
        st.info("No rows to display.")
        return
    cols = columns or list(rows[0].keys())
    trimmed = [{c: r.get(c, "") for c in cols} for r in rows]
    if _pandas_available():
        st.dataframe(trimmed, **_STRETCH_KW, hide_index=True)
        return
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(str(r.get(c, "")).replace("|", "\\|").replace("\n", " ") for c in cols) + " |"
        for r in trimmed
    ]
    st.markdown("\n".join([header, sep] + body))


def render_bar_chart(data_map: dict[str, float], title: str = "", y_label: str = "Count") -> None:
    """Render a bar chart via st.bar_chart when pandas is available, else matplotlib PNG."""
    if not data_map:
        st.info("No data available for chart.")
        return
    if _pandas_available():
        st.bar_chart(data_map)
        return
    labels = list(data_map.keys())
    values = [float(data_map[k]) for k in labels]
    fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=130)
    bars = ax.bar(range(len(labels)), values, color=ACCENT_ORANGE, edgecolor="#B86A1E")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel(y_label, fontsize=8.5)
    if title:
        ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    for bar, val in zip(bars, values):
        txt = f"{val:.1%}" if y_label.lower().startswith("acc") else f"{val:g}"
        ax.text(bar.get_x() + bar.get_width() / 2, val, txt, ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    st.image(buf.getvalue(), **_STRETCH_KW)


def _ordered_values(values: set[str], order: list[str]) -> list[str]:
    ordered = [v for v in order if v in values]
    extras = sorted(values - set(ordered))
    return ordered + extras


def _available_live_models(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Return enabled config models that have a real model_id and required env vars set."""
    out: list[dict[str, Any]] = []
    for m in cfg.get("models", []):
        if not m.get("enabled"):
            continue
        if "REPLACE" in str(m.get("model_id", "")):
            continue
        req = E.REQUIRED_ENV.get(m.get("provider", ""), [])
        if all(bool(os.environ.get(var)) for var in req):
            out.append(m)
    return out


def _render_task_card(
    task: dict[str, Any],
    data_dir: Path,
    hide_answer: bool,
    selected_model: str | None,
    selected_mode: str,
    pred_lookup: dict[tuple[str, str, str], dict[str, Any]],
) -> None:
    """Render the synthetic image card, dark question card, verified badge, and bottom pills."""
    img_path = data_dir / task["image"]
    b64 = load_image_b64(str(img_path), _file_mtime(img_path))
    tid = html.escape(str(task["id"]))
    if b64:
        img_html = f'<img src="data:image/png;base64,{b64}" alt="Circuit {tid}" />'
    else:
        img_html = f'<div style="padding:24px;color:#B02527;font-weight:600;">Image not found: {html.escape(str(img_path))}</div>'

    st.markdown(
        f"""
        <div class="cv-image-card">
            <div class="cv-image-label">SYNTHETIC IMAGE #{tid}</div>
            <div class="cv-image-wrap">{img_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    q_clean = html.escape(clean_question(task["question"]))
    ans_text = "••••" if hide_answer else html.escape(format_answer(task["answer"], task["answer_format"]))

    st.markdown(
        f"""
        <div class="cv-qa-grid">
            <div class="cv-question-card">
                <div class="cv-question-label">QUESTION</div>
                <div class="cv-question-text">{q_clean}</div>
            </div>
            <div class="cv-verified-badge">
                <div class="cv-verified-label">&#10003; VERIFIED</div>
                <div class="cv-verified-value">{ans_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pred = pred_lookup.get((task["id"], selected_model, selected_mode)) if selected_model else None
    if pred is not None:
        raw_parsed = pred.get("parsed_answer")
        disp_ans = format_answer(raw_parsed, task["answer_format"]) if raw_parsed is not None else "unparseable"
        model_txt = html.escape(f"{selected_model} · {selected_mode}: {disp_ans}")
        is_ok = bool(pred.get("correct"))
        verdict_cls = "cv-pill-green" if is_ok else "cv-pill-red"
        verdict_txt = "Correct" if is_ok else "Incorrect"
        pills_html = (
            f'<span class="cv-pill cv-pill-orange">{model_txt}</span>'
            f'<span class="cv-pill {verdict_cls}">{verdict_txt}</span>'
        )
    else:
        pills_html = '<span class="cv-pill cv-pill-gray">No model answer yet</span>'

    st.markdown(f'<div class="cv-pills-row">{pills_html}</div>', unsafe_allow_html=True)


def _render_verification_expander(task: dict[str, Any], meta: dict[str, Any] | None) -> None:
    """Render netlist table, stored solver_check, and live independent re-derivation."""
    with st.expander("How this answer was verified"):
        st.info("The verified answer is computed strictly from the circuit netlist and structure, never from the image pixels.")
        if meta is None:
            st.warning("No matching record in meta.jsonl for this task, so netlist and independent re-derivation are unavailable.")
            return

        resistors = meta.get("netlist", {}).get("resistors", [])
        if resistors:
            st.markdown("**Circuit Netlist**")
            net_rows = [
                {
                    "label": r.get("label", ""),
                    "node1": r.get("n1", ""),
                    "node2": r.get("n2", ""),
                    "ohms": r.get("resistance_ohm", ""),
                }
                for r in resistors
            ]
            render_table(net_rows, ["label", "node1", "node2", "ohms"])

        solver_chk = meta.get("solver_check")
        if solver_chk:
            st.markdown("**Stored Solver Check (`meta.jsonl`)**")
            st.json(solver_chk)

        try:
            derived, _ = V.rederive(task, meta, random.Random(0))
            matched = V._matches(task, derived)
            disp_derived = format_answer(derived, task["answer_format"])
            if matched:
                st.success(f"Re-derived from the netlist: {disp_derived} \u2713 matches the reference answer")
            else:
                st.error(
                    f"Re-derived from the netlist: {disp_derived} does NOT match reference answer "
                    f"{format_answer(task['answer'], task['answer_format'])}."
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not re-derive answer from netlist: {type(exc).__name__}: {exc}")


def _render_live_ask(
    task: dict[str, Any],
    meta: dict[str, Any] | None,
    mode: str,
    cfg: dict[str, Any],
    data_dir: Path,
    results_dir: Path,
) -> None:
    """Render the 'Ask a model live' section using evaluate.run_job."""
    st.subheader("Ask a model live")
    live_models = _available_live_models(cfg)
    if not live_models:
        st.info(
            "Live inference is disabled: no enabled model in config.yaml has both a real model_id and its API key "
            "set in the environment."
        )
        st.button("Run on this task", disabled=True, key="live_run_disabled")
        return

    st.warning("Running a live model call uses your configured API quota (cached in results/cache; predictions.jsonl is not modified).")
    names = [m["name"] for m in live_models]
    chosen_name = st.selectbox("Live model", names, key="live_model_select")
    chosen_cfg = dict(next(m for m in live_models if m["name"] == chosen_name))
    ev = cfg.get("evaluation", {})
    chosen_cfg.setdefault("temperature", ev.get("temperature", 0))
    chosen_cfg.setdefault("max_tokens", ev.get("max_tokens", 1024))

    if st.button("Run on this task", key="live_run_btn"):
        task_copy = dict(task)
        if meta and not task_copy.get("netlist"):
            task_copy["netlist"] = E.netlist_text(meta)
        cache_dir = results_dir / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        with st.spinner(f"Querying {chosen_name} ({mode})..."):
            rec = E.run_job(task_copy, chosen_cfg, mode, data_dir, cache_dir)
        st.session_state["live_last"] = {"task_id": task["id"], "mode": mode, "rec": rec}

    last = st.session_state.get("live_last")
    if last and last.get("task_id") == task["id"] and last.get("mode") == mode:
        rec = last["rec"]
        if rec.get("error"):
            st.error(f"Model call failed: {rec['error']}")
        else:
            ans_fmt = format_answer(rec.get("parsed_answer"), task["answer_format"])
            verdict = "Correct" if rec.get("correct") else "Incorrect"
            st.write(f"**Answer:** {ans_fmt} — **{verdict}** (latency: {rec.get('latency')}s, cached: {rec.get('cached')})")
            if rec.get("raw_response"):
                st.code(rec["raw_response"], language="json")


def render_tab_task_viewer(
    tasks: list[dict[str, Any]],
    filtered_tasks: list[dict[str, Any]],
    metas: dict[str, dict[str, Any]],
    data_dir: Path,
    results_dir: Path,
    cfg: dict[str, Any],
    selected_model: str | None,
    selected_mode: str,
    usable_preds: list[dict[str, Any]],
    include_mock: bool,
    has_mock: bool,
) -> None:
    """Render Tab 1: Task viewer."""
    if not tasks:
        st.info(f"No tasks found in `{data_dir / 'tasks.jsonl'}`. Generate data with: `python factory.py --n 72 --seed 1 --out {data_dir}`")
        return
    if not filtered_tasks:
        st.warning("No tasks match the current sidebar filters. Adjust the filters to view tasks.")
        return

    if include_mock and has_mock:
        st.warning("Mock results are random guesses, not model performance")

    n_filtered = len(filtered_tasks)
    if "task_idx" not in st.session_state:
        st.session_state["task_idx"] = 0
    idx = max(0, min(int(st.session_state["task_idx"]), n_filtered - 1))
    st.session_state["task_idx"] = idx

    c_prev, c_next, c_rand, c_jump, c_pos = st.columns([1, 1, 1, 1.5, 1.5])
    with c_prev:
        if st.button("Previous", **_STRETCH_KW, key="nav_prev"):
            st.session_state["task_idx"] = (idx - 1) % n_filtered
            st.rerun()
    with c_next:
        if st.button("Next", **_STRETCH_KW, key="nav_next"):
            st.session_state["task_idx"] = (idx + 1) % n_filtered
            st.rerun()
    with c_rand:
        if st.button("Random", **_STRETCH_KW, key="nav_rand"):
            if n_filtered > 1:
                choices = [i for i in range(n_filtered) if i != idx]
                st.session_state["task_idx"] = random.choice(choices)
            st.rerun()
    with c_jump:
        jump_val = st.text_input("Jump to ID", value="", placeholder="e.g. 000042", key="jump_to_id", label_visibility="collapsed")
        if jump_val.strip():
            target = jump_val.strip()
            match_i = next((i for i, t in enumerate(filtered_tasks) if t["id"] == target), None)
            if match_i is not None and match_i != idx:
                st.session_state["task_idx"] = match_i
                st.rerun()
            elif match_i is None:
                st.caption(f"ID `{target}` not in filtered tasks.")
    with c_pos:
        st.markdown(f"**Task {idx + 1} of {n_filtered}**")

    task = filtered_tasks[st.session_state["task_idx"]]
    meta = metas.get(task["id"])
    hide_answer = st.checkbox("Hide verified answer", value=False, key="hide_verified_answer")

    pred_lookup = {(r["id"], r["model"], r["mode"]): r for r in usable_preds}
    _render_task_card(task, data_dir, hide_answer, selected_model, selected_mode, pred_lookup)

    topology = meta.get("topology", "unknown") if meta else "unknown"
    style = meta.get("style", "unknown") if meta else "unknown"
    n_res = meta.get("resistor_count", "?") if meta else "?"
    chips = [
        f"type: {task['type']}",
        f"difficulty: {task['difficulty']}",
        f"condition: {task['condition']}",
        f"topology: {topology}",
        f"style: {style}",
        f"resistors: {n_res}",
    ]
    chips_html = "".join(f'<span class="cv-chip">{html.escape(c)}</span>' for c in chips)
    st.markdown(f'<div class="cv-chips-row">{chips_html}</div>', unsafe_allow_html=True)

    _render_verification_expander(task, meta)

    st.subheader("All model answers for this task")
    task_preds = sorted(
        [r for r in usable_preds if r["id"] == task["id"]],
        key=lambda r: (r["model"], MODES.index(r["mode"]) if r["mode"] in MODES else 99),
    )
    if task_preds:
        answer_rows = [
            {
                "model": r["model"],
                "mode": r["mode"],
                "answer": format_answer(r.get("parsed_answer"), task["answer_format"])
                if r.get("parsed_answer") is not None
                else "unparseable",
                "verdict": "Correct" if r.get("correct") else "Incorrect",
            }
            for r in task_preds
        ]
        render_table(answer_rows, ["model", "mode", "answer", "verdict"])
    else:
        st.info("No model predictions available for this task with the current settings.")

    with st.expander("Raw model reply"):
        sel_pred = pred_lookup.get((task["id"], selected_model, selected_mode)) if selected_model else None
        if sel_pred:
            st.caption(
                f"model={sel_pred['model']} | mode={sel_pred['mode']} | "
                f"latency={sel_pred.get('latency')}s | cached={sel_pred.get('cached')} | "
                f"parse_fallback={sel_pred.get('parse_fallback')}"
            )
            st.code(sel_pred.get("raw_response") or "(empty)", language="text")
        else:
            st.info("No prediction recorded for the selected model and mode on this task.")

    _render_live_ask(task, meta, selected_mode, cfg, data_dir, results_dir)


def render_tab_dataset_overview(
    tasks: list[dict[str, Any]],
    metas: dict[str, dict[str, Any]],
    data_dir: Path,
) -> None:
    """Render Tab 2: Dataset overview."""
    if not tasks:
        st.info(f"No tasks found in `{data_dir / 'tasks.jsonl'}`.")
        return

    st.subheader(f"Dataset summary ({len(tasks)} tasks)")
    types_count = Counter(t["type"] for t in tasks)
    diffs_count = Counter(t["difficulty"] for t in tasks)
    conds_count = Counter(t["condition"] for t in tasks)
    topo_count = Counter(metas.get(t["id"], {}).get("topology", "unknown") for t in tasks)
    style_count = Counter(metas.get(t["id"], {}).get("style", "unknown") for t in tasks)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**By question type**")
        render_bar_chart({k: types_count[k] for k in _ordered_values(set(types_count), TYPE_ORDER)}, "By question type")
        st.markdown("**By condition**")
        render_bar_chart({k: conds_count[k] for k in _ordered_values(set(conds_count), CONDITION_ORDER)}, "By condition")
    with c2:
        st.markdown("**By difficulty**")
        render_bar_chart({k: diffs_count[k] for k in _ordered_values(set(diffs_count), DIFFICULTY_ORDER)}, "By difficulty")
        st.markdown("**By topology**")
        render_bar_chart(dict(sorted(topo_count.items())), "By topology")

    st.markdown("**By schematic style**")
    render_bar_chart(dict(sorted(style_count.items())), "By style")

    all_types = sorted({t["type"] for t in tasks})
    all_diffs = sorted({t["difficulty"] for t in tasks})
    all_conds = sorted({t["condition"] for t in tasks})
    grid = Counter((t["type"], t["difficulty"], t["condition"]) for t in tasks)
    total_cells = len(all_types) * len(all_diffs) * len(all_conds)
    empty_cells = total_cells - len(grid)

    m1, m2, m3 = st.columns(3)
    m1.metric("Grid cells (type x difficulty x condition)", f"{len(grid)} / {total_cells}")
    m2.metric("Empty grid cells", str(empty_cells))

    leg_path = data_dir / "legibility_report.csv"
    leg_rows = load_legibility_cached(str(leg_path), _file_mtime(leg_path))
    if leg_rows:
        passed_n = sum(1 for r in leg_rows if str(r.get("passed", "")).strip().lower() == "true")
        pass_rate = passed_n / len(leg_rows)
        heights = [float(r["min_text_height_px"]) for r in leg_rows if r.get("min_text_height_px")]
        min_h = min(heights) if heights else 0.0
        m3.metric("Legibility pass rate", f"{pass_rate:.1%} ({passed_n}/{len(leg_rows)})")
        st.caption(f"Minimum label text height across {len(leg_rows)} images: {min_h:.2f} px")
    else:
        m3.metric("Legibility report", "Not found")


def render_tab_validation(results_dir: Path) -> None:
    """Render Tab 3: Validation."""
    st.info("This validation evidence is independent of any evaluated model.")
    rep_path = results_dir / "validation_report.json"
    rep = load_validation_cached(str(rep_path), _file_mtime(rep_path))
    if rep is None:
        st.warning(
            f"`{rep_path}` was not found. Create it by running:\n\n"
            f"```powershell\npython validate.py --all --results-dir {results_dir}\n```"
        )
        return

    try:
        lines, has_fail = V.summarize(rep)
    except Exception:  # noqa: BLE001
        lines, has_fail = [], False

    if lines:
        if has_fail:
            st.error("One or more validation checks reported FAIL.")
        for line in lines:
            m = re.match(r"^\[(PASS|WARN|FAIL|SKIP)\]\s*(.*)$", line)
            status, text = (m.group(1), m.group(2)) if m else ("SKIP", line)
            st.markdown(
                f'<div class="cv-val-row cv-val-{status}"><strong>[{status}]</strong> {html.escape(text)}</div>',
                unsafe_allow_html=True,
            )
    else:
        for sec, val in rep.items():
            with st.expander(sec):
                if isinstance(val, list):
                    render_table([v if isinstance(v, dict) else {"value": v} for v in val])
                elif isinstance(val, dict):
                    render_table([{"key": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v} for k, v in val.items()])
                else:
                    st.write(val)

    with st.expander("Detailed validation sections (JSON)"):
        st.json(rep)


def _group_accuracy(rows: list[dict[str, Any]], keys: list[str], orders: dict[str, list[str]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        k = tuple(str(r.get(field, "unknown")) for field in keys)
        counts[k][0] += 1
        counts[k][1] += int(bool(r.get("correct")))

    def sort_key(item: tuple[tuple[str, ...], list[int]]) -> tuple[tuple[int, str], ...]:
        parts = []
        for field, val in zip(keys, item[0]):
            ord_list = orders.get(field, [])
            parts.append((ord_list.index(val) if val in ord_list else len(ord_list), val))
        return tuple(parts)

    out = []
    for k, (n, c) in sorted(counts.items(), key=sort_key):
        lo, hi = wilson_ci(c, n)
        row = dict(zip(keys, k))
        row.update(
            n=n,
            correct=c,
            accuracy=f"{c / n:.1%}",
            accuracy_num=round(c / n, 4),
            ci_95=f"{lo:.1%} - {hi:.1%}",
        )
        out.append(row)
    return out


def render_tab_results(
    filtered_tasks: list[dict[str, Any]],
    all_valid_preds: list[dict[str, Any]],
    usable_preds: list[dict[str, Any]],
    results_dir: Path,
    include_mock: bool,
    has_mock: bool,
) -> None:
    """Render Tab 4: Results."""
    pred_path = results_dir / "predictions.jsonl"
    if not results_dir.exists() or not pred_path.exists():
        st.info(
            f"No predictions found at `{pred_path}`. Create them by running:\n\n"
            f"```powershell\npython evaluate.py --models <name> --modes image,blind,netlist --results-dir {results_dir}\n```"
        )
        return

    if not all_valid_preds:
        st.info(
            "No error-free predictions found in predictions.jsonl. Run:\n\n"
            "```powershell\npython evaluate.py --models <name> --modes image,blind,netlist\n```"
        )
        return

    if include_mock and has_mock:
        st.warning("Mock results are random guesses, not model performance")
    elif not usable_preds:
        st.warning(
            "Only mock predictions exist (ignored by default). Mock results are random guesses, not model performance. "
            "Tick 'Include mock results' in the sidebar to preview them, or run a real model with: "
            "`python evaluate.py --models <name> --modes image,blind,netlist`"
        )
        return

    if not filtered_tasks:
        st.warning("No tasks match the current sidebar filters.")
        return

    task_map = {t["id"]: t for t in filtered_tasks}
    joined: list[dict[str, Any]] = []
    for r in usable_preds:
        t = task_map.get(r["id"])
        if t is None:
            continue
        row = dict(r)
        row["type"] = t["type"]
        row["difficulty"] = t["difficulty"]
        row["condition"] = t["condition"]
        joined.append(row)

    if not joined:
        st.info("No predictions match the currently filtered tasks.")
        return

    orders = {"type": TYPE_ORDER, "difficulty": DIFFICULTY_ORDER, "condition": CONDITION_ORDER, "mode": list(MODES)}

    st.subheader("Accuracy by model and mode (95% Wilson CI)")
    overall = _group_accuracy(joined, ["model", "mode"], orders)
    render_table(overall, ["model", "mode", "n", "correct", "accuracy", "ci_95"])

    models = sorted({r["model"] for r in joined})

    st.subheader("Perception vs. reasoning gap (netlist - image)")
    gap_rows = []
    for m in models:
        img_rs = [r for r in joined if r["model"] == m and r["mode"] == "image"]
        net_rs = [r for r in joined if r["model"] == m and r["mode"] == "netlist"]
        if img_rs and net_rs:
            img_acc = sum(bool(r["correct"]) for r in img_rs) / len(img_rs)
            net_acc = sum(bool(r["correct"]) for r in net_rs) / len(net_rs)
            gap_rows.append(
                {
                    "model": m,
                    "image_accuracy": f"{img_acc:.1%}",
                    "netlist_accuracy": f"{net_acc:.1%}",
                    "gap_netlist_minus_image": f"{net_acc - img_acc:+.1%}",
                    "n_image": len(img_rs),
                    "n_netlist": len(net_rs),
                }
            )
    if gap_rows:
        render_table(gap_rows)
    else:
        st.info("Need both image and netlist predictions to compute the perception-vs-reasoning gap.")

    st.subheader("Blind accuracy vs. best constant guess")
    blind_rows = []
    for m in models:
        b_rs = [r for r in joined if r["model"] == m and r["mode"] == "blind"]
        if b_rs:
            b_tasks = [task_map[r["id"]] for r in b_rs if r["id"] in task_map]
            b_acc = sum(bool(r["correct"]) for r in b_rs) / len(b_rs)
            lo, hi = wilson_ci(sum(bool(r["correct"]) for r in b_rs), len(b_rs))
            # Weighted per-type best constant guess matches validate.py / analyze.py
            per_type_correct = 0.0
            for ty in {t["type"] for t in b_tasks}:
                sub = [t for t in b_tasks if t["type"] == ty]
                ty_acc, _ = best_constant_accuracy(sub, F.score)
                per_type_correct += ty_acc * len(sub)
            weighted_const = per_type_correct / max(len(b_tasks), 1)
            overall_const, _ = best_constant_accuracy(b_tasks, F.score)
            blind_rows.append(
                {
                    "model": m,
                    "n_blind": len(b_rs),
                    "blind_accuracy": f"{b_acc:.1%}",
                    "blind_ci_95": f"{lo:.1%} - {hi:.1%}",
                    "best_constant_per_type": f"{weighted_const:.1%}",
                    "best_constant_overall": f"{overall_const:.1%}",
                }
            )
    if blind_rows:
        render_table(blind_rows)
    else:
        st.info("No blind-mode predictions found for the filtered tasks.")

    image_rows = [r for r in joined if r["mode"] == "image"]
    chart_source = image_rows if image_rows else joined
    chart_note = "Image mode" if image_rows else "All modes"

    for dim, label in (("type", "task type"), ("difficulty", "difficulty"), ("condition", "condition")):
        st.subheader(f"Accuracy by {label}")
        tbl = _group_accuracy(joined, ["model", "mode", dim], orders)
        render_table(tbl, ["model", "mode", dim, "n", "correct", "accuracy", "ci_95"])
        agg = _group_accuracy(chart_source, [dim], orders)
        render_bar_chart({r[dim]: r["accuracy_num"] for r in agg}, f"{chart_note}: accuracy by {label}", "Accuracy")

    plots_dir = results_dir / "plots"
    plot_files = sorted(plots_dir.glob("*.png")) if plots_dir.exists() else []
    if plot_files:
        st.subheader(f"Saved plots ({plots_dir})")
        cols = st.columns(2)
        for i, p in enumerate(plot_files):
            with cols[i % 2]:
                st.image(str(p), caption=p.name, **_STRETCH_KW)


def render_tab_generate() -> None:
    """Render Tab 5: Generate new tasks into demo_data/."""
    st.subheader("Generate demo tasks into `demo_data/`")
    st.caption("Generates a separate demo dataset into `demo_data/` without modifying `data/`.")

    c1, c2 = st.columns(2)
    with c1:
        n_tasks = st.number_input("Number of tasks (n)", min_value=4, max_value=24, value=12, step=1, key="gen_n")
    with c2:
        seed = st.number_input("Seed", min_value=0, max_value=10_000_000, value=5, step=1, key="gen_seed")

    if st.button("Generate", key="gen_btn"):
        with st.spinner(f"Generating {int(n_tasks)} tasks into demo_data/..."):
            proc = subprocess.run(
                [sys.executable, "factory.py", "--n", str(int(n_tasks)), "--seed", str(int(seed)), "--out", "demo_data"],
                capture_output=True,
                text=True,
                check=False,
            )
        st.session_state["demo_gen_result"] = {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    gen_res = st.session_state.get("demo_gen_result")
    if gen_res:
        if gen_res["returncode"] == 0:
            st.success("Generated demo_data/ successfully.")
        else:
            st.error(f"factory.py exited with code {gen_res['returncode']}")
        if gen_res.get("stdout"):
            st.code(gen_res["stdout"], language="text")
        if gen_res.get("stderr"):
            st.code(gen_res["stderr"], language="text")

    if Path("demo_data/tasks.jsonl").exists():
        if st.button("Browse demo_data", key="browse_demo_btn"):
            st.session_state["pending_data_dir"] = "demo_data"
            st.session_state["task_idx"] = 0
            st.rerun()


def main() -> None:
    """Run the CircuitVision Benchmark Streamlit app."""
    st.set_page_config(page_title="CircuitVision Benchmark", layout="wide")
    _inject_styles()

    if "pending_data_dir" in st.session_state:
        st.session_state["data_dir_input"] = st.session_state.pop("pending_data_dir")

    cfg = load_config_cached("config.yaml", _file_mtime(Path("config.yaml")))
    default_data_dir = str(cfg.get("data_dir") or cfg.get("generation", {}).get("out_dir", "data"))
    default_results_dir = str(cfg.get("results_dir", "results"))

    st.title("CircuitVision Benchmark")

    with st.sidebar:
        st.header("Configuration")
        data_dir_str = st.text_input("Data directory", value=default_data_dir, key="data_dir_input").strip() or default_data_dir
        results_dir_str = st.text_input("Results directory", value=default_results_dir, key="results_dir_input").strip() or default_results_dir

        data_dir = Path(data_dir_str)
        results_dir = Path(results_dir_str)

        tasks, metas = load_tasks_cached(
            str(data_dir),
            _file_mtime(data_dir / "tasks.jsonl"),
            _file_mtime(data_dir / "meta.jsonl"),
        )

        # Reset filter defaults cleanly whenever data_dir changes
        if st.session_state.get("_last_data_dir") != str(data_dir):
            st.session_state["_last_data_dir"] = str(data_dir)
            st.session_state["task_idx"] = 0
            for k in ("f_type", "f_diff", "f_cond", "f_topo", "f_style"):
                st.session_state.pop(k, None)

        st.header("Filters")
        type_opts = _ordered_values({t["type"] for t in tasks}, TYPE_ORDER)
        diff_opts = _ordered_values({t["difficulty"] for t in tasks}, DIFFICULTY_ORDER)
        cond_opts = _ordered_values({t["condition"] for t in tasks}, CONDITION_ORDER)
        topo_opts = sorted({metas.get(t["id"], {}).get("topology", "unknown") for t in tasks})
        style_opts = sorted({metas.get(t["id"], {}).get("style", "unknown") for t in tasks})

        sel_types = st.multiselect("Type", type_opts, default=type_opts, key="f_type")
        sel_diffs = st.multiselect("Difficulty", diff_opts, default=diff_opts, key="f_diff")
        sel_conds = st.multiselect("Condition", cond_opts, default=cond_opts, key="f_cond")
        sel_topos = st.multiselect("Topology", topo_opts, default=topo_opts, key="f_topo")
        sel_styles = st.multiselect("Style", style_opts, default=style_opts, key="f_style")

        filtered_tasks = [
            t
            for t in tasks
            if t["type"] in sel_types
            and t["difficulty"] in sel_diffs
            and t["condition"] in sel_conds
            and metas.get(t["id"], {}).get("topology", "unknown") in sel_topos
            and metas.get(t["id"], {}).get("style", "unknown") in sel_styles
        ]

        st.header("Model & Mode")
        raw_preds = load_predictions_cached(
            str(results_dir / "predictions.jsonl"),
            _file_mtime(results_dir / "predictions.jsonl"),
        )
        all_valid_preds = [r for r in raw_preds if not r.get("error")]
        has_mock = any(r.get("model") == "mock" for r in all_valid_preds)
        include_mock = st.checkbox("Include mock results", value=False, key="include_mock")
        usable_preds = [r for r in all_valid_preds if include_mock or r.get("model") != "mock"]

        pred_models = sorted({r["model"] for r in usable_preds})
        cfg_models = [m["name"] for m in cfg.get("models", []) if include_mock or m.get("name") != "mock"]
        model_opts = pred_models or cfg_models
        selected_model = st.selectbox("Model", model_opts, key="model_select") if model_opts else None
        selected_mode = st.selectbox("Mode", list(MODES), key="mode_select")

        st.divider()
        st.caption(f"Tasks shown: {len(filtered_tasks)} of {len(tasks)}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Task viewer", "Dataset overview", "Validation", "Results", "Generate new tasks"]
    )
    with tab1:
        render_tab_task_viewer(
            tasks=tasks,
            filtered_tasks=filtered_tasks,
            metas=metas,
            data_dir=data_dir,
            results_dir=results_dir,
            cfg=cfg,
            selected_model=selected_model,
            selected_mode=selected_mode,
            usable_preds=usable_preds,
            include_mock=include_mock,
            has_mock=has_mock,
        )
    with tab2:
        render_tab_dataset_overview(tasks, metas, data_dir)
    with tab3:
        render_tab_validation(results_dir)
    with tab4:
        render_tab_results(filtered_tasks, all_valid_preds, usable_preds, results_dir, include_mock, has_mock)
    with tab5:
        render_tab_generate()


if __name__ == "__main__":
    main()

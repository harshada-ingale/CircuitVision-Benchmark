# Member A Handoff Notes (`factory.py`)

## 1. Shared Contract (`data/tasks.jsonl`)
Each line in `data/tasks.jsonl` has **exact** fields:
- `id`: 6-digit zero-padded string (e.g. `"000000"`)
- `image`: relative path under output dir (e.g. `"images/000000_clean.png"`)
- `type`: one of `"count"`, `"value"`, `"parallel"`, `"series"`, `"equivalent_resistance"`, `"remove_one"` (optional `"balanced"` exists behind `generation.include_balanced_question: true`, OFF by default so the default contract is unchanged)
- `difficulty`: `"easy"` (3–4 resistors), `"medium"` (5–7 resistors), `"hard"` (8–10 resistors)
- `condition`: `"clean"`, `"rotated"`, `"noisy"`, `"lowres"`
- `question`: unambiguous question naming terminals `A`/`B` and visible resistor labels, ending with JSON reply instructions (`{"answer": ...}`)
- `answer`: exact ground-truth value (`int`, full-precision `float` in Ohms, or `"yes"`/`"no"`)
- `answer_format`: `"int"`, `"float_tol1pct"`, `"yes_no"`, or `"string"`

## 2. Metadata (`data/meta.jsonl`) & Legibility (`data/legibility_report.csv`)
All extra per-task metadata lives in `data/meta.jsonl` keyed by `id`:
- `seed`, `attempt`
- `topology`: `"series_parallel"` or `"bridge"` (use this in `validate.py` to select the solver pair)
- `style`: `"ieee"` (zigzag) or `"iec"` (rectangle)
- `source_voltage_v`, `resistor_count`
- `netlist`: `{"terminals": ["A", "B"], "nodes": [...], "resistors": [{"label", "n1", "n2", "resistance_ohm", "display"}, ...]}`
- `tree`: recursive AST (`"series"`, `"parallel"`, `"R"`) for `series_parallel`; `null` for `bridge`
- `bridge_spec`: structured bridge layout metadata (`core`, `left_series`, `right_series`, `parallel_branches`) for `bridge`; `null` for `series_parallel`
- `removed_label`: resistor opened for `remove_one` (always chosen so `A` and `B` remain connected)
- `solver_check`: `{"method", "solve_nodal_ohm", "solve_secondary_ohm", "rel_diff"}`
- `layout_stats`: `{"relayout_steps", "canvas_scales", "font_shrinks", "final_font_size_pt", "final_spacing_scale"}`
- `degrade_params`: exact seed-driven degradation parameters
- `legibility`: output of `legibility_report()` (`min_text_height_px`, `min_contrast`, `min_snr`, `all_inside`, `passed`, `severity_steps_reduced`)

`data/legibility_report.csv` stores the per-image legibility gate table.

## 3. Public Entry Points in `factory.py`
Importable functions:
- `generate_circuit(...)`
- `render(circuit, style=..., config=..., rng=..., seed=...)`
- `degrade(image, layout_meta, condition=..., rng=..., config=..., item_id=...)`
- `check_layout(layout)`
- `legibility_report(image_meta, config=...)`
- `build_questions(circuit, qtype, rng=..., config=...)`
- `solve_recursive(circuit)` (series-parallel only; raises `ValueError` on bridges)
- `solve_nodal(circuit, open_label=None)` (Modified Nodal Analysis via `numpy.linalg.solve`)
- `solve_mesh(circuit, open_label=None)` (KVL fundamental-cycle mesh current analysis via `numpy.linalg.solve`)
- `verify_dual_solvers(circuit, open_label=None, rel_tol=1e-9)`
- `parse_answer(raw_response, answer_format=None)`
- `score(prediction, ground_truth, answer_format)`

CLI:
```bash
python factory.py --n 30 --seed 1 --out data --config config.yaml
```
CLI flags override `config.yaml`.

## 4. How Bridge Circuits Are Generated & Solved
- Bridge topologies appear on `medium` and `hard` difficulties at `generation.bridge_fraction` (default `0.20`), only on bridge-valid types (`count`, `value`, `equivalent_resistance`, `remove_one`). `"series"` and `"parallel"` questions are never generated for bridges.
- Layout: 5-resistor Wheatstone diamond (`tl`, `tr`, `bl`, `br`, `bridge`) with optional series leads (`A -> N_left`, `N_right -> B`) and parallel branches across `(N_left, N_right)`.
- Dual-solver verification:
  - `solve_nodal`: KCL conductance system $G V = I$ with $1\text{ A}$ injected at `A` and `B` grounded.
  - `solve_mesh`: KVL fundamental-cycle loop resistance system $R_{\text{loop}} I_{\text{loop}} = E_{\text{loop}}$ over a spanning tree + virtual $1\text{ V}$ source chord.
  - `verify_dual_solvers` enforces relative difference $< 10^{-9}$ for every circuit (and for `remove_one` subcircuits).

## 5. Known Limitations
- Synthetic schematics only (no hand-drawn sketches, scanned paper creases, or photo lighting glare).
- Two resistor drawing standards only (`ieee` zigzag and `iec` rectangle); no capacitors, inductors, diodes, or op-amps.
- Single DC voltage source placed on the bottom return loop; questions exclude the ideal source when asking for equivalent resistance between terminals `A` and `B`.
- Legibility gate uses deterministic non-OCR proxy metrics (effective text pixel height, 2x2-smoothed bounding-box contrast `(p85 - p05)/255`, white-paper background RMS SNR, and boundary containment) rather than an OCR engine.
- `rotated` condition can include occasional 90/180-degree flips (controlled by `degradation.presets.<severity>.rotated_flip_prob`), which intentionally makes text orientation harder for VLMs.


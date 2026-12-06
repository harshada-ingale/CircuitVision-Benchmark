# CircuitVision Benchmark

An automated pipeline that tests whether multimodal AI models can read electronic circuit schematics.
It generates synthetic resistor-network images, asks questions about them, and checks the answers
against reference answers that are computed from the circuit's structure and verified independently
of any model. Built for the Innodata AI Hackathon, Track 2: Visual Task Factory.

## Why this problem

Engineers, students and maintenance teams increasingly paste a schematic into an AI assistant and ask
"what is the total resistance?" or "what happens if R4 fails?". A misread connection or value gives a
wrong current, a wrong fault diagnosis or a wrong parts list, and the error looks plausible. Tracing which
wire connects to which node is exactly where vision-language models are weak, and it can be tested with
exact answers because the image is drawn from structured data.

## How it works

```
random circuit (series-parallel tree or Wheatstone bridge)
   -> render PNG (IEEE zigzag or IEC box symbols, 4 visual conditions)
   -> question + reference answer computed from the netlist (never from pixels)
   -> validation (independent solvers, re-derivation, perturbation, blind baseline, human audit)
   -> model evaluation (image / blind / netlist modes)
   -> analysis (tables, plots, failure types)
```

Task variety: 6 question types (count, value, parallel, series, equivalent resistance, remove one
resistor) x 3 difficulties (3-4, 5-7, 8-10 resistors) x 4 visual conditions (clean, rotated, noisy,
low resolution) x 2 drawing styles x 2 topologies (series-parallel, bridge).

## Setup

Python 3.10 to 3.12.

```bash
python -m venv .venv            # or: conda create -n circuitvision python=3.11 -y
# activate it, then:
python -m pip install -r requirements.txt
```

## API keys (only needed for real models)

Copy `.env.example` to `.env` and fill in only the providers you use. `.env` is git-ignored: never
commit a key.

```
GOOGLE_API_KEY=...        # Gemini
ANTHROPIC_API_KEY=...     # Claude
OPENAI_API_KEY=...        # OpenAI
OPENAI_COMPATIBLE_BASE_URL=http://localhost:11434/v1   # local open model, for example Ollama
```

Set each model's real `model_id` and `enabled: true` in the `models:` list of `config.yaml`.

## Run everything with one command

```bash
python run.py --n 72 --seed 1
```

This runs generate, validate, evaluate and analyze. With no API key it falls back to a built-in mock
model (random guesses) so you can test the pipeline offline; mock results are ignored by `analyze.py`
and must never be used as findings. The same `--seed` always produces identical tasks.

Paid or rate-limited models show how many API calls a run needs and ask for confirmation (`--yes` skips it).

## Run each stage on its own

```bash
python factory.py --n 72 --seed 1 --out data        # images, tasks.jsonl, meta.jsonl
python validate.py --all                             # validation evidence
python evaluate.py --models gemini --modes image,blind,netlist --concurrency 1
python validate.py --blind                           # blind-mode accuracy vs chance
python analyze.py                                    # tables, plots, findings
```

Useful flags: `--limit N` (random subset), `--dry-run` (count API calls, make none),
`--models a,b`, `--modes image,blind,netlist`. Every model reply is cached on disk, so reruns are free
and a run interrupted by a rate limit resumes where it stopped.

## Evaluation modes

| Mode | Input | Purpose |
|---|---|---|
| `image` | schematic image + question | the real test |
| `blind` | question only | shows the image is required (accuracy should be near chance) |
| `netlist` | circuit as text + question | isolates reasoning from perception |

The gap between netlist and image accuracy shows whether models fail at reading the picture or at the
calculation.

## How the answers are verified

All checks are independent of the models being evaluated and are run by `validate.py`:

1. Solver agreement: three solvers (recursive reduction, nodal analysis, mesh analysis) plus a separate
   implementation in `common.py` agree on randomly generated circuits, including open-resistor cases.
2. Re-derivation: every reference answer in `tasks.jsonl` is recomputed from the stored netlist.
3. Perturbation test: changing one resistor changes the answer exactly as the solvers predict, and
   (with `--render`) changes the picture.
4. Evidence checks: every resistor named in a question exists, images open, and a legibility gate
   (a pixel-statistics proxy, not OCR) passed.
5. Blind baseline: accuracy without the image is compared with the best constant guess.
6. Human audit: 40 tasks answered by hand from the images (`audit/human_audit_sheet.csv`), scored with
   `python validate.py --score-audit audit/human_audit_sheet.csv`.

The report is written to `results/validation_report.json`.

## Folder layout

```
factory.py     generator, renderer, solvers, question builder, scorer
validate.py    validation suite          evaluate.py   model runner with caching
analyze.py     tables, plots, findings   run.py        one-command pipeline
common.py      shared helpers and an independent circuit solver
config.yaml    all settings              requirements.txt, .env.example
data/          images/, tasks.jsonl, meta.jsonl, legibility_report.csv
results/       predictions.jsonl, validation_report.json, tables/, plots/
audit/         human audit sheet (key file is git-ignored)
report/        technical report
```

## Task format (`data/tasks.jsonl`, one JSON object per line)

`id`, `image`, `type`, `difficulty`, `condition`, `question`, `answer`, `answer_format`
(`int`, `float_tol1pct` for numbers scored within 1%, or `yes_no`). Circuit structure for each task is in
`data/meta.jsonl`.

## Limitations

- Synthetic, single-style drawings; real scanned or hand-drawn schematics are messier.
- Resistors and one DC source only: no capacitors, inductors or transistors.
- Series and parallel questions use the wording "connected directly"; for resistors that are not adjacent
  this can be ambiguous, and `validate.py` lists the affected tasks.
- The legibility gate is a proxy metric, not an OCR check.
- Results depend on the models tested and the dataset size; small samples carry wide confidence intervals.
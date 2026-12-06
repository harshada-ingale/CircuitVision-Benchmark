# CircuitVision Benchmark: Technical Report

Innodata AI Hackathon, Track 2: Visual Task Factory

> Items marked **TODO** need a number or a confirmation from your own files. Delete this note and the
> "Before you submit" section at the end when done.

## 1. Summary

We built an automated pipeline that generates synthetic electronic schematics (resistor networks), asks
questions about them, and checks answers against references computed from the circuit's structure,
independently of any model. We then evaluated a multimodal model in three modes: with the image, with
the question only (blind), and with the circuit given as text (netlist).

Main results (Gemini Flash-Lite, free tier, a seeded random subset of 50 of our 72 tasks):

| Mode | Accuracy | 95% CI |
|---|---|---|
| Image + question | **64.0%** (32/50) | 50% to 76% |
| Question only (blind) | **4.0%** (2/50) | 1% to 13% |
| Netlist text + question | **64.0%** (32/50) | 50% to 76% |

Findings:

1. **The image is needed.** Blind accuracy is 4%, far below the best constant guess for this task mix
   (30%). In 27 of the 50 blind replies the model wrote a placeholder answer of 0.
2. **Reading the picture was not this model's main bottleneck.** Giving it the exact connections as text did
   not raise accuracy (64% vs 64%), and 13 of the 18 tasks it got wrong with the image were also wrong with
   the text.
3. **Quantitative multi-step questions are the weakness.** Equivalent resistance was the hardest type
   (1 of 11 correct), followed by removal counterfactuals (4 of 11), while counting, value reading and
   parallel relations were near-perfect in image mode. In image mode accuracy also fell from 80% on easy
   circuits to 55% on hard ones, and bridge circuits (27%) were harder than series-parallel ones (74%),
   although these gaps are within the sampling error at this sample size (section 8).
4. **Our visual degradations (rotation, noise, low resolution) did not change accuracy** for this model at
   the mild severity used (clean 64%, degraded 64%).

These results come from a small model and a small sample (see Limitations). They are a pilot, not a
ranking of models.

## 2. Problem and application

Engineers, students and maintenance teams increasingly paste a schematic into an AI assistant and ask for
the total resistance, the effect of removing a part, or whether two parts are in parallel. Typical uses
are PCB design review, teaching, digitising old paper schematics and troubleshooting.

Errors matter because they are silent and plausible: a misread connection or value gives a wrong current,
a wrong fault diagnosis or a wrong parts list, and a confident answer is easy to trust. The task also needs
exact reasoning: tracing which wire connects to which node is a known weak spot for vision-language models,
and a correct answer is checkable to the digit.

## 3. Why synthetic images represent the real challenge

- Each image is drawn from a structured circuit, so the reference answer is known by construction and
  cannot disagree with the picture.
- The visual challenges of real schematics are present: junctions with and without dots, nested
  series/parallel blocks, Wheatstone bridges (which cannot be reduced by series/parallel rules), labels with
  units, and two drawing standards (IEEE zigzag and IEC box symbols).
- Four visual conditions: clean, rotated, noisy and low resolution, controlled by a legibility gate so that
  every label needed to answer remains readable.

Limits of the proxy are stated in section 10.

## 4. Pipeline and design decisions

```
random circuit (series-parallel tree or bridge) -> render PNG -> question + reference answer from the
netlist -> validation -> model evaluation (image / blind / netlist) -> analysis
```

Key design decisions:

- **Ground truth from structure, never from pixels.** Questions and answers are computed from the circuit
  data; the image is only a rendering of it.
- **Determinism.** One master seed controls everything, so the same command produces identical tasks.
- **Independent verification.** Several solvers and a separate re-derivation check every answer (section 6).
- **Collision-free layout.** The renderer measures rendered text boxes and regenerates or re-lays-out a
  circuit if labels, wires or components overlap.
- **Caching and resumability.** Every model reply is cached on disk, so interrupted runs resume and
  repeated runs are free.
- **Mock model.** An offline mock model lets the whole pipeline be tested with no API key; mock results are
  excluded from analysis by default.

## 5. Task variation

| Dimension | Values |
|---|---|
| Question type | count, value, parallel, series, equivalent resistance, remove one resistor |
| Difficulty | easy (3-4 resistors), medium (5-7), hard (8-10) |
| Visual condition | clean, rotated, noisy, low resolution |
| Drawing style | IEEE (zigzag), IEC (box) |
| Topology | series-parallel, Wheatstone bridge (medium and hard only) |

Tasks are balanced across the type x difficulty x condition grid. The dataset used here has 72 tasks
(`--n 72 --seed 1`). The reasoning demands differ by type: counting and value reading need perception,
parallel/series questions need topology, and equivalent resistance and removal need multi-step calculation
(bridge circuits need nodal analysis).

## 6. How reference answers are established and validated

The answers never depend on a model. `validate.py` checks:

1. **Solver agreement.** Nodal analysis, mesh analysis and recursive series-parallel reduction, plus a
   separate implementation in `common.py`, agree on 200 of 200 random circuits (maximum relative
   difference 1.8e-13), including 483 open-resistor cases.
2. **Re-derivation.** All 72 of 72 reference answers in `tasks.jsonl` match a recomputation from the stored
   netlist by separate code.
3. **Perturbation test.** Changing one resistor changed the answer exactly as the solvers predicted in
   20 of 20 cases (a netlist-level test; it does not re-render the image).
4. **Evidence checks.** No question names a missing resistor, all 72 images open, and the legibility gate
   (a pixel-statistics proxy, not OCR) passed on 72 of 72 images.
5. **Blind baseline.** Without the image, Gemini Flash-Lite scored 4.0% (n = 50), not above the best
   constant guess (30% on this subset, 36.1% across all 72 tasks).
6. **Human audit.** **TODO:** "A person answered N tasks from the images alone, without seeing the
   reference answers; agreement X/N (95% CI ...). Mismatches: ..."

One of the 12 series questions (8%) is ambiguous: the two resistors carry the same current but are not
adjacent, so "directly in series" can be read two ways. We report it rather than remove it. All 72 cells
of the type x difficulty x condition grid (6 x 3 x 4) are covered.

## 7. Evaluation setup

| Item | Value |
|---|---|
| Model | Gemini Flash-Lite (**TODO:** exact model ID from `config.yaml`), free tier |
| Pilot model | Gemini 4 Hydrogen (`gemini-4-hydrogen`): completed 2 tasks only, because the free tier allows 20 requests per day and each call took several minutes |
| Sample | 50 of 72 tasks, a seeded random subset, the same 50 in every mode |
| Modes | image, blind (question only), netlist (circuit as text) |
| Scoring | exact match for counts and yes/no; within 1% for numeric answers |
| Output format | JSON `{"answer": ...}`, parsed automatically |

Scores use one scorer shared by the whole project. One of 150 Flash-Lite replies (task `000046`) ignored the
JSON format and was handled by a fallback parser, which scored it wrong. **TODO:** check that task's
reference answer; if the model's free-text answer (547) was actually correct, say that strict scoring gives
64% and lenient scoring 66%.

## 8. Results

### 8.1 By mode

See the table in section 1. Blind accuracy (4%) is below the best-constant baseline (30%) because the model
often did not guess: 27 of the 50 blind replies were a placeholder 0 and 12 were "no". So blind mode shows
that the questions cannot be answered without the picture, but it understates what a best-effort guesser
would score.

### 8.2 By task type (correct out of n, 50 tasks)

| Type | n | Image | Blind | Netlist |
|---|---|---|---|---|
| count | 8 | 7 (88%) | 0 | 8 (100%) |
| value | 8 | 8 (100%) | 0 | 8 (100%) |
| parallel | 7 | 7 (100%) | 0 | 7 (100%) |
| series | 5 | 5 (100%) | 2 (40%) | 2 (40%) |
| equivalent resistance | 11 | 1 (9%) | 0 | 4 (36%) |
| remove one resistor | 11 | 4 (36%) | 0 | 3 (27%) |

### 8.3 By difficulty

| Difficulty | n | Image | Blind | Netlist |
|---|---|---|---|---|
| easy | 15 | 12 (80%) | 0 | 11 (73%) |
| medium | 15 | 9 (60%) | 0 | 7 (47%) |
| hard | 20 | 11 (55%) | 2 (10%) | 14 (70%) |

In image mode accuracy falls from 80% to 55%, but the 95% intervals overlap widely (easy 55% to 93%,
hard 34% to 74%), and netlist mode shows no such trend (73%, 47%, 70%). We therefore describe the
difficulty effect as a possible trend, not a result.

### 8.4 Other slices (image mode)

| Slice | Accuracy |
|---|---|
| Series-parallel topology | 74% |
| Bridge topology | 27% |
| Clean images | 64% |
| Degraded images (rotated, noisy, low resolution) | 64% |

### 8.5 Perception vs reasoning

Netlist accuracy (64%) equals image accuracy (64%). The model got 18 tasks wrong in each mode, and 13 of them
were the same tasks. The remaining 5 image-only and 5 netlist-only errors are equally many, so we see no
consistent penalty for reading the picture. On the hardest circuits netlist accuracy was higher (70% vs 55%),
a hint that reading the picture may cost something there, but the difference is within the sampling error
(n = 20). Taken together, the evidence points to the calculation as the main limit for this model, not the
perception.

One exception to "questions without calculation are easy": series-relation questions scored 2 of 5 in
netlist mode against 5 of 5 in image mode. A possible reason is that deciding "directly in series" from text
means checking that no other part touches the junction, plus the wording ambiguity noted in section 6; with
5 tasks this is only a lead.

### 8.6 Failure types

The most common failure in both modes was a numeric answer that matched none of the simple mistakes we
check for (13 in each mode); none of the wrong answers equalled "all resistors in series" or "all in
parallel". Near misses within 5% of the correct value (4 in image mode, 2 in netlist mode) look like
arithmetic or rounding slips. Examples from image mode:

| Task | Type | Difficulty | Reference | Model answer |
|---|---|---|---|---|
| 000049 | equivalent resistance | easy | 121.46 | 259.42 |
| 000017 | equivalent resistance | medium | 2818.60 | 2397.68 |
| 000006 | equivalent resistance | hard | 42.66 | 38.31 |
| 000008 | equivalent resistance | hard | 1462.40 | 1606.31 |
| 000032 | equivalent resistance | hard | 2654.91 | 2588.63 (2.5% off) |
| 000001 | remove one | hard | 9626.84 | 5378.14 |

Task 000049 is notable: an easy circuit with an error of more than a factor of two. **TODO:** open its image
and netlist and say what went wrong (for example a mis-traced connection or an arithmetic slip). In the
2-task pilot, Gemini 4 Hydrogen answered tasks 000001 and 000006 correctly where Flash-Lite did not; two
tasks are too few to conclude anything, but they show the benchmark can separate models.

**TODO:** add the plots, for example `blind_vs_chance.png` and the type-by-difficulty heatmap.

## 9. Strengths and weaknesses

- **Strengths (image mode):** reading component values (8 of 8), judging parallel and series relations
  (12 of 12) and counting resistors (7 of 8).
- **Weaknesses:** quantitative multi-step reasoning: equivalent resistance (1 of 11), removal
  counterfactuals (4 of 11), and bridge circuits, which cannot be solved by series/parallel reduction alone
  (27%). In netlist mode, series-relation questions were also weak (2 of 5).
- **Not a weakness here:** rotation, noise and reduced resolution did not change accuracy at the severity
  used.

## 10. Limitations and honest scope

- **Small sample and one small model.** 50 tasks give a 95% interval of about 14 points either way, so
  differences smaller than that (image vs netlist, easy vs hard) cannot be established. Per-type cells hold
  5 to 11 tasks. Results come from Gemini Flash-Lite, a small model, not a frontier model. The larger
  Gemini 4 Hydrogen could only be tried on 2 tasks because of free-tier limits.
- **Synthetic, single-source images.** Real schematics are messier (scans, hand drawing, other symbols).
- **Narrow circuit family.** Resistors and one DC source only: no capacitors, inductors or transistors.
- **Legibility gate is a proxy** based on pixel statistics, not OCR, and degradations were applied at mild
  severity only.
- **Question wording.** "Directly in series" can be ambiguous (section 6).
- **Blind mode** reflects a placeholder-answer behaviour, not pure guessing (section 8.1).
- **Perturbation test** was done at netlist level; it did not re-render images.

## 11. Reproducibility

```bash
python -m pip install -r requirements.txt
python run.py --n 72 --seed 1                                   # full pipeline (mock model without a key)
python factory.py --n 72 --seed 1 --out data                    # data only
python evaluate.py --models gemini-lite --limit 50 --modes image,blind,netlist --concurrency 2
python validate.py --all
python analyze.py
```

The same seed produces identical tasks. Model replies are cached, so results can be re-analysed without
new API calls. API keys are read from `.env`, which is not committed.

## 12. Tools, models and reused components

| Category | Items |
|---|---|
| Language and libraries | Python, NumPy, Matplotlib, Pillow, PyYAML, tqdm, python-dotenv |
| Models evaluated | Gemini Flash-Lite (**TODO:** model ID), Gemini 4 Hydrogen (`gemini-4-hydrogen`, 2-task pilot) |
| Model APIs | Google Gemini API, free tier (`google-genai` client) |
| AI assistants used while building | **TODO:** confirm, for example Claude (claude.ai) for design and code help and Antigravity for running and testing |
| Reused components | Standard circuit-analysis methods (nodal analysis, mesh analysis); no external datasets |

## 13. Files

`factory.py` (generator, renderer, solvers, question builder, scorer), `validate.py`, `evaluate.py`,
`analyze.py`, `run.py`, `common.py`, `config.yaml`, `data/` (images, `tasks.jsonl`, `meta.jsonl`),
`results/` (predictions, validation report, tables, plots), `audit/` (human audit sheet).

---

## Before you submit (delete this section)

- [ ] Fill every **TODO** above (search for "TODO").
- [ ] Human audit: score it and fill section 6 item 6.
- [ ] Section 7: model ID, and check the reference answer of task 000046.
- [ ] Section 8.6: inspect the image of task 000049 and explain the error; add 2 plots.
- [ ] Section 12: confirm the model IDs and the list of AI assistants you used.
- [ ] Delete the note at the top and this section.
- [ ] Make sure no API key appears anywhere in the repository.
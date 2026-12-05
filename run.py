"""run.py - one command: generate -> validate -> evaluate -> analyze.

  python run.py --n 72 --seed 1                       # free: uses the mock model if no API key is set
  python run.py --n 72 --models claude-sonnet --limit 20 --modes image,blind,netlist
  python run.py --skip-generate --skip-validate       # reuse existing data, only evaluate + analyze

Each stage is a separate script, so any stage can also be run on its own.
Paid models show the number of API calls first and ask for confirmation (use --yes to skip).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

PY = sys.executable


def stage(name: str, cmd: list[str]) -> bool:
    print(f"\n=== {name} ===\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd)
    print(f"--- {name}: {'ok' if rc == 0 else f'exit code {rc}'} in {time.time() - t0:.1f}s", flush=True)
    return rc == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n", type=int, help="number of tasks (default: generation.n in config.yaml)")
    ap.add_argument("--seed", type=int, help="master seed (default: generation.seed in config.yaml)")
    ap.add_argument("--data-dir"); ap.add_argument("--results-dir")
    ap.add_argument("--models", help="comma-separated names from config.yaml (default: every enabled model)")
    ap.add_argument("--modes", default="image,blind,netlist")
    ap.add_argument("--limit", type=int, help="evaluate only a seeded random subset of N tasks")
    ap.add_argument("--solver-n", type=int, default=500)
    ap.add_argument("--render-check", action="store_true", help="perturbation test also re-renders images")
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-analyze", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not ask before paid API calls")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}
    gen = cfg.get("generation", {})
    n = args.n or gen.get("n", 72)
    seed = args.seed if args.seed is not None else gen.get("seed", 1)
    data_dir = args.data_dir or cfg.get("data_dir") or gen.get("out_dir", "data")
    res_dir = args.results_dir or cfg.get("results_dir", "results")
    common = ["--config", args.config, "--data-dir", data_dir, "--results-dir", res_dir]
    t_start = time.time()
    summary = []

    if not args.skip_generate:
        ok = stage("1/4 generate data", [PY, "factory.py", "--config", args.config, "--n", str(n),
                                         "--seed", str(seed), "--out", data_dir])
        summary.append(("generate", ok))
        if not ok:
            return 1

    if not args.skip_validate:
        cmd = [PY, "validate.py", "--all", "--solver-n", str(args.solver_n), "--seed", str(seed)] + common
        if args.render_check:
            cmd.append("--render")
        # validation failures are reported but should not stop the pipeline
        summary.append(("validate", stage("2/4 validate", cmd)))

    use_mock = False
    if not args.skip_eval:
        sys.path.insert(0, str(Path(__file__).parent))
        import evaluate as E   # reuse its model/key detection
        models_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        usable = E.select_models(models_cfg, args.models)
        if not usable:
            print("\nNo usable model (no API key or no enabled model). Falling back to the MOCK model.")
            print("Mock results are random guesses: use them only to test the pipeline.")
            names, use_mock = "mock", True
        else:
            names = ",".join(m["name"] for m in usable)
        cmd = [PY, "evaluate.py", "--models", names, "--modes", args.modes] + common
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if not use_mock and not args.yes:
            subprocess.call(cmd + ["--dry-run"])
            try:
                if input("\nThis will call a paid API. Proceed? [y/N] ").strip().lower() != "y":
                    print("Stopped before any paid call.")
                    return 0
            except EOFError:
                print("No interactive input available; re-run with --yes to confirm.")
                return 0
        summary.append(("evaluate", stage("3/4 evaluate", cmd)))

    if not args.skip_analyze:
        cmd = [PY, "analyze.py"] + common + (["--include-mock"] if use_mock else [])
        summary.append(("analyze", stage("4/4 analyze", cmd)))

    print("\n=== SUMMARY ===")
    for name, ok in summary:
        print(f"  {name:<9} {'ok' if ok else 'FAILED / needs attention'}")
    print(f"  total runtime: {time.time() - t_start:.1f}s")
    if use_mock:
        print("  NOTE: results came from the mock model and must not be used in the report.")
    return 0 if all(ok for _, ok in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
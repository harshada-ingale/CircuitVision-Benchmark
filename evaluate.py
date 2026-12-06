"""evaluate.py (Member B) - send tasks to multimodal models, parse and score replies.

Reads   data/tasks.jsonl   (strict 8-field contract from factory.py)
        data/meta.jsonl    (only for --modes netlist: supplies the circuit netlist)
Writes  results/predictions.jsonl   one record per task x model x mode

Modes
  image    image + question               (the real test)
  blind    question only, no image        (proves the image is needed)
  netlist  netlist text + question        (isolates reasoning from perception)

Examples
  python evaluate.py --dry-run
  python evaluate.py --models mock --modes image,blind,netlist
  python evaluate.py --models claude-sonnet --limit 50
  python evaluate.py --modes image,blind,netlist          # all enabled models

Scoring uses factory.parse_answer / factory.score, so there is one scorer for the
whole project. Every response is cached on disk: reruns are free and resumable.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

import factory as F

try:
    from tqdm import tqdm
except ImportError:  # progress bar is optional
    def tqdm(it, **kw):
        return it

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

PROMPT_VERSION = "v2"   # bump to invalidate the cache if prompts change
MODES = ("image", "blind", "netlist")

RULES = (
    'Reply with ONLY a JSON object of the form {"answer": <value>} and nothing else. '
    "Resistance values are plain numbers in ohms (no units). Counts are integers. "
    'Yes/no questions are answered "yes" or "no".'
)
PROMPTS = {
    "image": "The image is a circuit schematic of a resistor network between terminals A and B, "
             "drawn with a DC voltage source.\n\nQuestion: {q}\n\n" + RULES,
    "blind": "No image is available. Make your best guess about a resistor-network schematic "
             "with terminals A and B.\n\nQuestion: {q}\n\n" + RULES,
    "netlist": "Below is the netlist of a resistor network. Each line gives a resistor name, the two "
               "nodes it connects, and its value. A and B are the circuit terminals; other node "
               "names are internal junctions.\n\n{netlist}\n\nQuestion: {q}\n\n" + RULES,
}
REQUIRED_ENV = {
    "anthropic": ["ANTHROPIC_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "gemini": ["GOOGLE_API_KEY"],
    "openai_compatible": ["OPENAI_COMPATIBLE_BASE_URL"],
    "mock": [],
}


# ------------------------------------------------------------------ providers
class QuotaExhausted(RuntimeError):
    """A per-day API quota is used up: retrying cannot help until it resets."""


_quota_blocked: set = set()          # model names whose daily quota is exhausted
_drop_temperature: set = set()   # model names that rejected the temperature parameter
_clients: dict = {}
_client_lock = threading.Lock()


def _client(key, factory_fn):
    with _client_lock:
        if key not in _clients:
            _clients[key] = factory_fn()
        return _clients[key]


def _b64(path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def _anthropic(cfg, image_path, prompt):
    import anthropic
    client = _client("anthropic", lambda: anthropic.Anthropic())
    content = []
    if image_path:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": _b64(image_path)}})
    content.append({"type": "text", "text": prompt})
    kw = {}
    if cfg.get("temperature") is not None:
        kw["temperature"] = cfg["temperature"]
    r = client.messages.create(model=cfg["model_id"], max_tokens=cfg.get("max_tokens", 1024),
                               messages=[{"role": "user", "content": content}], **kw)
    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


def _openai(cfg, image_path, prompt, compatible=False):
    from openai import OpenAI
    if compatible:
        client = _client("openai_compat", lambda: OpenAI(
            base_url=os.environ["OPENAI_COMPATIBLE_BASE_URL"],
            api_key=os.environ.get("OPENAI_COMPATIBLE_API_KEY", "none")))
    else:
        client = _client("openai", lambda: OpenAI())
    content = [{"type": "text", "text": prompt}]
    if image_path:
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(image_path)}})
    kw = {("max_tokens" if compatible else "max_completion_tokens"): cfg.get("max_tokens", 1024)}
    if cfg.get("temperature") is not None:
        kw["temperature"] = cfg["temperature"]
    r = client.chat.completions.create(model=cfg["model_id"],
                                       messages=[{"role": "user", "content": content}], **kw)
    return r.choices[0].message.content or ""


def _gemini(cfg, image_path, prompt):
    from google import genai
    from google.genai import types
    client = _client("gemini", lambda: genai.Client(api_key=os.environ["GOOGLE_API_KEY"]))
    parts = []
    if image_path:
        parts.append(types.Part.from_bytes(data=Path(image_path).read_bytes(), mime_type="image/png"))
    parts.append(prompt)
    conf = {"max_output_tokens": cfg.get("max_tokens", 1024)}
    if cfg.get("temperature") is not None:
        conf["temperature"] = cfg["temperature"]
    r = client.models.generate_content(model=cfg["model_id"], contents=parts,
                                       config=types.GenerateContentConfig(**conf))
    return r.text or ""


def _mock(cfg, image_path, prompt):
    """Deterministic fake model so the whole pipeline runs offline."""
    h = int(hashlib.sha256((prompt + str(image_path)).encode()).hexdigest(), 16)
    rng = random.Random(h)
    q = prompt.split("Question:", 1)[-1].split("Reply with ONLY", 1)[0]
    if '"yes" or "no"' in q:
        return json.dumps({"answer": rng.choice(["yes", "no"])})
    if "How many" in q:
        return json.dumps({"answer": rng.randint(3, 10)})
    return json.dumps({"answer": rng.choice([100, 220, 330, 470, 650.5, 1000, 2200])})


def ask(cfg: dict, image_path, question: str, extra_text: str | None = None) -> str:
    """Common entry point. image_path -> image mode; extra_text -> netlist mode; neither -> blind."""
    if cfg.get("name") in _drop_temperature:
        cfg = dict(cfg, temperature=None)
    if image_path:
        prompt = PROMPTS["image"].replace("{q}", question)
    elif extra_text:
        prompt = PROMPTS["netlist"].replace("{netlist}", extra_text).replace("{q}", question)
    else:
        prompt = PROMPTS["blind"].replace("{q}", question)
    p = cfg["provider"]
    if p == "anthropic":
        return _anthropic(cfg, image_path, prompt)
    if p == "openai":
        return _openai(cfg, image_path, prompt)
    if p == "openai_compatible":
        return _openai(cfg, image_path, prompt, compatible=True)
    if p == "gemini":
        return _gemini(cfg, image_path, prompt)
    if p == "mock":
        return _mock(cfg, image_path, prompt)
    raise ValueError(f"unknown provider: {p}")


def ask_with_retry(cfg, image_path, question, extra_text, retries=4, base=2.0):
    last = None
    cfg = dict(cfg)
    for attempt in range(retries + 1):
        try:
            return ask(cfg, image_path, question, extra_text)
        except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
            last = e
            msg = str(e).lower()
            # A DAILY quota cannot be fixed by waiting a few seconds: stop at once.
            if ("429" in msg or "resource_exhausted" in msg or "quota" in msg) and \
               ("per day" in msg or "perday" in msg or "daily" in msg):
                _quota_blocked.add(cfg["name"])
                raise QuotaExhausted(f"daily quota exhausted for {cfg['name']}") from e
            # Some newer models/SDKs reject the temperature parameter: drop it and retry at once.
            if "temperature" in msg and cfg.get("temperature") is not None:
                print(f"[note] {cfg['name']} rejects 'temperature'; retrying without it "
                      f"(set temperature: null in config.yaml to silence this)")
                cfg["temperature"] = None
                _drop_temperature.add(cfg["name"])
                continue
            # Bad key or a coding error: retrying cannot help, fail fast.
            if isinstance(e, (TypeError, ValueError, KeyError, AttributeError)):
                break
            if any(s in msg for s in ("401", "403", "authentication", "api key", "permission")):
                break
            if attempt < retries:
                time.sleep(base * (2 ** attempt))
    raise last


# ------------------------------------------------------------- parse + score
def has_json_answer(raw: str) -> bool:
    """True if the reply contained a proper {"answer": ...} object (else we used a fallback)."""
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1)
    for cand in [s] + re.findall(r"\{[^{}]*\}", s):
        try:
            o = json.loads(cand)
            if isinstance(o, dict) and "answer" in o:
                return True
        except (json.JSONDecodeError, TypeError):
            continue
    return False


def netlist_text(meta: dict) -> str:
    """Readable netlist built from meta.jsonl (never from the image)."""
    lines = [f"{r['label']}: {r['n1']} -- {r['n2']}, {float(r['resistance_ohm']):g} ohms"
             for r in meta["netlist"]["resistors"]]
    return "\n".join(lines)


# ---------------------------------------------------------------- cache + run
def cache_key(cfg, mode, task, data_dir: Path) -> str:
    if mode == "image":
        ev = hashlib.sha256((data_dir / task["image"]).read_bytes()).hexdigest()
    elif mode == "netlist":
        ev = hashlib.sha256(task.get("netlist", "").encode()).hexdigest()
    else:
        ev = "none"
    raw = "|".join([PROMPT_VERSION, cfg["model_id"], cfg["provider"], mode, ev, task["question"]])
    return hashlib.sha256(raw.encode()).hexdigest()


_key_locks: dict = {}
_key_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    """One lock per cache key, so identical requests are made once, not in parallel."""
    with _key_locks_guard:
        return _key_locks.setdefault(key, threading.Lock())


def _read_cache(path: Path):
    """Return (raw_response, latency) or None if missing or corrupt."""
    try:
        c = json.loads(path.read_text(encoding="utf-8"))
        return c["raw_response"], c["latency"]
    except (OSError, ValueError, KeyError):
        return None


def _write_cache(path: Path, raw: str, latency: float) -> None:
    """Atomic write: readers never see a half-written file."""
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps({"raw_response": raw, "latency": latency}), encoding="utf-8")
    os.replace(tmp, path)


def run_job(task, cfg, mode, data_dir: Path, cache_dir: Path) -> dict:
    rec = {"id": task["id"], "model": cfg["name"], "mode": mode, "raw_response": None,
           "parsed_answer": None, "correct": False, "latency": None, "error": None,
           "cached": False, "parse_fallback": False}
    if mode == "netlist" and not task.get("netlist"):
        rec["error"] = f"no netlist for id {task['id']} (is data/meta.jsonl present?)"
        return rec
    key = cache_key(cfg, mode, task, data_dir)
    path = cache_dir / f"{key}.json"
    with _lock_for(key):
        hit = _read_cache(path)
        if hit:
            raw, latency = hit
            rec["cached"] = True
        else:
            if cfg["name"] in _quota_blocked:
                rec["error"] = "skipped: daily quota exhausted for this model (rerun after it resets)"
                return rec
            t0 = time.time()
            try:
                raw = ask_with_retry(cfg, (data_dir / task["image"]) if mode == "image" else None,
                                     task["question"], task.get("netlist") if mode == "netlist" else None)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"[:500]
                return rec      # errors are NOT cached, so a rerun retries them
            latency = round(time.time() - t0, 3)
            _write_cache(path, raw, latency)
    fmt = task["answer_format"]
    parsed = F.parse_answer(raw, fmt)
    rec.update(raw_response=raw, latency=latency, parsed_answer=parsed,
               parse_fallback=not has_json_answer(raw),
               correct=bool(F.score(raw, task["answer"], fmt) >= 1.0))
    return rec


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def select_models(cfg: dict, names: str | None) -> list[dict]:
    pool = cfg["models"]
    if names:
        wanted = [n.strip() for n in names.split(",")]
        chosen = [m for m in pool if m["name"] in wanted]
        missing = set(wanted) - {m["name"] for m in chosen}
        if missing:
            raise SystemExit(f"unknown model name(s): {sorted(missing)}")
    else:
        chosen = [m for m in pool if m.get("enabled")]
    ok = []
    for m in chosen:
        absent = [v for v in REQUIRED_ENV.get(m["provider"], []) if not os.environ.get(v)]
        if absent:
            print(f"[skip] {m['name']}: missing env var(s) {absent}")
        elif "REPLACE" in str(m.get("model_id", "")):
            print(f"[skip] {m['name']}: set a real model_id in config.yaml")
        else:
            ok.append(m)
    return ok


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_tasks(data_dir: Path, limit: int | None, seed: int) -> list[dict]:
    tasks = read_jsonl(data_dir / "tasks.jsonl")
    meta_path = data_dir / "meta.jsonl"
    if meta_path.exists():
        metas = {m["id"]: m for m in read_jsonl(meta_path)}
        for t in tasks:
            if t["id"] in metas:
                t["netlist"] = netlist_text(metas[t["id"]])
    if limit and limit < len(tasks):
        tasks = sorted(random.Random(seed).sample(tasks, limit), key=lambda t: t["id"])
    return tasks


def write_predictions(path: Path, recs: dict):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs.values():
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", help="comma-separated model names from config.yaml")
    ap.add_argument("--modes", default="image", help="comma-separated: image,blind,netlist")
    ap.add_argument("--limit", type=int, help="evaluate a seeded random subset of N tasks")
    ap.add_argument("--seed", type=int, default=1, help="seed for the --limit subset")
    ap.add_argument("--data-dir"); ap.add_argument("--results-dir")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--dry-run", action="store_true", help="count calls, make none")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg.get("evaluation", {})
    data_dir = Path(args.data_dir or cfg.get("data_dir") or cfg.get("generation", {}).get("out_dir", "data"))
    res_dir = Path(args.results_dir or cfg.get("results_dir", "results"))
    cache_dir = res_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",")]
    bad = set(modes) - set(MODES)
    if bad:
        raise SystemExit(f"unknown mode(s): {sorted(bad)}")

    models = select_models(cfg, args.models)
    if not models:
        raise SystemExit("No usable models. Add API keys to .env, set model IDs in config.yaml, "
                         "or test offline with: --models mock")
    for m in models:
        m.setdefault("temperature", ev.get("temperature", 0))
        m.setdefault("max_tokens", ev.get("max_tokens", 1024))

    tasks = load_tasks(data_dir, args.limit or ev.get("limit"), args.seed)
    jobs = [(t, m, mode) for m in models for mode in modes for t in tasks]
    todo = {cache_key(m, mode, t, data_dir) for t, m, mode in jobs
            if not (mode == "netlist" and not t.get("netlist"))}
    new_calls = sum(1 for k in todo if not _read_cache(cache_dir / f"{k}.json"))
    print(f"{len(tasks)} tasks x {len(models)} model(s) x {len(modes)} mode(s) = {len(jobs)} jobs "
          f"({new_calls} unique API calls needed, {len(todo) - new_calls} already cached)")
    if args.dry_run:
        for m in models:
            print(f"  model: {m['name']} ({m['provider']}, {m['model_id']})")
        return

    pred_path = res_dir / "predictions.jsonl"
    recs: dict = {}
    if pred_path.exists():
        for r in read_jsonl(pred_path):
            recs[(r["id"], r["model"], r["mode"])] = r

    workers = args.concurrency or ev.get("concurrency", 4)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_job, t, m, mode, data_dir, cache_dir) for t, m, mode in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="evaluating"):
            r = fut.result()
            recs[(r["id"], r["model"], r["mode"])] = r
            done += 1
            if done % 50 == 0:
                write_predictions(pred_path, recs)
    write_predictions(pred_path, recs)

    ids = {t["id"] for t in tasks}
    print("\nAccuracy (errors excluded):")
    for m in models:
        for mode in modes:
            rs = [r for (i, mn, md), r in recs.items() if mn == m["name"] and md == mode and i in ids]
            ok = [r for r in rs if not r["error"]]
            if ok:
                c = sum(r["correct"] for r in ok)
                line = f"  {m['name']:>16} / {mode:<7}: {c}/{len(ok)} = {c / len(ok):.1%}"
            else:
                line = f"  {m['name']:>16} / {mode:<7}: no results"
            print(line, f"({len(rs) - len(ok)} errors)")
    if _quota_blocked:
        skipped = sum(1 for r in recs.values() if r["model"] in _quota_blocked and r["error"]
                      and "quota" in r["error"].lower())
        print("\n" + "=" * 70)
        print(f"DAILY QUOTA EXHAUSTED for: {', '.join(sorted(_quota_blocked))}  ({skipped} tasks not run)")
        print("Waiting does not help until the quota resets (Google: midnight Pacific time,")
        print("about 1:30 PM India time in winter). Finished tasks are cached, so rerunning the")
        print("same command later continues where it stopped. Or use another model/key.")
        print("=" * 70)
    print(f"\nSaved {pred_path}")


if __name__ == "__main__":
    main()
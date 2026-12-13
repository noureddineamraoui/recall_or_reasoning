#!/usr/bin/env python
"""Phase 1 generation probes (P1 row completion, P2 marker completion, P3 guided vs general, P5 slot
guessing) for one home and one model. Design: docs/phase1_plan.md.

    python scripts/run_probes.py --home aruba --raw "$DATA/aruba.txt" --exposure high \
        --outputs "$OUT" --backend ollama --model gemma3:4b

Writes <outputs>/<home>/phase1/<probe>__<model>/ with config.json, items.jsonl (the exact items, written
once and reused), preds.jsonl (one reply per item, appended as it arrives, so a disconnect loses only the
calls in flight; re-running skips what is done) and an example prompt.
"""
import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import probes  # noqa: E402
from recall_study.llm import Client  # noqa: E402

import pandas as pd  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(probe, df, home, a, table):
    if probe == "p1":
        return probes.items_p1(df, home, a.n, a.seed)
    if probe == "p2":
        return probes.items_p2(df, home, a.n, a.seed)
    if probe == "p3":
        return probes.items_p3(df, home, a.n, a.seed)
    if probe == "p5table":
        return probes.items_p5_table(table, home) if table is not None else []
    if probe == "p5acts":
        return probes.items_p5_acts(df, home)
    raise ValueError(probe)


def run_probe(probe, items, out, a, info):
    out.mkdir(parents=True, exist_ok=True)
    ip = out / "items.jsonl"
    prompts_sha = hashlib.sha1("\n\0".join(probes.SYSTEM + probes.prompt(x) for x in items).encode()).hexdigest()
    if ip.exists():
        old = [json.loads(l) for l in ip.read_text().splitlines() if l.strip()]
        old_cfg = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
        if old != json.loads(json.dumps(items)) or old_cfg.get("prompts_sha", prompts_sha) != prompts_sha:
            sys.exit(f"{out}: items or prompts differ from the earlier run in this folder (other file, n, seed "
                     f"or code version). Replies to both would be mixed: use a new --outputs folder or delete {out}.")
    else:
        ip.write_text("".join(json.dumps(x) + "\n" for x in items))
    (out / "config.json").write_text(json.dumps({**info, "probe": probe, "n_items": len(items),
                                                 "prompts_sha": prompts_sha}, indent=2))
    (out / "example_prompt.txt").write_text(probes.SYSTEM + "\n\n---\n\n" + probes.prompt(items[len(items) // 2]))
    path = out / "preds.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                done.add(r["id"])
    todo = [x for x in items if x["id"] not in done]
    log(f"{info['home']}/{probe}/{a.model}: {len(items)} items, {len(done)} done, {len(todo)} to run")
    if not todo:
        return
    client = None if a.backend == "mock" else Client(a.backend, a.model, 0.0, a.max_tokens, a.base_url)
    lock, t0, n = threading.Lock(), time.time(), 0

    def one(item):
        user = probes.prompt(item)
        h = hashlib.sha1((probes.SYSTEM + "\n" + user).encode()).hexdigest()[:16]
        if client is None:
            text, sec, err, pt, ct = probes.mock_reply(item), 0.0, None, None, None
        else:
            r = client.chat(probes.SYSTEM, user)
            text, sec, err, pt, ct = r.text, r.seconds, r.error, r.prompt_tokens, r.completion_tokens
        return {"id": item["id"], "reply": text, "seconds": round(sec, 3), "prompt_tokens": pt,
                "completion_tokens": ct, "prompt_hash": h, "error": err}

    with open(path, "a") as fh, ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(one, x) for x in todo]):
            rec = f.result()
            with lock:
                fh.write(json.dumps(rec) + "\n")
                n += 1
                if n % 50 == 0:
                    fh.flush()
                    el = time.time() - t0
                    log(f"  {n}/{len(todo)}, {el / n:.2f} s per item, ~{(len(todo) - n) * el / n / 60:.0f} min left")
    log(f"finished {n} items in {time.time() - t0:.0f} s -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True, help="name used in prompts and folders, e.g. aruba, hh101")
    ap.add_argument("--raw", required=True, help="raw CASAS file (date time sensor value [label])")
    ap.add_argument("--exposure", required=True, choices=["high", "medium", "low"])
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--probes", nargs="+", default=list(probes.PROBES), choices=list(probes.PROBES))
    ap.add_argument("--sensors", help="sensor table with columns sensor, room (P5 table); "
                                      "default homes/<home>_sensors.csv if it exists")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "vllm", "openai", "openrouter", "mock"])
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--base-url")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args()
    df = probes.read_raw(a.raw)
    summ = probes.summary(df)
    sp = Path(a.sensors) if a.sensors else ROOT / "homes" / f"{a.home}_sensors.csv"
    table = pd.read_csv(sp, dtype=str) if sp.exists() else None
    md5 = hashlib.md5(Path(a.raw).read_bytes()).hexdigest()
    info = {"home": a.home, "exposure": a.exposure, "raw": str(a.raw), "raw_md5": md5,
            "sensor_table": str(sp) if table is not None else None, "backend": a.backend, "model": a.model,
            "n": a.n, "seed": a.seed, "context_lines": probes.CTX, "temperature": 0.0,
            "max_tokens": a.max_tokens, "file": {k: v for k, v in summ.items() if k != "activities"}}
    log(f"{a.home}: {summ['n_lines']} lines, {summ['first']} -> {summ['last']}, "
        f"{summ['share_with_fraction']:.0%} with fractional seconds, {summ['n_begin_markers']} begin markers")
    tag = re.sub(r"[^A-Za-z0-9.]+", "-", a.model).strip("-")
    for probe in a.probes:
        items = build(probe, df, a.home, a, table)
        if not items:
            log(f"{a.home}/{probe}: no items (no sensor table / no begin markers / too few activities), skipped")
            continue
        run_probe(probe, items, Path(a.outputs) / a.home / "phase1" / f"{probe}__{tag}", a, info)


if __name__ == "__main__":
    main()

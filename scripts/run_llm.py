#!/usr/bin/env python
"""Run an LLM pipeline on one home's frozen test block. Resumable: re-run the same command.

    python scripts/run_llm.py --home aruba --pipeline eadllm --backend ollama --model gemma3:4b \
        --data "$OUT/aruba" --out-dir "$OUT/aruba/phase0/eadllm__gemma3-4b" --workers 4

Pilot first with --limit-days 1: the log prints seconds per call and the time left for the full block.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import homes, splits  # noqa: E402
from recall_study.config import (ADLLLM_STRIDE_S, ADLLLM_WINDOW_S, CLASSES, EVENT_WINDOW_K,  # noqa: E402
                                 EVENT_WINDOW_STEP)
from recall_study.llm import BACKENDS  # noqa: E402
from recall_study.runner import RunConfig, run  # noqa: E402

import pandas as pd  # noqa: E402


def run_name(pipeline, model, temperature, reps):
    tag = re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")
    return f"{pipeline}__{tag}" + ("" if temperature == 0 and reps == 1 else f"__T{temperature:g}x{reps}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True, choices=sorted(CLASSES))
    ap.add_argument("--pipeline", required=True, choices=["eadllm", "adlllm"])
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS) + ["mock"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="build folder of the home (build_casas.py --out)")
    ap.add_argument("--out-dir", help="default: <data>/phase0/<pipeline>__<model>")
    ap.add_argument("--sensors", help=f"default: {ROOT}/homes/<home>_sensors.csv")
    ap.add_argument("--split", help=f"default: {ROOT}/splits/<home>.json")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit-days", type=float, help="pilot on the first N days of the test block")
    ap.add_argument("--base-url", help="override the backend's URL")
    a = ap.parse_args()
    h = a.home
    ev = pd.read_parquet(Path(a.data) / f"{h}_events.parquet")
    meta = homes.load(a.sensors or ROOT / "homes" / f"{h}_sensors.csv", ev)
    meta = meta[meta.index.isin(ev["sensor"].unique())]   # prompts list only sensors that produce events
    split_path = a.split or ROOT / "splits" / f"{h}.json"
    start, end = splits.load(split_path)
    out = a.out_dir or str(Path(a.data) / "phase0" / run_name(a.pipeline, a.model, a.temperature, a.reps))
    if a.limit_days:
        out += f"__pilot{a.limit_days:g}d"
    cfg = RunConfig(home=h, pipeline=a.pipeline, backend=a.backend, model=a.model, out_dir=out,
                    temperature=a.temperature, reps=a.reps, k=EVENT_WINDOW_K, step=EVENT_WINDOW_STEP,
                    tau_s=ADLLLM_WINDOW_S, stride_s=ADLLLM_STRIDE_S, workers=a.workers,
                    max_tokens=a.max_tokens, limit_days=a.limit_days, base_url=a.base_url)
    if Path(out, "block.json").exists() and splits.check(out, split_path) != "ok":
        sys.exit(f"{out}: {splits.check(out, split_path)}. Resuming would mix two test blocks; "
                 f"use a new --out-dir or delete the old run.")
    splits.record(out, split_path)
    run(cfg, ev, meta, CLASSES[h], start, end)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Baselines without an LLM on one home's frozen test block: the supervised AL classifier (E-ADLLM's
upper bound) and the clock prior. CPU only, a few minutes per home.

    python scripts/run_baselines.py --home aruba --data "$OUT/aruba"

Writes <data>/phase0/al__rf/preds.csv and <data>/phase0/clock__prior/preds.csv (+ info.json each).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import splits  # noqa: E402
from recall_study.baselines import run_al, run_clock  # noqa: E402
from recall_study.config import CLASSES, EVENT_WINDOW_K, EVENT_WINDOW_STEP  # noqa: E402

import pandas as pd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True, choices=sorted(CLASSES))
    ap.add_argument("--data", required=True)
    ap.add_argument("--split")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--train-step", type=int, default=3, help="use every n-th training window")
    ap.add_argument("--force", action="store_true", help="redo runs whose preds.csv exists")
    a = ap.parse_args()
    h, d = a.home, Path(a.data)
    ev = pd.read_parquet(d / f"{h}_events.parquet")
    seg = pd.read_parquet(d / f"{h}_segments.parquet")
    split_path = a.split or ROOT / "splits" / f"{h}.json"
    start, end = splits.load(split_path)
    o = d / "phase0" / "clock__prior"; o.mkdir(parents=True, exist_ok=True)   # seconds: run it first
    if a.force or not (o / "preds.csv").exists():
        p, info = run_clock(seg, ev, start, end, EVENT_WINDOW_K, EVENT_WINDOW_STEP)
        p.to_csv(o / "preds.csv", index=False); (o / "info.json").write_text(json.dumps(info, indent=2, default=str))
        splits.record(o, split_path)
        print(f"clock prior: {info['label_by_hour']} -> {o}", flush=True)
    for seed in a.seeds:
        o = d / "phase0" / f"al__rf__seed{seed}"
        if not a.force and (o / "preds.csv").exists():
            print(f"AL seed {seed}: done, skipped ({o})", flush=True)
            continue
        o.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        p, info = run_al(ev, seg, start, end, EVENT_WINDOW_K, EVENT_WINDOW_STEP, a.train_step, seed=seed)
        info["seconds"] = round(time.time() - t0)
        p.to_csv(o / "preds.csv", index=False); (o / "info.json").write_text(json.dumps(info, indent=2))
        splits.record(o, split_path)
        print(f"AL seed {seed}: {len(p)} test windows, {info['n_train_windows']} training windows, "
              f"{info['seconds']} s -> {o}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Where a run's errors come from: confusion matrix (share of scored seconds, rows = truth) and F1 per class,
for one run folder, on the days it covers (pilot runs: their pilot days only).

    python scripts/inspect_run.py --run "$OUT/aruba/phase0/eadllm__gemma3-4b__pilot1d" --split "$SPL/aruba.json"
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import splits  # noqa: E402
from recall_study.casas import label_at  # noqa: E402
from recall_study.config import CLASSES, OTHER  # noqa: E402
from recall_study.evaluate import grid, held_predictions, score  # noqa: E402
from recall_study.runner import load_preds  # noqa: E402

import pandas as pd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    home = cfg.get("home") or run.parent.parent.name
    seg = pd.read_parquet(run.parent.parent / f"{home}_segments.parquet")
    start, end = splits.load(a.split)
    if cfg.get("limit_days"):
        end = min(end, start + pd.Timedelta(days=cfg["limit_days"]))
    if (run / "preds.jsonl").exists():
        p = load_preds(run)
        p = p[p["rep"] == 0]
    else:
        p = pd.read_csv(run / "preds.csv"); p["t_pred"] = pd.to_datetime(p["t_pred"], format="ISO8601")
    g = grid(start, end)
    y = label_at(g, seg)
    yhat = held_predictions(p["t_pred"].to_numpy(), p["label"].fillna(OTHER).to_numpy(), g)
    keep = yhat != None  # noqa: E711
    cm = pd.crosstab(pd.Series(y[keep], name="truth"), pd.Series(yhat[keep].astype(str), name="predicted"),
                     normalize="all").mul(100).round(1)
    s = score(seg, p, start, end, CLASSES[home])
    print(f"{run.name}: {start} -> {end}; weighted F1 {s['weighted_f1']:.3f}, macro F1 {s['macro_f1']:.3f}\n")
    print("Share of scored time (%), rows = truth, columns = prediction:\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(cm.to_string())
    print("\nF1 per class:", s["per_class_f1"])
    print("true share:  ", s["true_share"])
    print("pred share:  ", s["pred_share"])
    cm.to_csv(run / "confusion_pct.csv")


if __name__ == "__main__":
    main()

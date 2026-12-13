#!/usr/bin/env python
"""Audit E-ADLLM's published tables against each other and against our Phase 0 runs.

    python scripts/audit_published.py --outputs "$OUT"

Writes <outputs>/PUBLISHED_TABLE_AUDIT.md and <outputs>/metric_variants.csv. Two checks:

1. Consistency of the published tables (needs no runs). A weighted F1 is sum_c share_c * F1_c. For each
   home we ask, by linear programming, whether ANY vector of class shares (>= 0, summing to 1) makes
   E-ADLLM's per-class F1 (Tables VI, VII) average to its reported weighted F1 for a set of rows at once,
   allowing +-0.01 for rounding to two decimals. If a set of rows has no such vector, those rows cannot
   come from one test set scored with one metric. For the feasible sets we give the range of the
   'other' share they allow.

2. Metric variants on our runs. Each Phase 0 run is scored (a) as in the gate (1 s intervals, 'other'
   included), (b) with the seconds whose truth is 'other' removed, (c) per prediction window instead of
   per second. This shows whether a plausible metric choice brings a run to the published value.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import splits  # noqa: E402
from recall_study.casas import label_at  # noqa: E402
from recall_study.config import CLASSES, OTHER, PUBLISHED, PUBLISHED_PER_CLASS  # noqa: E402
from recall_study.evaluate import grid, held_predictions  # noqa: E402
from recall_study.runner import load_preds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

TOL = 0.01
# E-ADLLM column -> key in PUBLISHED
COLUMNS = {"gemma3:4b": ("eadllm", "gemma3:4b"), "gemma3:27b": ("eadllm", "gemma3:27b"),
           "gpt-4o-mini": ("eadllm", "gpt-4o-mini"), "adlllm": ("adlllm", "*"), "rf": ("al", "rf")}
NAMES = {"rf": "AL", "adlllm": "ADL-LLM"}


def table(home):
    cols = [c for c in COLUMNS if c in PUBLISHED_PER_CLASS[home]]
    classes = sorted(set().union(*(PUBLISHED_PER_CLASS[home][c] for c in cols)))
    F = np.array([[PUBLISHED_PER_CLASS[home][c].get(k, 0.0) for k in classes] for c in cols])
    y = np.array([PUBLISHED[(home, *COLUMNS[c])] for c in cols])
    return cols, classes, F, y


def lp(F, y, objective):
    n = F.shape[1]
    return linprog(objective, A_ub=np.vstack([F, -F]), b_ub=np.concatenate([y + TOL, -(y - TOL)]),
                   A_eq=np.ones((1, n)), b_eq=[1], bounds=[(0, 1)] * n, method="highs")


def consistency(home):
    cols, classes, F, y = table(home)
    o = classes.index(OTHER)
    out = [f"### {home.capitalize()}", "",
           "| rows (E-ADLLM columns) | one test set possible? | 'other' share allowed |", "| --- | --- | --- |"]
    sets = [cols] + [list(s) for k in range(len(cols) - 1, 0, -1) for s in itertools.combinations(cols, k)]
    for s in sets:
        idx = [cols.index(c) for c in s]
        res = lp(F[idx], y[idx], np.zeros(len(classes)))
        if res.status == 0:
            lo = lp(F[idx], y[idx], np.eye(len(classes))[o]).x[o]
            hi = lp(F[idx], y[idx], -np.eye(len(classes))[o]).x[o]
            rng = f"{lo:.2f} to {hi:.2f}"
        else:
            rng = ""
        out.append(f"| {', '.join(NAMES.get(c, c) for c in s)} | {'yes' if res.status == 0 else '**no**'} | {rng} |")
    return out


def variants(root, splits_dir):
    rows = []
    for run_dir in sorted(root.glob("*/phase0/*/")):
        home = run_dir.parent.parent.name
        if home not in CLASSES or "pilot" in run_dir.name or "__seed" in run_dir.name and "seed0" not in run_dir.name:
            continue
        seg = pd.read_parquet(root / home / f"{home}_segments.parquet")
        start, end = splits.load(Path(splits_dir) / f"{home}.json")
        if (run_dir / "preds.jsonl").exists():
            p = load_preds(run_dir)
            p = p[p["rep"] == 0][["t_pred", "label"]]
        elif (run_dir / "preds.csv").exists():
            p = pd.read_csv(run_dir / "preds.csv")
            p["t_pred"] = pd.to_datetime(p["t_pred"], format="ISO8601")
        else:
            continue
        p = p[(p["t_pred"] >= start) & (p["t_pred"] < end)]
        g = grid(start, end)
        y_t = label_at(g, seg)
        yh = held_predictions(p["t_pred"].to_numpy(), p["label"].fillna(OTHER).to_numpy(), g)
        k = yh != None  # noqa: E711
        yt, ph = y_t[k], yh[k].astype(str)
        present = [c for c in CLASSES[home] if (yt == c).any()]
        f_time = f1_score(yt, ph, labels=present, average="weighted", zero_division=0)
        no = yt != OTHER
        f_excl = f1_score(yt[no], ph[no], labels=[c for c in present if c != OTHER], average="weighted",
                          zero_division=0)
        yw = label_at(p["t_pred"], seg)
        pw = p["label"].fillna(OTHER).astype(str).to_numpy()
        f_win = f1_score(yw, pw, labels=[c for c in CLASSES[home] if (yw == c).any()], average="weighted",
                         zero_division=0)
        pipe, model = run_dir.name.split("__")[:2]
        model = model.replace("-", ":", 1) if pipe in ("eadllm", "adlllm") else model
        pub = PUBLISHED.get((home, pipe, model), PUBLISHED.get((home, pipe, "*")))
        rows.append({"home": home, "run": run_dir.name, "time_weighted": round(f_time, 3),
                     "time_weighted_excl_other": round(f_excl, 3), "window_weighted": round(f_win, 3),
                     "other_share_time": round(float((yt == OTHER).mean()), 3),
                     "other_share_windows": round(float((yw == OTHER).mean()), 3), "published": pub})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    a = ap.parse_args()
    root = Path(a.outputs)
    lines = ["# Audit of E-ADLLM's published tables", "",
             "## 1. Can the per-class tables give the reported weighted F1?", "",
             f"Linear-programming check over all class-share vectors, ±{TOL} for rounding. "
             "'no' = no single test set and metric reproduces those rows together.", ""]
    for home in ("aruba", "milan"):
        lines += consistency(home) + [""]
    v = variants(root, a.splits_dir)
    if len(v):
        v.to_csv(root / "metric_variants.csv", index=False)
        lines += ["## 2. Our runs under alternative metrics", "",
                  "time = gate metric (1 s, 'other' included); excl. other = seconds whose truth is 'other' "
                  "removed; window = one score per prediction.", "",
                  "| home | run | time | excl. other | window | 'other' share (time) | published |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for _, x in v.iterrows():
            lines.append(f"| {x['home']} | {x['run']} | {x['time_weighted']:.3f} | "
                         f"{x['time_weighted_excl_other']:.3f} | {x['window_weighted']:.3f} | "
                         f"{x['other_share_time']:.3f} | {'' if pd.isna(x['published']) else x['published']} |")
    (root / "PUBLISHED_TABLE_AUDIT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

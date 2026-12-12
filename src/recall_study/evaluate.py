"""Time-based evaluation (E-ADLLM Sec. V-C): the test block is cut into 1 s intervals; the label of an
interval is the activity in force, the prediction is the last prediction made at or before it
(persistence). Seconds before the first prediction are not scored. Weighted F1 weights classes by their
true duration; macro F1 averages the classes present in the test block (our headline metric).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .casas import label_at
from .config import METRIC_DELTA_S, OTHER


def grid(start, end, delta_s: int = METRIC_DELTA_S) -> np.ndarray:
    return np.arange(np.datetime64(pd.Timestamp(start)), np.datetime64(pd.Timestamp(end)),
                     np.timedelta64(delta_s, "s")).astype("datetime64[ns]")


def held_predictions(t_pred: np.ndarray, labels: np.ndarray, g: np.ndarray) -> np.ndarray:
    order = np.argsort(t_pred, kind="stable")
    tp, lb = np.asarray(t_pred, dtype="datetime64[ns]")[order], np.asarray(labels, dtype=object)[order]
    i = np.searchsorted(tp, g, side="right") - 1
    out = np.full(len(g), None, dtype=object)
    ok = i >= 0
    out[ok] = lb[i[ok]]
    return out


def score(seg: pd.DataFrame, preds: pd.DataFrame, start, end, classes: list[str]) -> dict:
    """preds: columns t_pred, label (None = unparsed -> scored as 'other')."""
    g = grid(start, end)
    y = label_at(g, seg)
    p = held_predictions(preds["t_pred"].to_numpy(), preds["label"].fillna(OTHER).to_numpy(), g)
    keep = p != None  # noqa: E711  (object array)
    y, p = y[keep], p[keep].astype(str)
    present = [c for c in classes if (y == c).any()]
    pc = f1_score(y, p, labels=present, average=None, zero_division=0)
    return {"weighted_f1": float(f1_score(y, p, labels=present, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
            "accuracy": float((y == p).mean()),
            "scored_seconds": int(keep.sum()), "unscored_seconds_before_first_pred": int((~keep).sum()),
            "per_class_f1": json.dumps({c: round(float(v), 4) for c, v in zip(present, pc)}),
            "true_share": json.dumps({c: round(float((y == c).mean()), 4) for c in present}),
            "pred_share": json.dumps({c: round(float((p == c).mean()), 4) for c in sorted(set(p))})}


def majority(preds: pd.DataFrame) -> pd.DataFrame:
    """Several repetitions per window -> majority label and agreement (E-ADLLM's confidence).
    Ties: the label of the lowest repetition index among the tied ones (deterministic)."""
    rows = []
    for wid, g in preds.sort_values("rep").groupby("wid", sort=False):
        labs = g["label"].fillna(OTHER).tolist()
        counts = pd.Series(labs).value_counts()
        top = counts[counts == counts.max()].index
        lab = next(x for x in labs if x in top)
        rows.append({"wid": wid, "t_pred": g["t_pred"].iat[0], "label": lab,
                     "confidence": counts.max() / len(labs), "n_reps": len(labs)})
    return pd.DataFrame(rows)

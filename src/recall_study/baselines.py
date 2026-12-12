"""Baselines that need no LLM.

AL (Krishnan & Cook 2014, as used by E-ADLLM): event windows of k events, features = time of the first
and last event (hours since midnight), the window's span (s), one count per sensor of ON events, and
the last event's sensor (one-hot); a Random Forest predicts the label of the last event. E-ADLLM trains
it on the whole recording outside the 21-day test block.

Clock prior: the most common label in the training period for each hour of the day (time-weighted).
It sees no sensor at all, and bounds what a model can score from the time of day alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .casas import label_at
from .windows import event_windows


def _features(ev: pd.DataFrame, ends: np.ndarray, k: int, sensors: list[str]) -> np.ndarray:
    ts = ev["ts"].to_numpy(dtype="datetime64[ns]")
    sid = ev["sensor"].map({s: i for i, s in enumerate(sensors)}).fillna(-1).astype(int).to_numpy()
    on = (ev["state"] == "ON").to_numpy()
    secs = (ts - ts.astype("datetime64[D]")).astype("timedelta64[s]").astype(float) / 3600.0
    S = len(sensors)
    X = np.zeros((len(ends), 3 + 2 * S), dtype=np.float32)
    for r, i in enumerate(ends):
        a = i - k + 1
        X[r, 0], X[r, 1] = secs[a], secs[i]
        X[r, 2] = (ts[i] - ts[a]) / np.timedelta64(1, "s")
        ids = sid[a:i + 1][on[a:i + 1]]
        ids = ids[ids >= 0]
        np.add.at(X[r], 3 + ids, 1)
        if sid[i] >= 0:
            X[r, 3 + S + sid[i]] = 1
    return X


def run_al(ev: pd.DataFrame, seg: pd.DataFrame, start, end, k: int, step: int, train_step: int = 3,
           max_train: int = 200_000, seed: int = 0, n_estimators: int = 100,
           min_samples_leaf: int = 5) -> tuple[pd.DataFrame, dict]:
    """Memory: a fully grown tree costs ~15 MB per 100k noisy training windows, so 300 such trees on
    Aruba's 400k windows can exceed Colab's RAM. min_samples_leaf=5 shrinks trees ~5x; with 100 trees
    and at most 200k windows the forest stays well under 1 GB."""
    sensors = sorted(ev["sensor"].unique())
    ts = ev["ts"]
    in_test = (ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end))
    idx = np.arange(len(ev))
    tr_end = idx[(idx >= k - 1) & ~in_test.to_numpy()][::train_step]
    # a training window must not reach into the test block
    tr_end = tr_end[~in_test.to_numpy()[np.clip(tr_end - k + 1, 0, None)]]
    rng = np.random.default_rng(seed)
    if len(tr_end) > max_train:
        tr_end = np.sort(rng.choice(tr_end, max_train, replace=False))
    Xtr = _features(ev, tr_end, k, sensors)
    ytr = ev["label"].to_numpy()[tr_end]
    clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, n_jobs=-1,
                                 random_state=seed)
    clf.fit(Xtr, ytr)
    wins = event_windows(ev, start, end, k, step)
    te_end = np.array([int(w.wid[1:]) for w in wins])
    pred = clf.predict(_features(ev, te_end, k, sensors))
    out = pd.DataFrame({"wid": [w.wid for w in wins], "t_pred": [w.t_pred for w in wins], "label": pred})
    nodes = int(sum(e.tree_.node_count for e in clf.estimators_))
    return out, {"n_train_windows": int(len(tr_end)), "n_features": int(Xtr.shape[1]), "train_step": train_step,
                 "n_estimators": n_estimators, "min_samples_leaf": min_samples_leaf, "max_train": max_train,
                 "total_tree_nodes": nodes}


def run_clock(seg: pd.DataFrame, ev: pd.DataFrame, start, end, k: int, step: int) -> tuple[pd.DataFrame, dict]:
    t_first, t_last = ev["ts"].min(), ev["ts"].max()
    minutes = pd.date_range(t_first.ceil("min"), t_last.floor("min"), freq="min")
    minutes = minutes[(minutes < pd.Timestamp(start)) | (minutes >= pd.Timestamp(end))]
    lab = pd.Series(label_at(minutes, seg), index=minutes)
    by_hour = lab.groupby(lab.index.hour).agg(lambda s: s.value_counts().idxmax())
    wins = event_windows(ev, start, end, k, step)
    out = pd.DataFrame({"wid": [w.wid for w in wins], "t_pred": [w.t_pred for w in wins],
                        "label": [by_hour.get(w.t_pred.hour) for w in wins]})
    return out, {"label_by_hour": by_hour.to_dict()}

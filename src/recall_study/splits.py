"""The test block: TEST_DAYS contiguous whole days per home, chosen once and frozen in splits/<home>.json.

E-ADLLM says only that it "extracted three weeks (21 days) ... verifying that these selected periods
provided a representative distribution of all activities". OUR rule makes that reproducible: among all
blocks of whole days, keep those that contain the largest number of classes (each with at least
`min_instances` instances), and among them pick the block whose time share per class is closest
(Jensen-Shannon) to the whole recording; ties -> earliest block. Classes missing from the chosen block
(rare ones that never co-occur with the others within 21 days) are listed as exempt.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OTHER


def _shares(seg: pd.DataFrame, t0, t1) -> pd.Series:
    s = seg[(seg["start"] < t1)].copy()
    s["end"] = s["start"].shift(-1).fillna(t1).clip(upper=t1)
    s["start"] = s["start"].clip(lower=t0)
    s = s[s["end"] > s["start"]]
    d = (s["end"] - s["start"]).dt.total_seconds().groupby(s["label"]).sum()
    return d / d.sum()


def _instances(seg: pd.DataFrame, t0, t1) -> pd.Series:
    s = seg[(seg["start"] >= t0) & (seg["start"] < t1) & (seg["label"] != OTHER)]
    return s.groupby("label").size()


def _js(p: pd.Series, q: pd.Series) -> float:
    idx = p.index.union(q.index)
    p, q = p.reindex(idx, fill_value=0).to_numpy(), q.reindex(idx, fill_value=0).to_numpy()
    m = (p + q) / 2

    def kl(a, b):
        nz = a > 0
        return float((a[nz] * np.log2(a[nz] / b[nz])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def choose(seg: pd.DataFrame, end: pd.Timestamp, days: int, classes: list[str], min_instances: int = 1,
           events: pd.Series | None = None, min_day_share: float = 0.2) -> dict:
    """`events`: timestamps of the clean events. A block is allowed only if every one of its days has at least
    `min_day_share` x the median daily event count: a day without data would be scored as one long 'other'."""
    first = seg["start"].min().normalize() + pd.Timedelta(days=1)   # skip the partial first day
    last = end.normalize()                                         # and the partial last day
    total = _shares(seg, first, last)
    starts = pd.date_range(first, last - pd.Timedelta(days=days), freq="D")
    per_day = None
    if events is not None:
        per_day = events.dt.normalize().value_counts()
        floor = min_day_share * float(per_day.median())
    cands, n_gappy = [], 0
    for t0 in starts:
        t1 = t0 + pd.Timedelta(days=days)
        if per_day is not None:
            counts = per_day.reindex(pd.date_range(t0, t1 - pd.Timedelta(days=1), freq="D"), fill_value=0)
            if (counts < floor).any():
                n_gappy += 1
                continue
        inst = _instances(seg, t0, t1)
        have = [c for c in classes if c != OTHER and inst.get(c, 0) >= min_instances]
        cands.append((t0, t1, have, _shares(seg, t0, t1)))
    if not cands:
        raise RuntimeError(f"no {days}-day block without a gap day ({n_gappy} blocks had one); lower min_day_share")
    most = max(len(c[2]) for c in cands)
    ok = [(t0, t1, sh, have) for t0, t1, have, sh in cands if len(have) == most]
    t0, t1, sh, have = min(ok, key=lambda x: (_js(x[2], total), x[0]))
    required = have
    exempt = [c for c in classes if c != OTHER and c not in have]
    return {"start": str(t0), "end": str(t1), "days": days, "rule": "most classes present, then min JS divergence to whole recording",
            "js_divergence": round(_js(sh, total), 5), "n_candidate_blocks": len(cands), "n_blocks_rejected_for_gap_days": n_gappy,
            "min_day_share": min_day_share, "n_valid_blocks": len(ok),
            "required_classes": required, "exempt_classes_too_rare": exempt,
            "test_time_share": sh.round(4).to_dict(), "whole_time_share": total.round(4).to_dict()}


def save(block: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(block, indent=2))


def fingerprint(path: str | Path) -> dict:
    """What a run records about its test block: dates and a checksum of the block file."""
    import hashlib
    raw = Path(path).read_bytes()
    b = json.loads(raw)
    return {"start": str(pd.Timestamp(b["start"])), "end": str(pd.Timestamp(b["end"])),
            "sha256": hashlib.sha256(raw).hexdigest(), "file": Path(path).name}


def record(run_dir: str | Path, split_path: str | Path):
    """Write <run_dir>/block.json (called by every Phase 0 run before it starts)."""
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    Path(run_dir, "block.json").write_text(json.dumps(fingerprint(split_path), indent=2))


def check(run_dir: str | Path, split_path: str | Path, t_pred=None) -> str:
    """'ok' | 'MISMATCH: ...' | 'unrecorded, predictions inside block' | 'unrecorded, predictions OUTSIDE block'.
    Runs made before block.json existed are checked by their prediction times instead."""
    f = Path(run_dir, "block.json")
    cur = fingerprint(split_path)
    if f.exists():
        rec = json.loads(f.read_text())
        if (rec["start"], rec["end"]) != (cur["start"], cur["end"]):
            return f"MISMATCH: run used {rec['start']} -> {rec['end']}, block file now {cur['start']} -> {cur['end']}"
        return "ok"
    if t_pred is None or len(t_pred) == 0:
        return "unrecorded"
    t = pd.to_datetime(pd.Series(t_pred), format="ISO8601")
    inside = (t.min() >= pd.Timestamp(cur["start"])) and (t.max() < pd.Timestamp(cur["end"]))
    return "unrecorded, predictions inside block" if inside else "unrecorded, predictions OUTSIDE block"


def load(path: str | Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    b = json.loads(Path(path).read_text())
    return pd.Timestamp(b["start"]), pd.Timestamp(b["end"])

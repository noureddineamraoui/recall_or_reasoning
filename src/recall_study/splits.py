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


def choose(seg: pd.DataFrame, end: pd.Timestamp, days: int, classes: list[str], min_instances: int = 1) -> dict:
    first = seg["start"].min().normalize() + pd.Timedelta(days=1)   # skip the partial first day
    last = end.normalize()                                         # and the partial last day
    total = _shares(seg, first, last)
    starts = pd.date_range(first, last - pd.Timedelta(days=days), freq="D")
    cands = []
    for t0 in starts:
        t1 = t0 + pd.Timedelta(days=days)
        inst = _instances(seg, t0, t1)
        have = [c for c in classes if c != OTHER and inst.get(c, 0) >= min_instances]
        cands.append((t0, t1, have, _shares(seg, t0, t1)))
    if not cands:
        raise RuntimeError(f"recording shorter than {days} whole days")
    most = max(len(c[2]) for c in cands)
    ok = [(t0, t1, sh, have) for t0, t1, have, sh in cands if len(have) == most]
    t0, t1, sh, have = min(ok, key=lambda x: (_js(x[2], total), x[0]))
    required = have
    exempt = [c for c in classes if c != OTHER and c not in have]
    return {"start": str(t0), "end": str(t1), "days": days, "rule": "most classes present, then min JS divergence to whole recording",
            "js_divergence": round(_js(sh, total), 5), "n_candidate_blocks": len(cands), "n_valid_blocks": len(ok),
            "required_classes": required, "exempt_classes_too_rare": exempt,
            "test_time_share": sh.round(4).to_dict(), "whole_time_share": total.round(4).to_dict()}


def save(block: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(block, indent=2))


def load(path: str | Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    b = json.loads(Path(path).read_text())
    return pd.Timestamp(b["start"]), pd.Timestamp(b["end"])

"""Sensor metadata: for each sensor its type, room and the item or area it watches.

E-ADLLM's prompt needs these three columns but the paper does not publish its table. We write a
template from the data (`write_template`), the room and item columns are filled BY HAND from the
CASAS floor plan of the home and committed to `homes/<home>_sensors.csv`. `hints` lists, per sensor,
the activities during which it fires most: a cross-check for typos only, never a source for the
room (that would put label information into a zero-shot prompt).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import OTHER

COLS = ["sensor", "type", "room", "item"]


def write_template(ev: pd.DataFrame, out: Path) -> Path:
    t = (ev.groupby("sensor").agg(type=("type", "first"), n_events=("state", "size"))
         .reset_index().sort_values("sensor"))
    t["room"], t["item"] = "", ""
    t[["sensor", "type", "room", "item", "n_events"]].to_csv(out, index=False)
    return out


def hints(ev: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    on = ev[(ev["state"] == "ON") & (ev["label"] != OTHER)]
    c = on.groupby(["sensor", "label"]).size().rename("n").reset_index()
    c["share"] = c["n"] / c.groupby("sensor")["n"].transform("sum")
    c = c.sort_values(["sensor", "n"], ascending=[True, False]).groupby("sensor").head(top)
    return (c.assign(s=lambda d: d["label"] + " " + (100 * d["share"]).round(0).astype(int).astype(str) + "%")
            .groupby("sensor")["s"].apply("; ".join).rename("most_active_during").reset_index())


def load(path: str | Path, ev: pd.DataFrame | None = None) -> pd.DataFrame:
    m = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in COLS if c not in m.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    m = m[COLS]
    need = m if ev is None else m[m["sensor"].isin(ev["sensor"].unique())]   # e.g. temperature rows may stay blank
    empty = need[(need["room"].str.strip() == "") | (need["item"].str.strip() == "")]
    if len(empty):
        raise ValueError(f"{path}: room/item not filled for {len(empty)} sensors: "
                         f"{', '.join(empty['sensor'].head(10))}{' ...' if len(empty) > 10 else ''}")
    if ev is not None:
        unknown = sorted(set(ev["sensor"]) - set(m["sensor"]))
        if unknown:
            raise ValueError(f"{path}: sensors in the data but not in the table: {unknown[:10]}")
    return m.set_index("sensor")

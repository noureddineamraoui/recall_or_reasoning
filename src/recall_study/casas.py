"""Parse a raw CASAS file into (1) clean ON/OFF sensor events and (2) ground-truth activity segments.

Raw lines look like  `2010-11-04 00:03:50.209589 M003 ON Sleeping begin`  (Aruba) or
`2009-10-16 00:01:04.000059 M017 ON` (Milan). Real files contain typos (ON0, OF, ONc, `O`), missing
microseconds, tab separators, temperature readings and unclosed activities; each fix is counted and
written to the build's audit so nothing is changed silently.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DROP_TYPES, LABEL_MAPS, OTHER, SENSOR_TYPES

LINE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})[ T\t]+(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?)\s+(\S+)\s+(\S+)\s*(.*)$")


def sensor_type(sensor: str) -> str:
    m = re.match(r"^([A-Za-z]+)", sensor)
    prefix = m.group(1).upper() if m else ""
    return SENSOR_TYPES.get(prefix, SENSOR_TYPES.get(prefix[:1], "unknown"))


def normalise_value(v: str) -> str | None:
    """ON/OFF for binary sensors (doors: OPEN -> ON, CLOSE -> OFF); None if not binary."""
    u = v.upper()
    if u.startswith("OF") or u.startswith("CLOSE"):
        return "OFF"
    if u.startswith("ON") or u.startswith("OPEN"):
        return "ON"
    return None   # e.g. a bare "O" (Milan) is ambiguous: dropped and counted


@dataclass
class ParseReport:
    lines: int = 0
    bad_lines: int = 0
    no_microseconds: int = 0
    value_fixed: Counter = field(default_factory=Counter)     # raw value -> count, when not exactly ON/OFF/OPEN/CLOSE
    non_binary_dropped: Counter = field(default_factory=Counter)  # sensor type -> count
    repeated_state_dropped: int = 0
    unsorted_lines: int = 0
    marker_unknown: Counter = field(default_factory=Counter)
    end_without_begin: Counter = field(default_factory=Counter)
    begin_while_open: Counter = field(default_factory=Counter)
    unclosed_at_eof: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {k: (dict(v.most_common()) if isinstance(v, Counter) else v) for k, v in self.__dict__.items()}


def read_raw(path: str | Path, rep: ParseReport) -> pd.DataFrame:
    """All parsable lines: ts, sensor, raw value, activity marker (name, begin|end) if any."""
    rows = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            rep.lines += 1
            m = LINE.match(line)
            if not m:
                if line.strip():
                    rep.bad_lines += 1
                continue
            d, t, sensor, value, rest = m.groups()
            if "." not in t:
                rep.no_microseconds += 1
            act, mark = None, None
            toks = rest.split()
            if len(toks) >= 2 and toks[-1].lower() in ("begin", "end"):
                act, mark = "_".join(toks[:-1]), toks[-1].lower()
            elif len(toks) == 1 and toks[0].lower() not in ("begin", "end"):
                act, mark = None, None
            rows.append((f"{d} {t}", sensor, value, act, mark))
    df = pd.DataFrame(rows, columns=["ts", "sensor", "value", "activity", "marker"])
    df["ts"] = pd.to_datetime(df["ts"], format="ISO8601")   # fractional seconds optional
    rep.unsorted_lines = int((df["ts"].diff().dt.total_seconds() < 0).sum())
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def segments(raw: pd.DataFrame, home: str, rep: ParseReport) -> pd.DataFrame:
    """Piecewise-constant ground truth: rows (start, label). The label in force is the most recently
    begun activity that is still open (a stack handles the rare nested activity); no open activity
    -> 'other'. Raw names go through LABEL_MAPS[home]."""
    lab = LABEL_MAPS[home]
    marks = raw[raw["marker"].notna()]
    stack: list[str] = []
    out = [(raw["ts"].iloc[0], OTHER)]
    for ts, act, mark in zip(marks["ts"], marks["activity"], marks["marker"]):
        if act not in lab:
            rep.marker_unknown[act] += 1
            continue
        if mark == "begin":
            if act in stack:
                rep.begin_while_open[act] += 1
                stack.remove(act)
            stack.append(act)
        else:
            if act not in stack:
                rep.end_without_begin[act] += 1
                continue
            stack.remove(act)
        cur = lab[stack[-1]] if stack else OTHER
        if cur != out[-1][1]:
            out.append((ts, cur))
    for a in stack:
        rep.unclosed_at_eof[a] += 1
    seg = pd.DataFrame(out, columns=["start", "label"])
    return seg[~seg["start"].duplicated(keep="last")].reset_index(drop=True)


def clean_events(raw: pd.DataFrame, rep: ParseReport) -> pd.DataFrame:
    """Binary ON/OFF events only; consecutive identical states of one sensor removed (E-ADLLM's
    'redundant events' cleaning)."""
    ev = raw[["ts", "sensor", "value"]].copy()
    ev["type"] = ev["sensor"].map(sensor_type)
    drop = ev["type"].isin(DROP_TYPES)
    for t, n in ev.loc[drop, "type"].value_counts().items():
        rep.non_binary_dropped[t] += int(n)
    ev = ev[~drop]
    ev["state"] = ev["value"].map(normalise_value)
    odd = ~ev["value"].str.upper().isin(["ON", "OFF", "OPEN", "CLOSE"])
    for v, n in ev.loc[odd, "value"].value_counts().items():
        rep.value_fixed[str(v)] += int(n)
    nb = ev["state"].isna()
    for t, n in ev.loc[nb, "type"].value_counts().items():
        rep.non_binary_dropped[f"{t} (unparsable value)"] += int(n)
    ev = ev[~nb]
    prev = ev.groupby("sensor")["state"].shift()
    rep_mask = prev.eq(ev["state"])
    rep.repeated_state_dropped = int(rep_mask.sum())
    ev = ev[~rep_mask]
    return ev[["ts", "sensor", "type", "state"]].reset_index(drop=True)


def label_at(times: pd.Series | np.ndarray, seg: pd.DataFrame) -> np.ndarray:
    """Ground-truth label in force at each time."""
    starts = seg["start"].to_numpy(dtype="datetime64[ns]")
    i = np.searchsorted(starts, np.asarray(times, dtype="datetime64[ns]"), side="right") - 1
    lab = seg["label"].to_numpy()
    return np.where(i >= 0, lab[np.clip(i, 0, None)], OTHER)


def build(raw_path: str | Path, home: str) -> tuple[pd.DataFrame, pd.DataFrame, ParseReport]:
    rep = ParseReport()
    raw = read_raw(raw_path, rep)
    seg = segments(raw, home, rep)
    ev = clean_events(raw, rep)
    ev["label"] = label_at(ev["ts"], seg)
    return ev, seg, rep

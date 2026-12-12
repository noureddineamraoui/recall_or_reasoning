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
    layout: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {k: (dict(v.most_common()) if isinstance(v, Counter) else v) for k, v in self.__dict__.items()}


def read_raw(path: str | Path, rep: ParseReport) -> pd.DataFrame:
    """Raw CASAS `data` file (space-separated) or a CSV export of it; the layout is detected."""
    with open(path, "r", errors="replace") as fh:
        head = [ln for ln in (fh.readline() for _ in range(20)) if ln.strip()]
    # raw CASAS text, space- OR tab-separated (Milan uses tabs): annotated lines have more fields than
    # the others, which a table reader would drop as malformed, so the line parser handles it
    if head and LINE.match(head[0]) and "," not in head[0] and ";" not in head[0]:
        rep.layout = {"format": "raw CASAS text (date time sensor value [activity begin|end]), "
                                + ("tab-separated" if "\t" in head[0] else "space-separated")}
        return read_text(path, rep)
    if str(path).lower().endswith((".csv", ".tsv")) or any(d in head[0] for d in (",", ";", "\t")):
        return read_table(path, rep)
    rep.layout = {"format": "raw CASAS text (date time sensor value [activity begin|end])"}
    return read_text(path, rep)


def read_text(path: str | Path, rep: ParseReport) -> pd.DataFrame:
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


RE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RE_TIME = re.compile(r"^\d{1,2}:\d{2}:\d{2}(\.\d+)?$")
RE_TS = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{1,2}:\d{2}:\d{2}(\.\d+)?")
RE_SENSOR = re.compile(r"^[A-Za-z]{1,3}\d{2,4}[A-Za-z]?$")
BINARY = {"ON", "OFF", "OPEN", "CLOSE"}
NAMES = {  # header name (lower case, no spaces/underscores) -> role
    "ts": {"timestamp", "datetime", "ts", "time_stamp"}, "date": {"date", "day"},
    "time": {"time", "hour"}, "sensor": {"sensor", "sensorid", "sensorname", "device", "id"},
    "value": {"value", "state", "message", "status", "sensorvalue", "reading"},
    "activity": {"activity", "label", "annotation", "activitylabel", "act"},
    "marker": {"marker", "beginend", "event", "phase", "tag"},
}
NO_ACTIVITY = {"", "nan", "none", "null", "other", "idle", "-", "unknown"}


def _key(s: str) -> str:
    return re.sub(r"[\s_]+", "_", str(s).strip()).lower()


def _share(col: pd.Series, pred) -> float:
    v = col[col.str.strip() != ""].head(2000)
    return float(v.map(pred).mean()) if len(v) else 0.0


def read_table(path: str | Path, rep: ParseReport) -> pd.DataFrame:
    """A CSV/TSV export of a CASAS home. Roles (timestamp or date+time, sensor, value, activity, marker)
    come from header names when there is a header, otherwise from the content of the columns. Labels may
    be begin/end markers (raw CASAS style) or an activity on every row; both are handled."""
    import csv
    with open(path, "r", errors="replace") as fh:
        sample = fh.read(20000)
    delim = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    n_lines = sum(1 for ln in open(path, "r", errors="replace") if ln.strip())
    width = max(len(ln.split(delim)) for ln in sample.splitlines()[:-1] if ln.strip())
    df = pd.read_csv(path, sep=delim, header=None, names=range(width + 2), dtype=str, keep_default_na=False,
                     on_bad_lines="skip", engine="c", skipinitialspace=True)
    df = df.loc[:, (df != "").any()]   # drop the spare columns if empty
    df = df.apply(lambda c: c.str.strip())
    first = df.iloc[0].tolist()
    has_header = not any(RE_DATE.match(x) or RE_TS.match(x) for x in first)
    if has_header:
        df.columns = [re.sub(r"[\s_]+", "", str(c)).lower() for c in first]
        df = df.iloc[1:].reset_index(drop=True)
    else:
        df.columns = [f"c{i}" for i in range(df.shape[1])]
    rep.lines = n_lines
    rep.bad_lines = n_lines - len(df) - int(has_header)
    role: dict[str, str] = {}
    if has_header:
        for col in df.columns:
            for r, names in NAMES.items():
                if col in names and r not in role:
                    role[r] = col
    free = [c for c in df.columns if c not in role.values()]
    known = {_key(k) for m in LABEL_MAPS.values() for k in m}
    tests = {"ts": lambda x: bool(RE_TS.match(x)), "date": lambda x: bool(RE_DATE.match(x)),
             "time": lambda x: bool(RE_TIME.match(x)), "sensor": lambda x: bool(RE_SENSOR.match(x)),
             "value": lambda x: x.upper() in BINARY,
             "marker": lambda x: x.lower() in ("begin", "end"),
             "activity": lambda x: _key(x.rsplit(" ", 1)[0] if x.lower().endswith((" begin", " end")) else x) in known}
    for r in ["ts", "date", "time", "sensor", "value", "marker", "activity"]:
        if r in role or (r in ("date", "time") and "ts" in role) or (r == "ts" and "date" in role):
            continue
        best = max(free, key=lambda c: _share(df[c], tests[r]), default=None)
        if best is not None and _share(df[best], tests[r]) > (0.5 if r != "activity" else 0.05):
            role[r] = best
            free.remove(best)
    missing = [r for r in ("sensor", "value") if r not in role] + ([] if "ts" in role or
                                                                    {"date", "time"} <= set(role) else ["timestamp"])
    if missing:
        raise ValueError(f"{path}: could not find column(s) {missing}. Columns and first row: "
                         f"{dict(zip(df.columns, df.iloc[0].tolist()))}. Rename the header or tell us the layout.")
    ts = df[role["ts"]] if "ts" in role else df[role["date"]] + " " + df[role["time"]]
    rep.no_microseconds = int((~ts.str.contains(r"\.\d", regex=True)).sum())
    out = pd.DataFrame({"ts": pd.to_datetime(ts, format="ISO8601", errors="coerce"),
                        "sensor": df[role["sensor"]], "value": df[role["value"]]})
    bad_ts = out["ts"].isna()
    rep.bad_lines += int(bad_ts.sum())
    act = df[role["activity"]] if "activity" in role else pd.Series("", index=df.index)
    mark = df[role["marker"]].str.lower() if "marker" in role else pd.Series("", index=df.index)
    inline = act.str.lower().str.endswith((" begin", " end"))
    mark = mark.where(~inline, act.str.rsplit(" ", n=1).str[-1].str.lower())
    act = act.where(~inline, act.str.rsplit(" ", n=1).str[0])
    style = "markers" if mark.isin(["begin", "end"]).any() else ("per_row" if "activity" in role else "none")
    if style == "none":
        raise ValueError(f"{path}: no activity column found (columns: {list(df.columns)})")
    if style == "markers":
        out["activity"] = act.where(mark.isin(["begin", "end"]), None).map(lambda a: None if a is None else _key(a))
        out["marker"] = mark.where(mark.isin(["begin", "end"]), None)
    else:
        out["activity"] = act.map(_key)
        out["marker"] = None
    out = out[~bad_ts]
    rep.layout = {"format": "table", "delimiter": delim, "header": has_header, "roles": role, "label_style": style}
    rep.unsorted_lines = int((out["ts"].diff().dt.total_seconds() < 0).sum())
    out = out.sort_values("ts", kind="stable").reset_index(drop=True)
    out.attrs["label_style"] = style
    return out


def segments(raw: pd.DataFrame, home: str, rep: ParseReport) -> pd.DataFrame:
    """Piecewise-constant ground truth: rows (start, label). With begin/end markers, the label in force
    is the most recently begun activity that is still open (a stack handles nested activities, and a doubled annotation
    "A begin, A begin, A end, A end" stays open until the last end);
    no open activity -> 'other'. With an activity on every row, the label changes where the row label
    changes. Raw names go through LABEL_MAPS[home] (case and spaces ignored)."""
    lab = {_key(k): v for k, v in LABEL_MAPS[home].items()}
    if raw.attrs.get("label_style") == "per_row":
        names = raw["activity"].fillna("")
        unknown = names[~names.isin(lab) & ~names.isin(NO_ACTIVITY)]
        for a, n in unknown.value_counts().items():
            rep.marker_unknown[a] += int(n)
        lbl = names.map(lab).fillna(OTHER)
        change = lbl.ne(lbl.shift())
        seg = pd.DataFrame({"start": raw.loc[change, "ts"].to_numpy(), "label": lbl[change].to_numpy()})
        return seg[~seg["start"].duplicated(keep="last")].reset_index(drop=True)
    raw = raw.assign(activity=raw["activity"].map(lambda a: a if a is None else _key(a)))
    marks = raw[raw["marker"].notna()]
    stack: list[str] = []
    out = [(raw["ts"].iloc[0], OTHER)]
    for ts, act, mark in zip(marks["ts"], marks["activity"], marks["marker"]):
        if act not in lab:
            rep.marker_unknown[act] += 1
            continue
        if mark == "begin":
            if act in stack:
                rep.begin_while_open[act] += 1   # doubled annotation: kept open until the matching end
            stack.append(act)
        else:
            if act not in stack:
                rep.end_without_begin[act] += 1
                continue
            del stack[len(stack) - 1 - stack[::-1].index(act)]   # remove the latest occurrence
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

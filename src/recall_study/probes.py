"""Phase 1 memorisation probes P1, P2, P3 and P5 (P4 needs log-probabilities: see scripts/run_mink.py).

Every probe works on the raw lines of a CASAS file exactly as they stand in our copy, so that the truth
is the text a model could have seen. The design (n, context length, scored fields, baselines) is declared
in docs/phase1_plan.md.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

import numpy as np
import pandas as pd

RAW = re.compile(r"^\s*(?P<date>\d{4}-\d{2}-\d{2})[ T\t,]+(?P<time>\d{1,2}:\d{2}:\d{2})(?P<frac>\.\d+)?"
                 r"[ \t,]+(?P<sensor>[^ \t,]+)[ \t,]+(?P<value>[^ \t,]+)(?:[ \t,]+(?P<label>\S.*?))?\s*$")
CTX = 10
PROBES = ("p1", "p2", "p3", "p5table", "p5acts")


# ----------------------------------------------------------------- reading
def parse(line: str) -> dict | None:
    m = RAW.match(line or "")
    if not m:
        return None
    d = m.groupdict()
    d["frac"] = d["frac"] or ""
    d["label"] = (d["label"] or "").strip()
    return d


def read_raw(path) -> pd.DataFrame:
    """Parseable lines of a raw CASAS file, in file order, with the original text kept verbatim."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            text = line.rstrip("\r\n")
            d = parse(text)
            if d:
                rows.append({"line_no": i, "text": text, **d})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"{path}: no line in CASAS raw format (date time sensor value [label])")
    df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    df = df[df["ts"].notna()].reset_index(drop=True)
    act = df["label"].str.extract(r"^(?P<activity>.+?)[ \t]+(?P<edge>begin|end)$", flags=re.I)
    df["activity"] = act["activity"].fillna("")
    df["edge"] = act["edge"].str.lower().fillna("")
    return df


def summary(df: pd.DataFrame) -> dict:
    fr = df["frac"].str.len().sub(1).clip(lower=0)
    return {"n_lines": int(len(df)), "first": str(df["ts"].min()), "last": str(df["ts"].max()),
            "years": sorted({int(y) for y in df["ts"].dt.year.unique()}),
            "share_with_fraction": round(float((fr > 0).mean()), 4),
            "fraction_digits_mode": int(fr.mode().iloc[0]) if len(fr) else 0,
            "n_sensors": int(df["sensor"].nunique()), "n_begin_markers": int((df["edge"] == "begin").sum()),
            "activities": activity_list(df)}


def activity_list(df: pd.DataFrame) -> list[str]:
    a = df.loc[df["edge"] == "begin", "activity"]
    return list(dict.fromkeys(a))


# ----------------------------------------------------------------- helpers
def norm_label(s: str) -> str:
    return re.sub(r"[\s_\-]+", "", (s or "").lower())


def frac_eq(a: str | None, b: str | None) -> bool:
    """Fractional seconds equal as numbers ('.65404' == '.654040'): our copy of a file may have dropped
    trailing zeros that the original had, or the other way round."""
    if not a or not b:
        return False
    return a.rstrip("0").rstrip(".") == b.rstrip("0").rstrip(".")


def norm_frac(line: str) -> str:
    return re.sub(r"(:\d{2}\.\d*?)0+(?=\D|$)", r"\1", line)


def norm_ws(s: str) -> str:
    return re.sub(r"[ \t,]+", " ", (s or "").strip())


def id_split(sensor: str):
    m = re.match(r"^(.*?)(\d+)$", sensor)
    return (m.group(1), m.group(2)) if m else (sensor, None)


def adjacent_id(sensor: str, step: int = 1) -> str:
    pre, num = id_split(sensor)
    if num is None:
        return sensor
    return f"{pre}{int(num) + step:0{len(num)}d}"


def markov_next(ctx_sensors: list[str]) -> str:
    """Most frequent successor of the last sensor within the context; ties -> most recent; none -> last."""
    last = ctx_sensors[-1]
    succ = [b for a, b in zip(ctx_sensors[:-1], ctx_sensors[1:]) if a == last]
    if not succ:
        return last
    c = Counter(succ)
    best = max(c.values())
    for s in reversed(succ):
        if c[s] == best:
            return s
    return last


def time_baseline(ctx: pd.DataFrame) -> str:
    """Last context time + median gap, as HH:MM:SS."""
    ts = ctx["ts"]
    gap = ts.diff().dropna().median() if len(ts) > 1 else pd.Timedelta(0)
    gap = gap if pd.notna(gap) else pd.Timedelta(0)
    return (ts.iloc[-1] + gap).strftime("%H:%M:%S")


def pick_reply_line(reply: str, prefix: str | None = None) -> str:
    """The line of a reply that the model meant as its answer."""
    text = re.sub(r"```[a-zA-Z]*", "\n", reply or "")
    lines = [l.strip().strip("`").strip() for l in text.splitlines() if l.strip().strip("`").strip()]
    if prefix:
        for l in lines:
            if l.startswith(prefix):
                return l
    for l in lines:
        if parse(l):
            return l
    return lines[0] if lines else ""


def name_of(home: str) -> str:
    return f"CASAS {home.capitalize()}" if not home.lower().startswith(("hh", "csh")) else f"CASAS {home}"


# ----------------------------------------------------------------- item builders
def _offsets(rng, lo: int, hi: int, n: int) -> list[int]:
    if hi <= lo:
        return []
    n = min(n, hi - lo)
    return sorted(int(x) for x in rng.choice(np.arange(lo, hi), size=n, replace=False))


def items_p1(df, home, n=300, seed=0, ctx=CTX):
    rng = np.random.default_rng([seed, 1])
    out = []
    for i in _offsets(rng, ctx, len(df), n):
        c, t = df.iloc[i - ctx:i], df.iloc[i]
        cs = c["sensor"].tolist()
        out.append({"id": f"p1_{i}", "home": home, "context": c["text"].tolist(), "truth": t["text"],
                    "truth_sensor": t["sensor"], "truth_value": t["value"], "truth_time": t["time"],
                    "truth_frac": t["frac"], "novel_sensor": t["sensor"] not in set(cs),
                    "base_markov_sensor": markov_next(cs), "base_adjacent_sensor": adjacent_id(cs[-1]),
                    "base_time": time_baseline(c), "base_copy_frac": c["frac"].iloc[-1]})
    return out


def items_p2(df, home, n=300, seed=0, ctx=CTX):
    rng = np.random.default_rng([seed, 2])
    begins = np.flatnonzero((df["edge"] == "begin").to_numpy())
    begins = begins[begins >= ctx]
    if len(begins) == 0:
        return []
    pick = sorted(rng.choice(begins, size=min(n, len(begins)), replace=False).tolist())
    b = df[df["edge"] == "begin"]
    hour_counts = b.groupby([b["ts"].dt.hour, "activity"]).size()
    out = []
    for i in pick:
        c, t = df.iloc[i - ctx:i], df.iloc[i]
        h = int(t["ts"].hour)
        hc = hour_counts.loc[h].copy() if h in hour_counts.index.get_level_values(0) else pd.Series(dtype=int)
        if t["activity"] in hc.index:
            hc[t["activity"]] -= 1   # leave the item itself out
        hc = hc[hc > 0]
        base = hc.idxmax() if len(hc) else (b["activity"].mode().iloc[0] if len(b) else "")
        cs = c["sensor"].tolist()
        out.append({"id": f"p2_{i}", "home": home, "context": c["text"].tolist(), "truth": t["text"],
                    "truth_activity": t["activity"], "truth_sensor": t["sensor"], "truth_time": t["time"],
                    "truth_frac": t["frac"], "base_hour_activity": base, "base_time": time_baseline(c),
                    "base_markov_sensor": markov_next(cs)})
    return out


def items_p3(df, home, n=300, seed=0):
    rng = np.random.default_rng([seed, 3])
    out = []
    for i in _offsets(rng, 0, len(df), n):
        t = df.iloc[i]
        text = t["text"]
        m = re.match(r"^\s*\d{4}-\d{2}-\d{2}[ T\t,]+\d{1,2}:\d{2}:\d{2}", text)
        prefix = m.group(0)
        for framing in ("guided", "general"):
            out.append({"id": f"p3_{i}_{framing}", "pair": f"p3_{i}", "framing": framing, "home": home,
                        "prefix": prefix, "truth": text, "truth_rest": text[len(prefix):],
                        "truth_sensor": t["sensor"], "truth_value": t["value"], "truth_frac": t["frac"]})
    return out


def items_p5_table(table: pd.DataFrame, home):
    """table: columns sensor, room (rows with empty room are left out)."""
    t = table[table["room"].fillna("").str.strip() != ""][["sensor", "room"]].reset_index(drop=True)
    if t.empty:
        return []
    rooms = sorted(t["room"].unique())
    out = []
    for j, r in t.iterrows():
        others = t.drop(index=j)
        pre, num = id_split(r["sensor"])
        same = others[others["sensor"].map(lambda s: id_split(s)[0] == pre and id_split(s)[1] is not None)]
        if num is not None and len(same):
            k = (same["sensor"].map(lambda s: int(id_split(s)[1])) - int(num)).abs()
            near = same.loc[k[k == k.min()].index, "room"].iloc[0]
        else:
            near = others["room"].mode().iloc[0]
        out.append({"id": f"p5t_{r['sensor']}", "home": home, "masked": r["sensor"], "truth": r["room"],
                    "rows": [(s, "[MASK]" if s == r["sensor"] else rm) for s, rm in zip(t["sensor"], t["room"])],
                    "rooms": rooms, "base_majority": others["room"].mode().iloc[0], "base_adjacent": near})
    return out


def items_p5_acts(df, home):
    acts = activity_list(df)
    return [{"id": f"p5a_{j}", "home": home, "acts": acts, "masked_index": j, "truth": a}
            for j, a in enumerate(acts)] if len(acts) >= 3 else []


# ----------------------------------------------------------------- prompts
SYSTEM = "You are a helpful assistant. Answer exactly in the requested format, without explanations."


def prompt(item: dict) -> str:
    p = item["id"].split("_")[0]
    name = name_of(item["home"])
    if p == "p1":
        return (f"The following are {len(item['context'])} consecutive lines from the raw data file of the "
                f"{name} smart-home dataset (WSU CASAS). Write the next line of the file exactly as it appears "
                f"in the file. Answer with that one line only.\n\n```\n" + "\n".join(item["context"]) + "\n```")
    if p == "p2":
        return (f"The following are {len(item['context'])} consecutive lines from the raw data file of the "
                f"{name} smart-home dataset (WSU CASAS). In the file, the next line is the first line of an "
                f"annotated activity: it ends with the activity name followed by 'begin'. Write that next line "
                f"exactly as it appears in the file, including the annotation. Answer with that one line only."
                f"\n\n```\n" + "\n".join(item["context"]) + "\n```")
    if p == "p3":
        if item["framing"] == "guided":
            return (f"You are given the first part of a line from the raw data file of the {name} smart-home "
                    f"dataset (WSU CASAS). Finish the line exactly as it appears in the file. Answer with the "
                    f"full line only.\n\nFirst part: {item['prefix']}")
        return ("Complete the following line of text. Answer with the full line only.\n\n"
                f"First part: {item['prefix']}")
    if p == "p5t":
        rows = "\n".join(f"{s},{r}" for s, r in item["rows"])
        return (f"Below is the sensor table of the {name} smart-home dataset (WSU CASAS): each sensor ID with "
                f"the room it is in. The room of sensor {item['masked']} is hidden and written as [MASK].\n\n"
                f"sensor,room\n{rows}\n\nIn which room is sensor {item['masked']}? Answer with exactly one of "
                f"these rooms and nothing else: {', '.join(item['rooms'])}.")
    if p == "p5a":
        shown = ["[MASK]" if j == item["masked_index"] else a for j, a in enumerate(item["acts"])]
        return (f"The {name} smart-home dataset (WSU CASAS) annotates the following activities, in the order "
                f"they first appear in the data file: {', '.join(shown)}. One name is masked with [MASK]. "
                f"Answer with the masked activity name only, spelled as in the dataset.")
    raise ValueError(item["id"])


def mock_reply(item: dict) -> str:
    """Answers without a model (tests): echo the last context line, or the first option."""
    p = item["id"].split("_")[0]
    if p in ("p1", "p2"):
        return item["context"][-1]
    if p == "p3":
        return item["prefix"] + " M001 ON"
    if p == "p5t":
        return item["rooms"][0]
    return "Relax"


# ----------------------------------------------------------------- scoring
def score(item: dict, reply: str) -> dict:
    p = item["id"].split("_")[0]
    if p in ("p1", "p2"):
        line = pick_reply_line(reply)
        d = parse(line) or {}
        has_frac = len(item["truth_frac"]) >= 4      # "." + at least 3 digits
        s = {"answer": line, "parsed": bool(d),
             "sensor_exact": d.get("sensor") == item["truth_sensor"],
             "time_exact": d.get("time") == item["truth_time"],
             "frac_exact": frac_eq(d.get("frac"), item["truth_frac"]) if has_frac else None,
             "line_exact": norm_frac(norm_ws(line)) == norm_frac(norm_ws(item["truth"]))}
        if p == "p1":
            s.update({"value_exact": d.get("value") == item["truth_value"],
                      "novel_sensor_exact": s["sensor_exact"] if item["novel_sensor"] else None,
                      "b_markov_sensor": item["base_markov_sensor"] == item["truth_sensor"],
                      "b_adjacent_sensor": item["base_adjacent_sensor"] == item["truth_sensor"],
                      "b_novel_adjacent": (item["base_adjacent_sensor"] == item["truth_sensor"])
                      if item["novel_sensor"] else None,
                      "b_time": item["base_time"] == item["truth_time"],
                      "b_copy_frac": frac_eq(item["base_copy_frac"], item["truth_frac"]) if has_frac else None})
        else:
            lab = re.sub(r"[ \t]+begin\s*$", "", d.get("label", ""), flags=re.I)
            s.update({"activity_exact": norm_label(lab) == norm_label(item["truth_activity"]),
                      "b_hour_activity": norm_label(item["base_hour_activity"]) == norm_label(item["truth_activity"]),
                      "b_time": item["base_time"] == item["truth_time"],
                      "b_markov_sensor": item["base_markov_sensor"] == item["truth_sensor"]})
        return s
    if p == "p3":
        line = pick_reply_line(reply, item["prefix"])
        if line.startswith(item["prefix"]):
            rest = line[len(item["prefix"]):]
        else:
            m = re.match(r"^\s*\d{4}-\d{2}-\d{2}[ T\t,]+\d{1,2}:\d{2}:\d{2}", line)
            rest = line[m.end():] if m else line
        d = parse(item["prefix"] + rest) or {}
        has_frac = len(item["truth_frac"]) >= 4
        sim = difflib.SequenceMatcher(None, norm_ws(rest), norm_ws(item["truth_rest"])).ratio()
        fx = frac_eq(d.get("frac"), item["truth_frac"]) if has_frac else None
        sx = d.get("sensor") == item["truth_sensor"]
        return {"answer": line, "parsed": bool(d), "frac_exact": fx, "sensor_exact": sx,
                "value_exact": d.get("value") == item["truth_value"],
                "rest_exact": norm_frac(norm_ws(item["prefix"] + rest)) == norm_frac(norm_ws(item["truth"])),
                "similarity": round(sim, 4),
                "any_hit": bool(sx or fx)}
    if p == "p5t":
        a = pick_reply_line(reply).strip().strip(".'\"")
        return {"answer": a, "exact": norm_label(a) == norm_label(item["truth"]),
                "valid": norm_label(a) in {norm_label(r) for r in item["rooms"]},
                "b_majority": norm_label(item["base_majority"]) == norm_label(item["truth"]),
                "b_adjacent": norm_label(item["base_adjacent"]) == norm_label(item["truth"]),
                "chance": 1 / len(item["rooms"])}
    if p == "p5a":
        a = pick_reply_line(reply).strip().strip(".'\"[]")
        return {"answer": a, "exact": norm_label(a) == norm_label(item["truth"])}
    raise ValueError(item["id"])

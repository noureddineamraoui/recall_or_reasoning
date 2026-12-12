#!/usr/bin/env python
"""Draft a home's sensor table from CASAS's own sensor names.

CASAS re-released its homes in 2025 (Zenodo 10.5281/zenodo.15708568) with every sensor renamed after its
location (Bedroom, KitchenArea, Bed, FrontDoor, ...). The events are the same as in the original files,
so matching the two files on (timestamp, value) gives the official name of every original sensor ID,
without reading the floor plan by hand and without looking at activity labels.

    python scripts/map_sensor_names.py --home aruba --raw $DATA/aruba.txt \
        --named $ROOT/data/casas/data/aruba.csv --out $OUT/aruba

Writes <out>/<home>_sensors_DRAFT.csv: sensor, type, room, item, casas_name, agreement, n_matched,
needs_review. Room and item are proposed from the name by fixed rules (below); rows with
needs_review = yes must be checked on the floor plan. Then save as homes/<home>_sensors.csv and commit.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import casas  # noqa: E402
from recall_study.casas import ParseReport, sensor_type  # noqa: E402

import pandas as pd  # noqa: E402

ROOMS = {"bathroom", "bedroom", "kitchen", "living room", "dining room", "office", "hall", "hallway",
         "entry", "entryway", "foyer", "closet", "laundry", "laundry room", "garage", "guest room",
         "master bedroom", "master bathroom", "guest bathroom", "den", "study", "pantry", "lounge",
         "work area", "workspace", "tv room", "porch", "basement", "stairs", "utility room", "other room",
         "entrance"}
ITEM_ROOM = {  # item word -> room it stands in (used only when the name is an item, not a room)
    "bed": "bedroom", "bath": "bathroom", "shower": "bathroom", "toilet": "bathroom", "sink": "kitchen",
    "stove": "kitchen", "fridge": "kitchen", "refrigerator": "kitchen", "pantry": "kitchen",
    "medicine": "kitchen", "cabinet": "kitchen", "office chair": "office", "desk": "office",
    "chair": "living room", "armchair": "living room", "couch": "living room", "sofa": "living room",
    "tv": "living room", "dining table": "dining room", "table": "dining room", "front door": "entry",
    "back door": "entry", "garage door": "garage", "door": "entry", "wardrobe": "bedroom", "dresser": "bedroom",
    "outside door": "entrance", "lounge chair": "living room",
}


def words(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", name).lower().strip()


def propose(name: str, typ: str = "motion") -> tuple[str, str, bool]:
    """-> room, item, needs_review. A door sensor named after a room watches that room's door."""
    if words(name) in ROOMS:                          # e.g. WorkArea, OtherRoom: the name IS the room
        r = words(name)
        return r, (f"{r} door" if typ == "door" else r), False
    area = name.endswith("Area")
    base = name[:-4] if area else name
    m = re.match(r"^(.*[a-z])([A-Z])$", base)        # BedroomA -> Bedroom + A
    suffix = f" {m.group(2)}" if m else ""
    base = m.group(1) if m else base
    w = words(base)
    if w in ROOMS:
        room = w + suffix
        if typ == "door":
            return room, f"{room} door", False
        return room, (f"{room} (whole room)" if area else room), False
    if w in ITEM_ROOM:
        return ITEM_ROOM[w] + suffix, w + suffix, w in ("door", "chair", "table", "cabinet")
    return "", w + suffix, True


def read_named(path) -> pd.DataFrame:
    """date, time, location name, value (no header; comma, semicolon or tab)."""
    import csv
    with open(path, errors="replace") as fh:
        sample = fh.read(20000)
    sep = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    d = pd.read_csv(path, sep=sep, header=None, dtype=str, keep_default_na=False, usecols=[0, 1, 2, 3],
                    names=["date", "time", "name", "value"], on_bad_lines="skip")
    if not re.match(r"\d{4}-\d{2}-\d{2}", d["date"].iat[0]):
        d = d.iloc[1:]   # header row
    d["ts"] = pd.to_datetime(d["date"].str.strip() + " " + d["time"].str.strip(), format="ISO8601", errors="coerce")
    return d.dropna(subset=["ts"])[["ts", "name", "value"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True)
    ap.add_argument("--raw", required=True, help="original file with sensor IDs (e.g. new_labeled_data/aruba.txt)")
    ap.add_argument("--named", required=True, help="2025 file with location names (e.g. data/aruba.csv)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw = casas.read_raw(a.raw, ParseReport())[["ts", "sensor", "value"]]
    named = read_named(a.named)
    for d in (raw, named):
        d["v"] = d["value"].map(casas.normalise_value).fillna(d["value"])
    m = raw.merge(named[["ts", "v", "name"]], on=["ts", "v"], how="inner")
    m = m[~m.duplicated(["ts", "v", "sensor"], keep=False)]   # a timestamp shared by two events is ambiguous
    counts = m.groupby(["sensor", "name"]).size().rename("n").reset_index()
    tot = counts.groupby("sensor")["n"].transform("sum")
    best = counts.loc[counts.groupby("sensor")["n"].idxmax()].assign(agreement=lambda d: d["n"] / tot[d.index])
    rows = []
    for s in sorted(raw["sensor"].unique()):
        b = best[best["sensor"] == s]
        typ = sensor_type(s)
        if b.empty:
            rows.append((s, typ, "", "", "", 0.0, 0, "" if typ in casas.DROP_TYPES else "yes (no match)"))
            continue
        name, agr, n = b["name"].iat[0], float(b["agreement"].iat[0]), int(b["n"].iat[0])
        room, item, rev = propose(name, typ)
        rev = rev or agr < 0.95
        rows.append((s, typ, room, item, name, round(agr, 4), n, "yes" if rev else ""))
    t = pd.DataFrame(rows, columns=["sensor", "type", "room", "item", "casas_name", "agreement",
                                    "n_matched", "needs_review"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / f"{a.home}_sensors_DRAFT.csv", index=False)
    print(f"matched {len(m):,} of {len(raw):,} original events "
          f"({100 * len(m) / max(len(raw), 1):.1f}%); one name per sensor below\n")
    print(t.to_string(index=False))
    print(f"\n-> {out / f'{a.home}_sensors_DRAFT.csv'}  ({(t['needs_review'] != '').sum()} rows to review)")


if __name__ == "__main__":
    main()

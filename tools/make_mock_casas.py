#!/usr/bin/env python
"""Write a small fake CASAS file (Aruba format, Aruba activity names) and a filled sensor table, to
test the whole pipeline without the real data. Includes the dirt real files have: temperature lines,
a missing microsecond field, repeated states, an 'ON0' typo, and one unclosed activity.

    python tools/make_mock_casas.py --out /tmp/mock   ->  /tmp/mock/data, /tmp/mock/aruba_sensors.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOMS = {"M001": ("bedroom", "bed"), "M002": ("bedroom", "wardrobe"), "M003": ("bathroom", "toilet"),
         "M004": ("kitchen", "stove"), "M005": ("kitchen", "sink"), "M006": ("living room", "couch"),
         "M007": ("dining room", "dining table"), "M008": ("office", "desk"), "M009": ("hall", "hallway"),
         "D001": ("hall", "front door"), "T001": ("kitchen", "thermostat")}
PLAN = [  # (activity, start hour, duration minutes, sensors)
    ("Sleeping", 0.0, 420, ["M001"]), ("Bed_to_Toilet", 3.0, 6, ["M003", "M001"]),
    ("Meal_Preparation", 7.5, 25, ["M004", "M005"]), ("Eating", 8.0, 20, ["M007"]),
    ("Work", 9.0, 120, ["M008"]), ("Leave_Home", 12.0, 2, ["M009", "D001"]),
    ("Enter_Home", 14.0, 2, ["D001", "M009"]), ("Relax", 15.0, 150, ["M006"]),
    ("Meal_Preparation", 18.5, 35, ["M004", "M005"]), ("Eating", 19.2, 25, ["M007"]),
    ("Wash_Dishes", 19.7, 10, ["M005"]), ("Relax", 20.0, 100, ["M006"]), ("Sleeping", 22.5, 60, ["M001"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []
    day0 = pd.Timestamp("2010-11-04")
    for d in range(a.days):
        for act, h, dur, sens in PLAN:
            t = day0 + pd.Timedelta(days=d, hours=h + rng.normal(0, 0.15))
            tend = t + pd.Timedelta(minutes=dur * rng.uniform(0.8, 1.2))
            first = True
            while t < tend:
                s = sens[rng.integers(len(sens))]
                on = "OPEN" if s.startswith("D") else "ON"
                off = "CLOSE" if s.startswith("D") else "OFF"
                mark = f" {act} begin" if first else ""
                lines.append((t, f"{s} {on}{mark}"))
                t2 = t + pd.Timedelta(seconds=float(rng.uniform(2, 40)))
                lines.append((t2, f"{s} {off}"))
                t = t2 + pd.Timedelta(seconds=float(rng.exponential(60 if act == "Sleeping" else 15)))
                first = False
            if not (d == 5 and act == "Relax"):          # one unclosed activity
                lines.append((tend, f"{sens[0]} OFF {act} end"))
        for hh in range(0, 24, 2):
            lines.append((day0 + pd.Timedelta(days=d, hours=hh), "T001 21.5"))
    lines.sort(key=lambda x: x[0])
    with open(out / "data", "w") as fh:
        for i, (t, rest) in enumerate(lines):
            ts = t.strftime("%Y-%m-%d %H:%M:%S") if i % 997 == 0 else t.strftime("%Y-%m-%d %H:%M:%S.%f")
            if i % 1499 == 0 and rest.endswith(" ON"):
                rest = rest + "0"                          # 'ON0' typo
            fh.write(f"{ts} {rest}\n")
            if i % 1201 == 0 and rest.endswith("OFF"):
                fh.write(f"{ts} {rest}\n")                 # repeated state
    pd.DataFrame([(s, "temperature" if s[0] == "T" else ("door" if s[0] == "D" else "motion"), r, it)
                  for s, (r, it) in ROOMS.items()], columns=["sensor", "type", "room", "item"]
                 ).to_csv(out / "aruba_sensors.csv", index=False)
    print(f"{len(lines):,} lines -> {out / 'data'}")


if __name__ == "__main__":
    main()

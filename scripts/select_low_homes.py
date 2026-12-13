#!/usr/bin/env python
"""Pick the Phase 1 low-exposure homes by the rule in docs/phase1_plan.md and record the choice.

    python scripts/select_low_homes.py --dir "$LOW_DIR" [--cohort cohort.csv] --out splits/phase1_low_homes.json

Finds every raw CASAS file under --dir (first lines in `date time sensor value [label]` format), names its
home (an hhNNN / cshNNN token in the path, else the parent folder), reads its first and last dates, and
keeps the --k homes closest in time to 2009-2011 (Aruba and Milan's years): years of overlap first, then
distance in years, then home ID. Files whose sensors are not named by ID (M001, D002, ...), such as the
2025 re-release that renames sensors after rooms, are skipped. --cohort (any text or CSV file) limits the choice to the homes it names.
If the output file exists, it is printed and kept: the choice is made once.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import probes  # noqa: E402

TARGET = (2009, 2011)
ID_STYLE = re.compile(r"^[A-Za-z]{1,4}\d{2,}[A-Za-z]?$")    # M001, D002, LS013, T101 ... (not 'Kitchen')


def id_style_share(path, n=300):
    names = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for _, line in zip(range(5000), fh):
            d = probes.parse(line.rstrip("\r\n"))
            if d:
                names.append(d["sensor"])
            if len(names) >= n:
                break
    return sum(bool(ID_STYLE.match(x)) for x in names) / max(1, len(names))


def first_last(path, head=50):
    first = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for _, line in zip(range(head), fh):
            d = probes.parse(line.rstrip("\r\n"))
            if d:
                first = d
                break
    if not first:
        return None
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(max(0, size - 20000))
        tail = fh.read().decode("utf-8", "replace").splitlines()
    last = next((probes.parse(l) for l in reversed(tail) if probes.parse(l)), None)
    has_markers = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for _, line in zip(range(20000), fh):
            if re.search(r"\b(begin|end)\s*$", line, re.I):
                has_markers = True
                break
    return first, last, has_markers


def home_of(path: Path):
    m = re.findall(r"(?i)\b((?:hh|csh)\d+)", str(path))
    return m[-1].lower() if m else path.parent.name.lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cohort")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        print(f"{out} exists, choice kept:\n{out.read_text()}")
        return
    allowed = None
    if a.cohort:
        allowed = {x.lower() for x in re.findall(r"(?i)\b(?:hh|csh)\d+", Path(a.cohort).read_text())}
        print(f"cohort file names {len(allowed)} homes")
    cands, skipped = {}, []
    for p in sorted(Path(a.dir).rglob("*")):
        if not p.is_file() or p.stat().st_size < 50_000 or p.suffix.lower() in {".zip", ".gz", ".parquet", ".png", ".pdf", ".json"}:
            continue
        r = first_last(p)
        if not r:
            continue
        (f, l, mk), h = r, home_of(p)
        if allowed is not None and h not in allowed:
            continue
        share = id_style_share(p)
        if share < 0.9:   # the probes compare raw files: sensor names must be IDs as in Aruba and Milan
            skipped.append(f"{h}: {p} (only {share:.0%} of sensor names are IDs, e.g. renamed by room)")
            continue
        rec = {"home": h, "path": str(p), "first": f["date"], "last": l["date"] if l else f["date"],
               "has_markers": mk, "mb": round(p.stat().st_size / 1e6, 1)}
        old = cands.get(h)   # several files per home: prefer one with activity markers, then the largest
        if old is None or (mk, rec["mb"]) > (old["has_markers"], old["mb"]):
            cands[h] = rec
    if skipped:
        print(f"{len(skipped)} files skipped because their sensors are not named by ID:")
        for x in skipped[:10]:
            print("  ", x)
    if not cands:
        sys.exit(f"no raw CASAS file with ID-named sensors found under {a.dir}")
    for c in cands.values():
        y0, y1 = int(c["first"][:4]), int(c["last"][:4])
        c["years"] = [y0, y1]
        c["overlap_years"] = max(0, min(y1, TARGET[1]) - max(y0, TARGET[0]) + 1)
        c["distance_years"] = 0 if c["overlap_years"] else min(abs(y0 - TARGET[1]), abs(y1 - TARGET[0]))
    ranked = sorted(cands.values(), key=lambda c: (-c["overlap_years"], c["distance_years"],
                                                   int(re.sub(r"\D", "", c["home"]) or 0), c["home"]))
    print(f"{len(ranked)} homes found; ranked by closeness to {TARGET[0]}-{TARGET[1]}:")
    for c in ranked[:20]:
        print(f"  {c['home']:8s} {c['first']} -> {c['last']}  markers={c['has_markers']}  {c['mb']} MB  {c['path']}")
    pick = ranked[: a.k]
    rec = {"rule": f"{a.k} homes closest in time to {TARGET[0]}-{TARGET[1]}: overlap years desc, distance asc, home ID",
           "dir": a.dir, "cohort_file": a.cohort, "n_candidates": len(ranked), "homes": pick}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2))
    print(f"chosen: {', '.join(c['home'] for c in pick)} -> {out}")
    if not all(c["has_markers"] for c in pick):
        print("note: some chosen files have no begin/end markers; P2 and the activity list are skipped for them")


if __name__ == "__main__":
    main()

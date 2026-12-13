"""Phase 1 probes on mock data (no model, no GPU): items, prompts, scoring, resume, P4 chunks and the report."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sh(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_scoring_units():
    from recall_study import probes
    it = {"id": "p1_5", "home": "aruba", "context": ["x"], "truth": "2010-11-04 00:03:50.209589 M003 ON",
          "truth_sensor": "M003", "truth_value": "ON", "truth_time": "00:03:50", "truth_frac": ".209589",
          "novel_sensor": True, "base_markov_sensor": "M002", "base_adjacent_sensor": "M003",
          "base_time": "00:03:49", "base_copy_frac": ".1"}
    s = probes.score(it, "```\n2010-11-04 00:03:50.209589 M003 ON\n```")
    assert s["line_exact"] and s["frac_exact"] and s["novel_sensor_exact"] and s["b_novel_adjacent"]
    s = probes.score(it, "Sure! The next line is 2010-11-04\t00:03:51.1 M004 ON")
    assert not s["frac_exact"] and not s["sensor_exact"]
    assert probes.score(it, "2010-11-04 00:03:50.2095890 M003 ON")["frac_exact"]       # same value
    t5 = dict(it, truth="2010-11-04 00:03:50.65404 M003 ON", truth_frac=".65404")
    s5 = probes.score(t5, "2010-11-04 00:03:50.654040 M003 ON")
    assert s5["frac_exact"] and s5["line_exact"]
    assert probes.markov_next(["M1", "M2", "M1", "M3", "M1", "M2", "M1"]) == "M2"
    assert probes.adjacent_id("M009") == "M010"
    p3 = {"id": "p3_1_guided", "home": "milan", "framing": "guided", "prefix": "2009-10-16\t00:01:04",
          "truth": "2009-10-16\t00:01:04.000059\tM017\tON", "truth_rest": ".000059\tM017\tON",
          "truth_sensor": "M017", "truth_value": "ON", "truth_frac": ".000059"}
    s = probes.score(p3, "2009-10-16 00:01:04.000059 M017 ON")
    assert s["rest_exact"] and s["any_hit"] and s["similarity"] == 1.0


def test_digit_redraw_and_stats(tmp_path):
    from recall_study import mink, probes
    sh("tools/make_mock_casas.py", "--out", tmp_path, "--days", 5)
    df = probes.read_raw(tmp_path / "data")
    ch = mink.chunks(df, "aruba", n=10, lines=20)
    assert len(ch) == 10
    c = ch[0]
    for v in ("real", "redrawn"):          # spans cover exactly the fractional digits
        for b, e in c[f"spans_{v}"]:
            assert c[f"text_{v}"][b:e].isdigit() and c[f"text_{v}"][b - 1] == "."
    assert c["text_real"] != c["text_redrawn"]
    for b, e in c["spans_donor"]:                       # donor digits are fractions that occur in the file
        assert "." + c["text_donor"][b:e] in set(df["frac"])
    assert len(c["text_donor"]) == len(c["text_real"])
    assert len(c["text_real"]) == len(c["text_redrawn"])
    toks = [(i, i + 1) for i in range(len(c["text_real"]))]          # one token per character
    lp = np.where([any(b <= i < e for b, e in c["spans_real"]) for i in range(len(toks))], -1.0, -3.0)
    st = mink.stats(lp, toks, c["text_real"], c["spans_real"])
    assert st["digit_mean_lp"] == -1.0 and st["nondigit_mean_lp"] == -3.0 and st["mink"] == -3.0


def test_probes_end_to_end(tmp_path):
    mock, out = tmp_path / "mock", tmp_path / "out"
    sh("tools/make_mock_casas.py", "--out", mock, "--days", 8)
    for home, exp in (("aruba", "high"), ("hh901", "low")):
        args = ["scripts/run_probes.py", "--home", home, "--raw", mock / "data", "--exposure", exp,
                "--outputs", out, "--backend", "mock", "--model", "mock", "--n", 40,
                "--sensors", mock / "aruba_sensors.csv"]
        sh(*args)
        assert " 0 to run" in sh(*args)                     # resume: nothing left
        # fake P4 scores so the report path is exercised
        d = out / home / "phase1" / "p4v2__gemma-3-mock-it"
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"home": home, "exposure": exp}))
        rng = np.random.default_rng(1)
        (d / "scores.jsonl").write_text("".join(json.dumps(
            {"id": f"p4_{i}", "mink_real": float(rng.normal()), "digit_mean_lp_real": float(rng.normal()),
             "digit_mean_lp_redrawn": float(rng.normal()), "digit_mean_lp_donor": float(rng.normal())}) + "\n"
            for i in range(30)))
    # a changed item set in the same folder must be refused, not mixed
    r = subprocess.run([sys.executable, "scripts/run_probes.py", "--home", "aruba", "--raw", str(mock / "data"),
                        "--exposure", "high", "--outputs", str(out), "--backend", "mock", "--model", "mock",
                        "--n", "41", "--probes", "p1"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "differ" in (r.stderr + r.stdout)
    rep = sh("scripts/evaluate_phase1.py", "--outputs", out)
    assert "P1 row completion" in rep and "P3 guided vs general" in rep and "Primary tests" in rep
    assert "P1 novel sensor" in rep and "P5 sensor table" in rep and "v2 (donor" in rep
    assert "fraction: chance" in rep
    import pandas as pd
    items = pd.read_csv(out / "phase1_items.csv")
    assert set(items["probe"]) >= {"p1", "p2", "p3", "p5table", "p5acts"}
    p1 = items[items["probe"] == "p1"]
    assert p1["parsed"].all()                     # the mock echoes a context line, which always parses

"""End-to-end test on mock data with the mock backend (no model, no network): build, baselines, both
LLM pipelines with resume, evaluation. Run: pytest -q"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sh(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_end_to_end(tmp_path):
    mock, out, spl = tmp_path / "mock", tmp_path / "out", tmp_path / "splits"
    sh("tools/make_mock_casas.py", "--out", mock, "--days", 30)
    sh("scripts/build_casas.py", "--home", "aruba", "--raw", mock / "data", "--out", out / "aruba", "--splits-dir", spl)
    meta = json.loads((out / "aruba" / "aruba.meta.json").read_text())
    assert meta["parse_report"]["value_fixed"].get("ON0", 0) > 0          # typo normalised and counted
    assert meta["parse_report"]["non_binary_dropped"]["temperature"] > 0  # temperature dropped
    common = ["--home", "aruba", "--data", out / "aruba", "--split", spl / "aruba.json"]
    sh("scripts/run_baselines.py", *common, "--seeds", 0)
    llm = [*common, "--sensors", mock / "aruba_sensors.csv", "--backend", "mock", "--model", "mock", "--limit-days", 2]
    sh("scripts/run_llm.py", *llm, "--pipeline", "eadllm")
    log = sh("scripts/run_llm.py", *llm, "--pipeline", "eadllm")           # resume: nothing left to do
    assert " 0 to run" in log
    sh("scripts/run_llm.py", *llm, "--pipeline", "adlllm")
    rep = sh("scripts/evaluate_phase0.py", "--outputs", out, "--splits-dir", spl)
    assert "Phase 0" in rep
    res = __import__("pandas").read_csv(out / "phase0_results.csv")
    assert set(res["pipeline"]) >= {"eadllm", "adlllm", "al", "clock"}
    assert res["weighted_f1"].between(0, 1).all()


def test_parsers():
    from recall_study.llm import match_label, parse_adlllm, parse_eadllm
    cls = ["sleeping", "relaxing", "other"]
    assert parse_eadllm('blah {"reasoning": "x", "activity": "Sleeping"}', cls) == ("sleeping", "exact")
    assert parse_eadllm("{'reasoning': 'x', 'activity': 'Other'}", cls) == ("other", "exact")
    assert parse_adlllm("so the answer is {'relaxing'}", cls) == ("relaxing", "exact")
    assert match_label("reasoning", cls)[0] is None                       # no loose fuzzy match


def test_metric_persistence():
    import pandas as pd
    from recall_study.evaluate import score
    seg = pd.DataFrame({"start": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10"]),
                        "label": ["sleeping", "other"]})
    preds = pd.DataFrame({"t_pred": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:05"]),
                          "label": ["sleeping", "other"]})
    s = score(seg, preds, "2020-01-01 00:00:00", "2020-01-01 00:00:20", ["sleeping", "other"])
    assert abs(s["accuracy"] - 15 / 20) < 1e-9                             # 5 s of sleeping mislabelled


def test_csv_layouts(tmp_path):
    """CSV exports (no header + markers, header + inline 'X begin', per-row labels with ';') give the
    same events and ground truth as the raw file."""
    import pandas as pd
    from recall_study import casas
    sh("tools/make_mock_casas.py", "--out", tmp_path, "--days", 10)
    ev0, seg0, _ = casas.build(tmp_path / "data", "aruba")
    rows = [(p + ["", ""])[:6] for p in (ln.split() for ln in (tmp_path / "data").read_text().splitlines())]
    df = pd.DataFrame(rows, columns=["date", "time", "sensor", "value", "activity", "marker"])
    df.to_csv(tmp_path / "a.csv", index=False, header=False)
    pd.DataFrame({"Timestamp": df.date + " " + df.time, "Sensor": df.sensor, "Value": df.value,
                  "Activity": (df.activity + " " + df.marker).str.strip()}).to_csv(tmp_path / "b.csv", index=False)
    inv = {v: k for k, v in casas.LABEL_MAPS["aruba"].items()}
    lab = pd.Series(casas.label_at(pd.to_datetime(df.date + " " + df.time, format="ISO8601"), seg0)).map(
        lambda x: inv.get(x, "Other"))
    pd.DataFrame({"date": df.date, "time": df.time, "sensor": df.sensor, "location": "Kitchen",
                  "message": df.value, "activity": lab.values}).to_csv(tmp_path / "c.csv", index=False, sep=";")
    grid = pd.date_range(ev0.ts.min().ceil("min"), ev0.ts.max().floor("min"), freq="min")
    for f in "abc":
        ev, seg, rep = casas.build(tmp_path / f"{f}.csv", "aruba")
        assert len(ev) == len(ev0), f
        assert (casas.label_at(grid, seg) == casas.label_at(grid, seg0)).mean() == 1.0, f


def test_tab_separated_raw(tmp_path):
    """Milan's raw file is tab-separated and only annotated lines have a 4th field: none may be lost."""
    from recall_study import casas
    sh("tools/make_mock_casas.py", "--out", tmp_path, "--days", 10)
    ev0, seg0, _ = casas.build(tmp_path / "data", "aruba")
    lines = (tmp_path / "data").read_text().splitlines()
    tab = []
    for ln in lines:
        p = ln.split()
        tab.append(f"{p[0]} {p[1]}\t" + "\t".join(p[2:4]) + ("\t" + " ".join(p[4:]) if len(p) > 4 else ""))
    (tmp_path / "tab.txt").write_text("\n".join(tab) + "\n")
    ev, seg, rep = casas.build(tmp_path / "tab.txt", "aruba")
    assert "tab-separated" in rep.layout["format"]
    assert len(ev) == len(ev0) and seg.equals(seg0)

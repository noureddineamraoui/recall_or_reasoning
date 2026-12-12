"""Run one pipeline (eadllm | adlllm) with one model on one home's test block.

Every reply is appended to <run>/preds.jsonl as soon as it arrives (one JSON line per window and
repetition), so a Colab disconnect loses at most the calls in flight; re-running the same command
skips what is done. At temperature 0 identical prompts are answered once and reused (`cached`: true).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from . import prompts
from .llm import Client, parse_adlllm, parse_eadllm
from .windows import event_windows, sensor_states, time_windows


@dataclass
class RunConfig:
    home: str
    pipeline: str            # eadllm | adlllm
    backend: str             # ollama | vllm | openai | openrouter | mock
    model: str
    out_dir: str
    temperature: float = 0.0
    reps: int = 1
    k: int = 30
    step: int = 10
    tau_s: int = 360
    stride_s: int = 360
    workers: int = 4
    max_tokens: int = 1024
    limit_days: float | None = None   # pilot: only the first N days of the test block
    base_url: str | None = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_requests(cfg: RunConfig, ev: pd.DataFrame, meta: pd.DataFrame, classes: list[str], start, end):
    if cfg.limit_days:
        end = min(pd.Timestamp(end), pd.Timestamp(start) + pd.Timedelta(days=cfg.limit_days))
    if cfg.pipeline == "eadllm":
        system = prompts.eadllm_system(meta, classes, cfg.k)
        reqs = [(w.wid, w.t_pred, prompts.eadllm_user(prompts.eadllm_rows(w.rows, meta)))
                for w in event_windows(ev, start, end, cfg.k, cfg.step)]
    elif cfg.pipeline == "adlllm":
        system = prompts.adlllm_system(meta, classes)
        st = sensor_states(ev)
        reqs = [(w.wid, w.t_pred, prompts.adlllm_user(prompts.window2text(w.rows, meta, w.t0, w.t1),
                                                     w.t0, cfg.tau_s, classes))
                for w in time_windows(st, start, end, cfg.tau_s, cfg.stride_s)]
    else:
        raise ValueError(cfg.pipeline)
    return system, reqs, end


def run(cfg: RunConfig, ev: pd.DataFrame, meta: pd.DataFrame, classes: list[str], start, end) -> Path:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    system, reqs, end = build_requests(cfg, ev, meta, classes, start, end)
    if not reqs:
        raise RuntimeError(f"no windows between {start} and {end}: the test block has no events there "
                           f"(a gap in the recording?). Rebuild the home's test block (build_casas.py --force-split).")
    (out / "system_prompt.txt").write_text(system)
    if reqs:
        busy = max(reqs[: min(len(reqs), 2000)], key=lambda r: len(r[2]))   # a busy window, not an empty one
        (out / "example_user_prompt.txt").write_text(reqs[len(reqs) // 2][2] + "\n\n--- busiest early window ---\n" + busy[2])
    parse = parse_eadllm if cfg.pipeline == "eadllm" else parse_adlllm
    path = out / "preds.jsonl"
    done, cache = set(), {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue   # a line cut by a disconnect is redone
            if r.get("error"):
                continue   # failed calls are retried
            done.add((r["wid"], r["rep"]))
            if cfg.temperature == 0:
                cache[r["prompt_hash"]] = r
    todo = [(wid, t, u, rep) for wid, t, u in reqs for rep in range(cfg.reps) if (wid, rep) not in done]
    log(f"{cfg.home}/{cfg.pipeline}/{cfg.model}: {len(reqs)} windows x {cfg.reps} reps, "
        f"{len(done)} done, {len(todo)} to run (test block {start} -> {end})")
    client = Client(cfg.backend, cfg.model, cfg.temperature, cfg.max_tokens, cfg.base_url)
    lock = threading.Lock()
    fh = open(path, "a")
    t0, n = time.time(), 0

    def one(wid, t, user, rep):
        h = hashlib.sha1((system + "\n" + user).encode()).hexdigest()[:16]
        if cfg.temperature == 0 and h in cache:
            c = cache[h]
            return {**c, "wid": wid, "rep": rep, "t_pred": str(t), "cached": True}
        r = client.chat(system, user)
        lab, how = parse(r.text, classes) if not r.error else (None, "error")
        rec = {"wid": wid, "rep": rep, "t_pred": str(t), "label": lab, "parse": how, "reply": r.text,
               "seconds": round(r.seconds, 3), "prompt_tokens": r.prompt_tokens,
               "completion_tokens": r.completion_tokens, "prompt_hash": h, "error": r.error, "cached": False}
        if cfg.temperature == 0 and not r.error:
            cache[h] = rec
        return rec

    try:
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            futs = [pool.submit(one, *x) for x in todo]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    fh.write(json.dumps(rec) + "\n")
                    n += 1
                    if n % 25 == 0:
                        fh.flush()
                        el = time.time() - t0
                        log(f"  {n}/{len(todo)} done, {el / n:.2f} s per call, "
                            f"~{(len(todo) - n) * el / n / 3600:.1f} h left")
    finally:
        fh.close()
    log(f"finished {n} calls in {time.time() - t0:.0f} s -> {path}")
    return path


def load_preds(run_dir: str | Path) -> pd.DataFrame:
    rows = []
    for line in Path(run_dir, "preds.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    p = pd.DataFrame(rows)
    if p.empty:
        return p
    p = p[p["error"].isna()].drop_duplicates(["wid", "rep"], keep="last")
    p["t_pred"] = pd.to_datetime(p["t_pred"], format="ISO8601")
    return p

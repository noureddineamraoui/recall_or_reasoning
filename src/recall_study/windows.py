"""Windows over the clean event stream.

Event windows (E-ADLLM): the window ending at event i holds events i-k+1..i; a prediction is made at
every `step`-th event of the test block and persists until the next prediction (E-ADLLM, Sec. III-A).
Context may reach back before the test block start: it is unlabelled input, as in a live stream.

Time windows (ADL-LLM): [t, t + tau) every `stride` seconds over the test block, holding the sensor
STATES (ON->OFF intervals of one sensor) that overlap it. The prediction is placed at t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Window:
    wid: str              # stable id, used to resume
    t_pred: pd.Timestamp  # time the prediction starts to hold
    rows: pd.DataFrame    # events (event windows) or states (time windows)
    t0: pd.Timestamp | None = None   # time windows only
    t1: pd.Timestamp | None = None


def event_windows(ev: pd.DataFrame, start, end, k: int, step: int) -> list[Window]:
    ts = ev["ts"].to_numpy(dtype="datetime64[ns]")
    lo = int(np.searchsorted(ts, np.datetime64(start), side="left"))
    hi = int(np.searchsorted(ts, np.datetime64(end), side="left"))
    first = max(lo, k - 1)
    out = []
    for i in range(first, hi, step):
        out.append(Window(wid=f"e{i}", t_pred=ev["ts"].iat[i], rows=ev.iloc[i - k + 1:i + 1]))
    return out


def sensor_states(ev: pd.DataFrame) -> pd.DataFrame:
    """ON->OFF intervals per sensor (an ON without a later OFF closes at the next ON or at the end)."""
    out = []
    for s, g in ev.groupby("sensor", sort=False):
        on = None
        for t, st in zip(g["ts"], g["state"]):
            if st == "ON":
                if on is not None:
                    out.append((s, on, t))
                on = t
            elif on is not None:
                out.append((s, on, t))
                on = None
        if on is not None:
            out.append((s, on, ev["ts"].iat[-1]))
    st = pd.DataFrame(out, columns=["sensor", "s", "e"])
    st = st.merge(ev.drop_duplicates("sensor")[["sensor", "type"]], on="sensor", how="left")
    return st.sort_values("s", kind="stable").reset_index(drop=True)


def time_windows(states: pd.DataFrame, start, end, tau_s: int, stride_s: int) -> list[Window]:
    s = states["s"].to_numpy(dtype="datetime64[ns]")
    e = states["e"].to_numpy(dtype="datetime64[ns]")
    out = []
    t = pd.Timestamp(start)
    tau = pd.Timedelta(seconds=tau_s)
    while t < pd.Timestamp(end):
        t1 = t + tau
        # states with s < t1 and e > t
        cand = np.nonzero(s < np.datetime64(t1))[0]
        cand = cand[e[cand] > np.datetime64(t)]
        out.append(Window(wid=f"t{int(t.timestamp())}", t_pred=t, rows=states.iloc[cand], t0=t, t1=t1))
        t += pd.Timedelta(seconds=stride_s)
    return out

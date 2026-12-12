"""Prompts of the two pipelines under test.

E-ADLLM: system prompt copied from Fig. 2 of Fiori et al. (2026); the user prompt is the window as CSV
(columns: sensor type, room, item, event, timestamp), Fig. 3.
ADL-LLM: system and user prompts copied from Appendix B.1 of Civitarese et al. (2025); the window text
follows their Window2Text rules (Sec. 3.3.3), written here for motion and door sensors.
"""
from __future__ import annotations

import pandas as pd


def _quote_list(xs) -> str:
    xs = [f"'{x}'" for x in xs]
    if len(xs) <= 2:
        return " and ".join(xs)
    return ", ".join(xs[:-1]) + ", and " + xs[-1]


# ---------------------------------------------------------------- E-ADLLM
EADLLM_SYSTEM = (
    "Act as a human activity recognition system that infers the activities performed by a subject in their home.\n"
    "You will receive a window consisting of the last {n} events in a standard CSV format ordered from the oldest "
    "to the newest.\n"
    "The first column of the CSV represents the type of sensors, it can be {types}.\n"
    "The second column of the CSV represents the room where that sensor is located, it can be {rooms}\n"
    "The third column of the CSV represents the house appliance that the sensor monitors, it can be {items}.\n"
    "The fourth column of the CSV represents the detected sensor event, which can be 'ON' or 'OFF'.\n"
    "The last column of the CSV represents the timestamp of the events expressed as year, month, day, hour, "
    "minutes, and seconds.\n"
    "Your task is to infer the activity performed by the subject at the end of this window, hence, at the time of "
    "the last event.\n"
    "In your reasoning, however, you should consider the previous events in the window and the temporal aspects "
    "like the sequence of events and their timestamps. Some events might not be relevant if they occurred too far "
    "back in time.\n"
    "Your answer should be one and only one from the following activities: {acts}.\n"
    "We use 'Other' to indicate activities that are not present in the provided set or transitions between "
    "activities.\n"
    "Reason step by step and provide your answer in the following json format:\n"
    "{{'reasoning': 'your reasoning here', 'activity': 'predicted activity'}}"
)


def _display(c: str) -> str:
    return "Other" if c == "other" else c


def eadllm_system(meta: pd.DataFrame, classes: list[str], k: int) -> str:
    return EADLLM_SYSTEM.format(n=k, types=_quote_list(sorted(meta["type"].unique())),
                                rooms=_quote_list(sorted(meta["room"].unique())),
                                items=_quote_list(sorted(meta["item"].unique())),
                                acts=_quote_list([_display(c) for c in classes]))


def eadllm_rows(win_rows: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """The window as the table the LLM sees (perturbations in later phases act on this table)."""
    m = meta.reindex(win_rows["sensor"])
    return pd.DataFrame({"sensor_type": m["type"].to_numpy(), "room": m["room"].to_numpy(),
                         "appliance": m["item"].to_numpy(), "event": win_rows["state"].to_numpy(),
                         "timestamp": win_rows["ts"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()})


def eadllm_user(table: pd.DataFrame) -> str:
    return table.to_csv(index=False).strip()


# ---------------------------------------------------------------- ADL-LLM
ADLLLM_SYSTEM = (
    "Act as a human activity recognition system that infers the activities performed by a subject in their home. "
    "The home has the following locations: {rooms}. The system captures the subject's interactions with {items}. "
    "I will provide you with a description of what happened during a specific time window, and your goal is to "
    "provide the most likely activity. The possible activities are: {acts}. Your answer should be only one of "
    "these activities using the following format: {{'activity name'}}."
)
ADLLLM_USER = (
    "During a {tau}-second time window (around {clock}), the system observed the following. {text} "
    "What is the most likely activity performed by the subject? Your answer must be one and only one activity "
    "from the following activities: {acts}. Reason step by step."
)


def adlllm_system(meta: pd.DataFrame, classes: list[str]) -> str:
    return ADLLLM_SYSTEM.format(rooms=_quote_list(sorted(meta["room"].unique())),
                                items=_quote_list(sorted(meta["item"].unique())),
                                acts=_quote_list([_display(c) for c in classes]))


def _secs(td) -> int:
    return max(1, int(round(pd.Timedelta(td).total_seconds())))


def _phrase(kind: str, typ: str, item: str, dur=None) -> str:
    near = typ.startswith("motion")
    if kind == "inner":
        return (f"they are near the {item} for {dur} seconds" if near
                else f"they open the {item} and close it after {dur} seconds")
    if kind == "persistent":
        return f"they are near the {item}" if near else f"they open the {item}"
    if kind == "ends":
        return f"they leave the {item}" if near else f"they close the {item}"
    raise ValueError(kind)


def window2text(states: pd.DataFrame, meta: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> str:
    if states.empty:
        return "No interaction was detected."
    m = meta.reindex(states["sensor"])
    st = states.assign(room=m["room"].to_numpy(), item=m["item"].to_numpy(), typ=m["type"].to_numpy())
    already = st[st["s"] < t0]
    parts = []
    first_room = st.sort_values("s").iloc[0]["room"]
    parts.append(f"The subject is in the {first_room}.")
    if len(already):
        bits = []
        for _, r in already.iterrows():
            bits.append(f"the subject is already near the {r['item']}" if r["typ"].startswith("motion")
                        else f"the {r['item']} is already open")
        parts.append("Here, " + ", and ".join(bits) + ".")
    # actions in time order: starts of inner / persistent states, and ends of already-active states
    acts = []
    for _, r in st.iterrows():
        if r["s"] >= t0:
            kind = "inner" if r["e"] <= t1 else "persistent"
            acts.append((r["s"], r["room"], _phrase(kind, r["typ"], r["item"], _secs(r["e"] - r["s"]))))
        elif r["e"] <= t1:
            acts.append((r["e"], r["room"], _phrase("ends", r["typ"], r["item"])))
    acts.sort(key=lambda x: x[0])
    room, last_t = first_room, t0
    for t, rm, ph in acts:
        gap = int((t - last_t).total_seconds())
        lead = f"After {gap} seconds, " if gap > 0 else "Then, "
        if rm != room:
            parts.append(f"{lead}they move to the {rm}. Here, {ph}.")
            room = rm
        else:
            parts.append(f"{lead}{ph}.")
        last_t = t
    return " ".join(parts)


def adlllm_user(text: str, t0: pd.Timestamp, tau_s: int, classes: list[str]) -> str:
    clock = t0.strftime("%I:%M %p").lstrip("0")
    return ADLLLM_USER.format(tau=tau_s, clock=clock, text=text,
                              acts=_quote_list([_display(c) for c in classes]))

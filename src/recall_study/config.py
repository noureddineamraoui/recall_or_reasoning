"""Constants for the Recall-or-Reasoning study: label maps, Phase 0 targets, defaults.

Everything that E-ADLLM (Fiori et al., 2026, arXiv:2601.08241) does not publish is fixed here and
recorded in each build's metadata, so that a reader can see which choices are ours.
"""
from __future__ import annotations

OTHER = "other"

# ---------------------------------------------------------------------------
# Raw CASAS activity names -> E-ADLLM class names.
# E-ADLLM lists 12 Aruba classes and 10 Milan classes but not the mapping from the raw names.
# Aruba: the raw names map one-to-one. Milan: the grouping follows TRACE (Shi et al., 2026, Table 7)
# where it agrees with E-ADLLM's class list; "Master_Bedroom_Activity" -> "dressing/undressing"
# and the medication / meditation activities -> "other" are OUR choices (E-ADLLM has no class for them).
# ---------------------------------------------------------------------------
LABEL_MAPS: dict[str, dict[str, str]] = {
    "aruba": {
        "Meal_Preparation": "preparing meal",
        "Relax": "relaxing",
        "Eating": "eating",
        "Work": "working",
        "Sleeping": "sleeping",
        "Wash_Dishes": "washing dishes",
        "Bed_to_Toilet": "bathroom activity",
        "Enter_Home": "entering home",
        "Leave_Home": "leaving home",
        "Housekeeping": "housekeeping",
        "Respirate": "meditating",
        "Resperate": "meditating",       # spelling used in some releases
    },
    "milan": {
        "Kitchen_Activity": "kitchen activity",
        "Dining_Rm_Activity": "eating",
        "Master_Bathroom": "bathroom activity",
        "Guest_Bathroom": "bathroom activity",
        "Bed_to_Toilet": "bathroom activity",
        "Read": "relaxing on armchair",
        "Watch_TV": "relaxing on armchair",
        "Sleep": "sleeping",
        "Master_Bedroom_Activity": "dressing/undressing",
        "Chores": "housekeeping",
        "Desk_Activity": "working",
        "Leave_Home": "leaving home",
        "Morning_Meds": OTHER,
        "Eve_Meds": OTHER,
        "Evening_Meds": OTHER,
        "Meditate": OTHER,
    },
}

# Candidate labels shown to the LLM (E-ADLLM, Section V-A), "other" included.
CLASSES: dict[str, list[str]] = {
    "aruba": ["sleeping", "bathroom activity", "preparing meal", "relaxing", "housekeeping", "eating",
              "washing dishes", "leaving home", "entering home", "working", "meditating", OTHER],
    "milan": ["kitchen activity", "eating", "bathroom activity", "relaxing on armchair", "sleeping",
              "dressing/undressing", "housekeeping", "working", "leaving home", OTHER],
}

# ---------------------------------------------------------------------------
# Phase 0 targets: weighted F1 (time-based, 1 s intervals) reported by E-ADLLM, Tables I-III, VI, VII.
# ---------------------------------------------------------------------------
PUBLISHED = {
    # (home, pipeline, model) -> weighted F1
    ("aruba", "eadllm", "gpt-4o-mini"): 0.78, ("milan", "eadllm", "gpt-4o-mini"): 0.51,
    ("aruba", "eadllm", "gemma3:4b"): 0.76, ("milan", "eadllm", "gemma3:4b"): 0.52,
    ("aruba", "eadllm", "gemma3:27b"): 0.80, ("milan", "eadllm", "gemma3:27b"): 0.56,
    # E-ADLLM does not say which model it used for its ADL-LLM baseline: the target holds for any model
    ("aruba", "adlllm", "*"): 0.50, ("milan", "adlllm", "*"): 0.40,
    ("aruba", "al", "rf"): 0.85, ("milan", "al", "rf"): 0.67,
}
# Per-class F1 of E-ADLLM (Tables VI and VII): model -> class -> F1 ('adlllm' = their ADL-LLM column,
# 'rf' = AL). Used for the per-class comparison and for the amended Aruba gate (GATE_AMENDED).
PUBLISHED_PER_CLASS = {
    "aruba": {
        "gemma3:4b": {"bathroom activity": .03, "eating": .08, "entering home": .00, "housekeeping": .00,
                      "leaving home": .52, OTHER: .07, "preparing meal": .47, "relaxing": .81,
                      "sleeping": .96, "washing dishes": .00, "working": .32},
        "gemma3:27b": {"bathroom activity": .04, "eating": .14, "entering home": .02, "housekeeping": .00,
                       "leaving home": .84, OTHER: .18, "preparing meal": .61, "relaxing": .84,
                       "sleeping": .98, "washing dishes": .00, "working": .47},
        "gpt-4o-mini": {"bathroom activity": .02, "eating": .06, "entering home": .01, "housekeeping": .02,
                        "leaving home": .66, OTHER: .18, "preparing meal": .48, "relaxing": .83,
                        "sleeping": .95, "washing dishes": .00, "working": .55},
        "adlllm": {"bathroom activity": .08, "eating": .05, "entering home": .00, "housekeeping": .00,
                   "leaving home": .24, OTHER: .03, "preparing meal": .51, "relaxing": .78,
                   "sleeping": .77, "washing dishes": .00, "working": .53},
        "rf": {"bathroom activity": .80, "eating": .55, "entering home": .82, "housekeeping": .00,
               "leaving home": .62, OTHER: .77, "preparing meal": .45, "relaxing": .92,
               "sleeping": .96, "washing dishes": .00, "working": .62},
    },
    "milan": {
        "gemma3:4b": {"bathroom activity": .45, "dressing/undressing": .01, "eating": .04, "housekeeping": .01,
                      "kitchen activity": .14, "leaving home": .52, OTHER: .11,
                      "relaxing on armchair": .64, "sleeping": .85, "working": .23},
        "gemma3:27b": {"bathroom activity": .44, "dressing/undressing": .05, "eating": .07, "housekeeping": .00,
                       "kitchen activity": .61, "leaving home": .59, OTHER: .15,
                       "relaxing on armchair": .68, "sleeping": .82, "working": .26},
        "gpt-4o-mini": {"bathroom activity": .48, "dressing/undressing": .04, "eating": .05, "housekeeping": .00,
                        "kitchen activity": .57, "leaving home": .55, OTHER: .02,
                        "relaxing on armchair": .69, "sleeping": .76, "working": .50},
        "adlllm": {"bathroom activity": .47, "dressing/undressing": .02, "eating": .05, "housekeeping": .02,
                   "kitchen activity": .57, "leaving home": .17, OTHER: .01,
                   "relaxing on armchair": .68, "sleeping": .62, "working": .55},
        "rf": {"bathroom activity": .51, "dressing/undressing": .13, "eating": .00, "housekeeping": .00,
               "kitchen activity": .63, "leaving home": .59, OTHER: .46,
               "relaxing on armchair": .65, "sleeping": .90, "working": .50},
    },
}
GATE_TOLERANCE = 0.05          # |our weighted F1 - published| allowed for the go decision
GATE_TOLERANCE_ADLLLM = 0.10   # looser: E-ADLLM does not say how it ran ADL-LLM on CASAS

# ---------------------------------------------------------------------------
# Gate amendment, declared 2026-12-13 after the first full Phase 0 run (docs/phase0_amendment.md).
# E-ADLLM's Aruba LLM rows (Table VII) cannot be reproduced by ANY test set: no mix of class shares makes
# their per-class F1 average to their reported weighted F1 for all rows at once, and the LLM rows need
# 'other' <= 23% of test time while the AL row and the whole recording have about 33-35%
# (scripts/audit_published.py). For the pairs below the gate target becomes the IMPLIED score:
# E-ADLLM's own per-class F1 weighted by the true class shares of OUR test block. The original target
# stays in the report, and its result is shown beside the amended one; nothing else changes.
# ---------------------------------------------------------------------------
GATE_AMENDED = {("aruba", "eadllm")}   # (home, pipeline); applies to every model with a per-class table

# ---------------------------------------------------------------------------
# Defaults (E-ADLLM Section V-E unless noted)
# ---------------------------------------------------------------------------
EVENT_WINDOW_K = 30       # events per window
EVENT_WINDOW_STEP = 10    # events between consecutive predictions
TEST_DAYS = 21            # contiguous test block
METRIC_DELTA_S = 1        # time-based metric resolution (seconds)
N_REPEATS_CONF = 5        # repetitions for the agreement-based confidence (temperature 1)

# ADL-LLM on CASAS: E-ADLLM does not report its window settings. OUR choice: 360 s windows without
# overlap (the 360 s window Fiori et al. 2025 used for Milan), so that each second has one prediction.
ADLLLM_WINDOW_S = 360
ADLLLM_STRIDE_S = 360

SENSOR_TYPES = {"M": "motion", "D": "door", "T": "temperature", "L": "light", "LS": "light sensor",
                "MA": "motion (area)", "I": "item", "AD": "analog", "P": "power", "E": "electricity"}
DROP_TYPES = {"temperature", "light sensor", "analog", "power", "electricity"}   # not ON/OFF events

"""Module 8 scenarios: three simulated Northwind Analytics datasets with known truth.

1. Encouragement design (instrumental variable). Marketing emails a randomly chosen half of
   trial leads a nudge to join a hands-on workshop. Attending raises trial conversion. Latent
   buyer intent drives both attendance and conversion, so attendees are not comparable with
   non-attendees. The nudge is the instrument.
2. Regression discontinuity. Leads whose score is at or above a threshold get SDR outreach.
   The outcome is opportunity creation. Reps can optionally nudge the scores of leads they
   like over the line (the `manipulation` knob), which breaks the design.
3. Front door. A webinar raises expansion only by getting accounts to activate a specific
   feature (scheduled publishing). A latent internal champion drives webinar attendance and
   expansion, so there is no backdoor set, but the mediator identifies the effect.

Everything here is simulated. `load(path, design=...)` reads your own extract instead and
returns truth=None.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]

# ----------------------------------------------------------------------------------------
# 1. Encouragement design
# ----------------------------------------------------------------------------------------
IV_SCHEMA = {
    "lead_id": "unique id",
    "segment": "SMB | Mid-Market | Enterprise",
    "nudged": "instrument: 1 if the lead was randomly sent the workshop email",
    "attended": "treatment: 1 if the lead attended the hands-on workshop",
    "converted": "outcome: 1 if the trial converted to a paid contract",
}
IV_DAG = [
    ("nudged", "attended"),
    ("attended", "converted"),
    ("buyer_intent", "attended"),
    ("buyer_intent", "converted"),
    ("segment", "attended"),
    ("segment", "converted"),
]
IV_LATENT = ["buyer_intent"]

# ----------------------------------------------------------------------------------------
# 2. Regression discontinuity
# ----------------------------------------------------------------------------------------
RD_CUTOFF = 60.0
RD_SCHEMA = {
    "lead_id": "unique id",
    "score": "running variable: lead score, 0 to 100 (float)",
    "outreach": "treatment: 1 if the lead got SDR outreach (score >= cutoff)",
    "opp_created": "outcome: 1 if an opportunity was created within 60 days",
    "employees_log": "pre-treatment covariate: log10 of company headcount (float)",
    "inbound": "pre-treatment covariate: 1 if the lead came in through an inbound form",
}
RD_DAG = [
    ("lead_quality", "score"),
    ("lead_quality", "opp_created"),
    ("lead_quality", "employees_log"),
    ("score", "outreach"),
    ("outreach", "opp_created"),
    ("rep_favourite", "opp_created"),
    ("rep_favourite", "inbound"),
]
RD_LATENT = ["lead_quality", "rep_favourite"]
# With manipulation switched on there is one more edge: rep_favourite -> score.
RD_DAG_MANIPULATED = RD_DAG + [("rep_favourite", "score")]

# ----------------------------------------------------------------------------------------
# 3. Front door
# ----------------------------------------------------------------------------------------
FD_SCHEMA = {
    "account_id": "unique id",
    "segment": "SMB | Mid-Market | Enterprise",
    "webinar": "treatment: 1 if someone from the account attended the webinar",
    "activated": "mediator: 1 if the account activated scheduled publishing afterwards",
    "expansion_arr": "outcome: expansion ARR over the next two quarters, $k (float)",
}
FD_DAG = [
    ("champion", "webinar"),
    ("champion", "expansion_arr"),
    ("webinar", "activated"),
    ("activated", "expansion_arr"),
]
FD_LATENT = ["champion"]

SCHEMAS = {"encouragement": IV_SCHEMA, "rd": RD_SCHEMA, "frontdoor": FD_SCHEMA}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_encouragement(n: int = 6000, seed: int = 8, strength: float = 1.0,
                           direct_nudge_effect: float = 0.0):
    """Randomised email nudge -> workshop attendance -> trial conversion.

    `strength` scales how much the nudge moves attendance. 1.0 gives roughly 36% compliers;
    0.1 gives about 3% and a weak instrument. The nudge never lowers attendance
    (monotonicity holds). With the default `direct_nudge_effect=0` it touches conversion
    only through attendance (exclusion holds). Set `direct_nudge_effect` to a probability
    (say 0.02) to let the email itself raise conversion, which breaks exclusion.

    Returns (observed DataFrame, truth dict). The effect of the workshop is largest for
    mid-intent leads, who are also the compliers, so the LATE is larger than the ATE.
    """
    rng = np.random.default_rng(seed)
    seg = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    seg_c = seg - 1.0
    intent = rng.normal(size=n)                    # latent buyer intent
    nudged = rng.binomial(1, 0.5, size=n)          # randomised instrument

    # Attendance: one latent index, shifted up by the nudge, so nobody is a defier.
    index = -2.0 + 1.3 * intent + 0.2 * seg_c + rng.logistic(size=n)
    d0 = (index > 0).astype(int)
    d1 = (index + 2.2 * strength > 0).astype(int)
    attended = np.where(nudged == 1, d1, d0)
    kind = np.where(d0 == 1, "always-taker", np.where(d1 == 1, "complier", "never-taker"))

    # Conversion. The workshop moves persuadable (mid-intent) leads the most. High-intent
    # leads convert anyway and low-intent leads are not ready to buy.
    lift = 0.02 + 0.30 * np.exp(-0.5 * ((intent - 0.7) / 0.6) ** 2)
    p0 = 0.05 + 0.50 * _sigmoid(1.6 * intent - 1.0 + 0.3 * seg_c)
    u_y = rng.uniform(size=n)
    p0 = p0 + direct_nudge_effect * nudged          # zero unless exclusion is broken
    y0 = (u_y < p0).astype(int)
    y1 = (u_y < p0 + lift).astype(int)
    converted = np.where(attended == 1, y1, y0)

    df = pd.DataFrame({
        "lead_id": [f"L{i:05d}" for i in range(n)],
        "segment": pd.Categorical(np.array(SEGMENTS)[seg], categories=SEGMENTS, ordered=True),
        "nudged": nudged, "attended": attended, "converted": converted,
    })
    latent = pd.DataFrame({"lead_id": df["lead_id"], "buyer_intent": intent, "type": kind,
                           "attended_0": d0, "attended_1": d1,
                           "converted_0": y0, "converted_1": y1})
    is_c = kind == "complier"
    effect = y1 - y0
    truth = {
        "latent": latent,
        "strength": strength, "direct_nudge_effect": direct_nudge_effect,
        "late": float(effect[is_c].mean()) if is_c.any() else float("nan"),
        "ate": float(effect.mean()),
        "att": float(effect[attended == 1].mean()),
        "effect_by_type": {k: float(effect[kind == k].mean()) for k in
                           ["never-taker", "complier", "always-taker"] if (kind == k).any()},
        "shares": {k: float((kind == k).mean()) for k in
                   ["never-taker", "complier", "always-taker"]},
        "first_stage": float((d1 - d0).mean()),
        "itt": float(((y1 - y0) * (d1 - d0)).mean()),
        "naive": float(converted[attended == 1].mean() - converted[attended == 0].mean()),
    }
    return df, truth


def simulate_rd(n: int = 20000, seed: int = 13, cutoff: float = RD_CUTOFF,
                manipulation: float = 0.0):
    """Lead score with a sharp cutoff: score >= cutoff gets SDR outreach.

    The chance of an opportunity rises smoothly and nonlinearly with the score. Outreach
    adds a jump at the cutoff (12 points at the cutoff itself, slightly less above it).

    `manipulation` is the share of rep-favourite leads scoring within 4 points below the
    cutoff whose score a rep bumps to just above it. Favourites create opportunities more
    often regardless of outreach, so any manipulation biases the discontinuity upward.
    """
    rng = np.random.default_rng(seed)
    quality = rng.normal(size=n)                           # latent
    favourite = rng.binomial(1, 0.3, size=n)               # latent: the rep likes this lead
    score_true = np.clip(50 + 13 * quality + rng.normal(0, 7, size=n), 0, 100)
    employees_log = 2.0 + 0.35 * quality + rng.normal(0, 0.5, size=n)
    inbound = rng.binomial(1, 0.25 + 0.35 * favourite)

    u = rng.uniform(size=n)          # outcome noise, drawn before the bump so it is shared

    score = score_true.copy()
    bumpable = (favourite == 1) & (score_true >= cutoff - 4) & (score_true < cutoff)
    bumped = bumpable & (rng.uniform(size=n) < manipulation)
    score[bumped] = cutoff + rng.uniform(0, 2, size=bumped.sum())
    outreach = (score >= cutoff).astype(int)

    def p_opp(t):
        base = 0.05 + 0.30 * _sigmoid((score_true - 55) / 9) + 0.22 * favourite
        tau = 0.12 - 0.002 * (score_true - cutoff)
        return base + tau * t

    y0, y1 = (u < p_opp(0)).astype(int), (u < p_opp(1)).astype(int)
    opp = np.where(outreach == 1, y1, y0)

    df = pd.DataFrame({
        "lead_id": [f"R{i:05d}" for i in range(n)],
        "score": score.round(2), "outreach": outreach, "opp_created": opp,
        "employees_log": employees_log.round(3), "inbound": inbound,
    })
    latent = pd.DataFrame({"lead_id": df["lead_id"], "lead_quality": quality,
                           "rep_favourite": favourite, "score_true": score_true,
                           "bumped": bumped.astype(int), "opp_0": y0, "opp_1": y1})
    truth = {
        "latent": latent, "cutoff": cutoff, "manipulation": manipulation,
        "effect_at_cutoff": 0.12,
        "ate_treated": float((y1 - y0)[outreach == 1].mean()),
        "naive": float(opp[outreach == 1].mean() - opp[outreach == 0].mean()),
        "n_bumped": int(bumped.sum()),
    }
    return df, truth


def simulate_frontdoor(n: int = 6000, seed: int = 8, direct_leak: float = 0.0,
                       champion_on_activation: float = 0.0):
    """Webinar -> feature activation -> expansion ARR, with a latent champion.

    With the default knobs the front-door assumptions hold exactly: the webinar affects
    expansion only through activation, and the champion does not affect activation except
    through the webinar. `direct_leak` adds a direct webinar -> expansion effect ($k).
    `champion_on_activation` lets the champion drive activation directly (logit scale).
    Either one breaks the front door.
    """
    rng = np.random.default_rng(seed)
    seg = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    champion = rng.normal(size=n)                                   # latent
    webinar = rng.binomial(1, _sigmoid(-0.4 + 1.3 * champion))
    u_m = rng.uniform(size=n)

    def activated_fn(w):
        return (u_m < _sigmoid(-1.1 + 1.6 * w + champion_on_activation * champion)).astype(int)

    noise = rng.normal(0, 6, size=n)

    def expansion_fn(w, m):
        return 8 + 12 * m + 7 * champion + direct_leak * w + noise

    m0, m1 = activated_fn(0), activated_fn(1)
    y0, y1 = expansion_fn(0, m0), expansion_fn(1, m1)
    activated = np.where(webinar == 1, m1, m0)
    expansion = np.where(webinar == 1, y1, y0)

    df = pd.DataFrame({
        "account_id": [f"F{i:05d}" for i in range(n)],
        "segment": pd.Categorical(np.array(SEGMENTS)[seg], categories=SEGMENTS, ordered=True),
        "webinar": webinar, "activated": activated, "expansion_arr": expansion.round(2),
    })
    latent = pd.DataFrame({"account_id": df["account_id"], "champion": champion,
                           "activated_0": m0, "activated_1": m1,
                           "expansion_0": y0, "expansion_1": y1})
    truth = {
        "latent": latent,
        "ate": float((y1 - y0).mean()),
        "effect_webinar_on_activation": float((m1 - m0).mean()),
        "effect_activation_on_expansion": 12.0,
        "naive": float(expansion[webinar == 1].mean() - expansion[webinar == 0].mean()),
        "direct_leak": direct_leak, "champion_on_activation": champion_on_activation,
    }
    return df, truth


_SIMULATORS = {"encouragement": simulate_encouragement, "rd": simulate_rd,
               "frontdoor": simulate_frontdoor}


def simulate(seed: int | None = None, design: str = "encouragement", **kw):
    """Dispatch to one of the three simulators. Returns (DataFrame, truth dict).

    `seed=None` uses each design's own default seed.
    """
    if design not in _SIMULATORS:
        raise ValueError(f"design must be one of {list(_SIMULATORS)}, got {design!r}.")
    if seed is not None:
        kw["seed"] = seed
    return _SIMULATORS[design](**kw)


def load(path: str | Path | None = None, design: str = "encouragement", **kw):
    """Return (data, truth). With no path: simulated data and its ground truth.

    With a path to a CSV or Parquet file shaped like SCHEMAS[design]: your own data and
    truth=None (there is no answer key for real data; the checkers say so).
    """
    if path is None:
        return simulate(design=design, **kw)
    schema = SCHEMAS[design]
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. Expected for design={design!r}: "
            f"{list(schema)}. Rename your columns to match."
        )
    if "segment" in schema:
        df["segment"] = pd.Categorical(df["segment"], categories=SEGMENTS, ordered=True)
    return df, None

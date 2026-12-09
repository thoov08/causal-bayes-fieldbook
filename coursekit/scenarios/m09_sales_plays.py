"""Module 9 scenario: which open opportunities should get the executive-sponsor play?

Northwind Analytics sells a data science publishing platform. Sales has a play called
*executive sponsor outreach*: a Northwind VP is assigned to the deal, calls the buyer's
economic sponsor and joins the next two meetings. It costs VP time and travel
(PLAY_COST dollars per use). Reps decide which deals get it.

Everything here is simulated. Each opportunity has a known win probability with and
without the play, so every CATE estimate in the module can be checked. The play helps
contested Mid-Market and Enterprise deals, does almost nothing for deals that are
already well engaged ("sure things"), and hurts small uncontested deals, where a VP
call adds a stakeholder and slows a simple purchase ("sleeping dogs").

To use your own extract, pass a path to `load` with the columns in OPP_SCHEMA.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
PLAY_COST = 2500.0  # dollars of VP time and travel per use of the play

OPP_SCHEMA = {
    "opp_id": "unique opportunity id",
    "rep_id": "sales rep who owns the opportunity (each rep works one segment)",
    "segment": "SMB | Mid-Market | Enterprise",
    "rep_tenure_years": "rep's tenure at the decision date, years (float)",
    "deal_size": "expected first-year contract value at qualification, dollars (float)",
    "competitor": "1 if a named competitor is in the deal",
    "engagement": "standardized buyer engagement BEFORE the play decision (float)",
    "play": "treatment: 1 if the executive-sponsor play was used",
    "won": "outcome: 1 if the opportunity closed won",
    "booked_acv": "outcome: booked first-year contract value, 0 if lost (float)",
}

# Edges of the data generating process. Latent nodes are in OPP_LATENT.
OPP_DAG = [
    ("segment", "deal_size"),
    ("segment", "competitor"),
    ("segment", "play"),
    ("segment", "won"),
    ("deal_size", "play"),
    ("deal_size", "won"),
    ("deal_size", "booked_acv"),
    ("competitor", "play"),
    ("competitor", "won"),
    ("engagement", "play"),
    ("engagement", "won"),
    ("rep_tenure_years", "play"),
    ("rep_tenure_years", "rep_skill"),
    ("rep_skill", "won"),
    ("buyer_urgency", "won"),
    ("play", "won"),
    ("won", "booked_acv"),
]
OPP_LATENT = ["rep_skill", "buyer_urgency"]
BACKDOOR_SET = ["segment", "deal_size", "competitor", "engagement", "rep_tenure_years"]

_REPS_PER_SEGMENT = (16, 14, 10)
_LOG_SIZE_MEAN = np.log(np.array([12_000.0, 45_000.0, 150_000.0]))
_LOG_SIZE_SD = 0.5


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _rep_table(rep_seed: int = 11) -> pd.DataFrame:
    """Reps are fixed across calls so the observational and randomised samples share them."""
    rng = np.random.default_rng(rep_seed)
    seg = np.repeat(np.arange(3), _REPS_PER_SEGMENT)
    n_reps = seg.size
    tenure = np.clip(rng.gamma(2.2, 1.8, size=n_reps), 0.3, 12.0).round(1)
    skill = 0.10 * (tenure - 4.0) + rng.normal(0, 0.25, size=n_reps)   # latent
    play_skill = rng.normal(0, 0.25, size=n_reps)                      # latent: how well this rep runs the play
    return pd.DataFrame({
        "rep_id": [f"R{i:02d}" for i in range(n_reps)], "seg": seg, "rep_tenure_years": tenure,
        "rep_skill": skill, "rep_play_effect": play_skill,
    })


def simulate(n: int = 6000, seed: int = 9, randomized: bool = False, effect_scale: float = 1.0):
    """Simulate opportunities. Returns (observed DataFrame, truth dict).

    randomized=True assigns the play by coin flip (a holdout experiment) instead of by rep
    judgment. truth holds each opportunity's win probability under both arms (`p0`, `p1`),
    the individual effect `tau = p1 - p0`, both potential outcomes, and summary effects.
    """
    rng = np.random.default_rng(seed)
    reps = _rep_table()
    rep_idx = rng.choice(len(reps), size=n, p=np.repeat(np.array([0.45, 0.33, 0.22]) / np.array(_REPS_PER_SEGMENT),
                                                         _REPS_PER_SEGMENT))
    seg = reps["seg"].to_numpy()[rep_idx]
    seg_c = seg - 1.0
    tenure = reps["rep_tenure_years"].to_numpy()[rep_idx]
    skill = reps["rep_skill"].to_numpy()[rep_idx]
    rep_play = reps["rep_play_effect"].to_numpy()[rep_idx]

    size_z = rng.normal(size=n)
    deal_size = np.exp(_LOG_SIZE_MEAN[seg] + _LOG_SIZE_SD * size_z).round(-2)
    competitor = rng.binomial(1, np.array([0.30, 0.50, 0.65])[seg])
    engagement = rng.normal(size=n)
    urgency = rng.normal(size=n)  # latent, affects the outcome only

    # Treatment: reps spend the VP on deals that look good and look big.
    p_t = _sigmoid(-0.7 + 0.5 * seg_c + 0.4 * size_z + 0.9 * engagement - 0.2 * competitor + 0.12 * (tenure - 4.0))
    if randomized:
        p_t = np.full(n, 0.5)
    t = rng.binomial(1, p_t)

    base = (-0.4 - 0.3 * seg_c + 1.0 * engagement - 0.8 * competitor - 0.2 * size_z + skill + 0.6 * urgency)
    sleeping_dog = (seg == 0) & (competitor == 0)
    tau_logit = effect_scale * (np.array([0.0, 0.45, 0.80])[seg] + 0.5 * competitor + 0.25 * size_z
                                - 0.35 * engagement - 0.7 * sleeping_dog + rep_play)
    p0, p1 = _sigmoid(base), _sigmoid(base + tau_logit)
    u = rng.uniform(size=n)
    won0, won1 = (u < p0).astype(int), (u < p1).astype(int)
    won = np.where(t == 1, won1, won0)
    booked = won * (deal_size * np.exp(rng.normal(-0.03, 0.08, size=n))).round(-2)

    df = pd.DataFrame({
        "opp_id": [f"{'H' if randomized else 'O'}{i:05d}" for i in range(n)],
        "rep_id": reps["rep_id"].to_numpy()[rep_idx],
        "segment": pd.Categorical(np.array(SEGMENTS)[seg], categories=SEGMENTS, ordered=True),
        "rep_tenure_years": tenure,
        "deal_size": deal_size,
        "competitor": competitor,
        "engagement": engagement.round(3),
        "play": t,
        "won": won,
        "booked_acv": booked,
    })
    tau = p1 - p0
    latent = pd.DataFrame({
        "opp_id": df["opp_id"], "buyer_urgency": urgency, "rep_skill": skill, "rep_play_effect": rep_play,
        "p_treat": p_t, "p0": p0, "p1": p1, "tau": tau, "won_0": won0, "won_1": won1,
        "sleeping_dog": sleeping_dog.astype(int),
    })
    net = tau * deal_size - PLAY_COST
    truth = {
        "latent": latent,
        "reps": reps,
        "play_cost": PLAY_COST,
        "ate_won": float(tau.mean()),
        "att_won": float(tau[t == 1].mean()),
        "naive_won": float(won[t == 1].mean() - won[t == 0].mean()),
        "cate_won": {s: float(tau[seg == i].mean()) for i, s in enumerate(SEGMENTS)},
        "cate_won_competitor": {int(c): float(tau[competitor == c].mean()) for c in (0, 1)},
        "cate_sleeping_dogs": float(tau[sleeping_dog].mean()),
        "share_negative": float((tau < 0).mean()),
        "share_worth_it": float((net > 0).mean()),
        "value_treat_all": float(net.sum()),
        "value_oracle": float(np.clip(net, 0, None).sum()),
        "value_rep_policy": float(net[t == 1].sum()),
    }
    return df, truth


def _read(path, schema):
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. Expected: {list(schema)}. "
            "Rename your columns to match. `engagement` can be any pre-decision score, standardized."
        )
    df["segment"] = pd.Categorical(df["segment"], categories=SEGMENTS, ordered=True)
    return df


def load(path: str | Path | None = None, **sim_kwargs):
    """Return (opportunities, truth). No path: simulated data with its answer key.
    With a CSV/Parquet path shaped like OPP_SCHEMA: your data and truth=None."""
    if path is None:
        return simulate(**sim_kwargs)
    return _read(path, OPP_SCHEMA), None


def load_holdout(path: str | Path | None = None, n: int = 4000, seed: int = 90):
    """Return (holdout, truth) for a sample where the play was assigned AT RANDOM.

    No path: a simulated coin-flip experiment on the same reps and deal mix. With a path:
    your own randomised (or otherwise well-adjusted) evaluation sample, truth=None.
    """
    if path is None:
        return simulate(n=n, seed=seed, randomized=True)
    return _read(path, OPP_SCHEMA), None

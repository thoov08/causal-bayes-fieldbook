"""Module 3 scenario: does running a proof of concept (POC) raise win rate?

Northwind Analytics' sales team runs a POC on some opportunities: a two-week trial in
the buyer's own environment, staffed by a sales engineer (SE). The CRO wants to know
whether POCs cause wins or whether reps simply offer them to deals that were going to
close anyway.

Everything here is simulated, so the true effect is known. The process has

- a latent confounder, `urgency` (how badly the buyer needs to buy this quarter),
- an observed proxy for it, `intent_score` (a noisy third-party intent signal),
- an instrument, `se_capacity` (SE hours free in the region that quarter),
- a pure cause of the outcome, `incumbent` (a competitor is already installed),
- a mediator, `tech_validated` (the buyer's platform team signed off),
- and a collider on the way to the outcome, `late_stage` (the deal reached procurement).

To use your own opportunity extract, pass a path to `load` with the columns in POC_SCHEMA.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]

POC_SCHEMA = {
    "opp_id": "unique id",
    "segment": "SMB | Mid-Market | Enterprise",
    "deal_size": "expected first-year ARR in $k (float)",
    "intent_score": "third-party buying-intent signal, standardized (float). A proxy for urgency",
    "se_capacity": "sales engineer hours free per open opportunity in the region-quarter, standardized (float)",
    "incumbent": "1 if a competing platform is already installed at the buyer",
    "poc": "treatment: 1 if a proof of concept was run",
    "tech_validated": "mediator: 1 if the buyer's platform team signed off",
    "late_stage": "1 if the opportunity reached procurement",
    "won": "outcome: 1 if closed-won (requires late_stage == 1)",
}
# Optional column. Present when reps logged it on the discovery call (`log_urgency=True`).
POC_OPTIONAL = {"urgency": "buyer urgency scored at discovery, standardized (float)"}

# Edges of the data generating process. `urgency` is latent unless it was logged.
POC_DAG = [
    ("segment", "deal_size"),
    ("segment", "poc"),
    ("segment", "tech_validated"),
    ("segment", "won"),
    ("deal_size", "poc"),
    ("deal_size", "won"),
    ("urgency", "intent_score"),
    ("urgency", "poc"),
    ("urgency", "late_stage"),
    ("urgency", "won"),
    ("se_capacity", "poc"),
    ("incumbent", "won"),
    ("poc", "tech_validated"),
    ("poc", "late_stage"),
    ("tech_validated", "late_stage"),
    ("tech_validated", "won"),
    ("late_stage", "won"),
]
POC_LATENT = ["urgency"]

# A fixed layout so the picture is the same every time it is drawn.
POC_POS = {
    "segment": (0.0, 2.0), "deal_size": (1.2, 2.6), "se_capacity": (0.0, 0.0),
    "urgency": (1.6, 3.6), "intent_score": (0.2, 3.6), "incumbent": (4.4, 2.8),
    "poc": (1.4, 1.0), "tech_validated": (2.6, 0.0), "late_stage": (3.2, 1.6),
    "won": (4.4, 1.0),
}

_LOG_SIZE_MEAN = np.array([2.7, 3.7, 4.9])
_LOG_SIZE_SD = 0.5


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n: int = 6000, seed: int = 11, proxy_noise: float = 1.0,
             confounding: float = 0.7, log_urgency: bool = False):
    """Simulate opportunities. Returns (observed DataFrame, truth dict).

    proxy_noise  sd of the noise in `intent_score` (0 makes the proxy a perfect measurement).
    confounding  strength of the urgency -> poc arrow (0 removes the confounding).
    log_urgency  if True the DataFrame includes the `urgency` column, as if reps had
                 scored it on every discovery call.
    truth holds the latent urgency, both potential outcomes for every opportunity and
    the true ATE / ATT / CATE-by-segment for `won`.
    """
    rng = np.random.default_rng(seed)
    seg = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    seg_c = seg - 1.0
    log_size = _LOG_SIZE_MEAN[seg] + rng.normal(0, _LOG_SIZE_SD, size=n)
    size_z = (log_size - _LOG_SIZE_MEAN[seg]) / _LOG_SIZE_SD

    urgency = rng.normal(size=n)                       # latent
    intent = urgency + rng.normal(0, 1.0, size=n) * proxy_noise
    se_capacity = rng.normal(size=n)
    incumbent = rng.binomial(1, 0.35, size=n)

    # Reps offer POCs to bigger deals and to buyers who seem ready to move, when an SE is free.
    p_t = _sigmoid(-0.5 + 0.5 * seg_c + 0.4 * size_z + confounding * urgency + 0.9 * se_capacity)
    t = rng.binomial(1, p_t)

    # Shared noise so both potential outcomes exist for every opportunity.
    u_m, u_l, u_c = rng.uniform(size=n), rng.uniform(size=n), rng.uniform(size=n)

    def p_tech(tt):
        return _sigmoid(-1.2 + 1.4 * tt - 0.4 * seg_c)

    def p_late(tt, mm):
        return _sigmoid(-2.0 + 1.3 * tt + 0.4 * mm + 1.6 * urgency)

    def p_close(mm):
        return _sigmoid(0.8 + 0.2 * mm + 1.2 * urgency - 2.0 * incumbent - 0.3 * seg_c - 0.3 * size_z)

    m0, m1 = (u_m < p_tech(0)).astype(int), (u_m < p_tech(1)).astype(int)
    l0, l1 = (u_l < p_late(0, m0)).astype(int), (u_l < p_late(1, m1)).astype(int)
    y0 = l0 * (u_c < p_close(m0)).astype(int)
    y1 = l1 * (u_c < p_close(m1)).astype(int)

    m = np.where(t == 1, m1, m0)
    late = np.where(t == 1, l1, l0)
    y = np.where(t == 1, y1, y0)

    df = pd.DataFrame({
        "opp_id": [f"O{i:05d}" for i in range(n)],
        "segment": pd.Categorical(np.array(SEGMENTS)[seg], categories=SEGMENTS, ordered=True),
        "deal_size": np.exp(log_size).round(1),
        "intent_score": intent.round(3),
        "se_capacity": se_capacity.round(3),
        "incumbent": incumbent,
        "poc": t,
        "tech_validated": m,
        "late_stage": late,
        "won": y,
    })
    if log_urgency:
        df.insert(3, "urgency", urgency.round(3))
    latent = pd.DataFrame({
        "opp_id": df["opp_id"], "urgency": urgency, "p_poc": p_t,
        "tech_0": m0, "tech_1": m1, "late_0": l0, "late_1": l1, "won_0": y0, "won_1": y1,
    })
    truth = {
        "latent": latent,
        "ate_won": float((y1 - y0).mean()),
        "att_won": float((y1 - y0)[t == 1].mean()),
        "cate_won": {s: float((y1 - y0)[seg == i].mean()) for i, s in enumerate(SEGMENTS)},
        "ate_late_stage_only": float((y1 - y0)[late == 1].mean()),
        "naive_won": float(y[t == 1].mean() - y[t == 0].mean()),
        "monotone": bool((y1 >= y0).all()),
    }
    return df, truth


def load(path: str | Path | None = None, **sim_kwargs):
    """Return (opportunities, truth). With no path: simulated data and its ground truth.

    With a path to a CSV or Parquet file shaped like POC_SCHEMA: your own data and
    truth=None. An `urgency` column is optional (see POC_OPTIONAL).
    """
    if path is None:
        return simulate(**sim_kwargs)
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in POC_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. Expected: {list(POC_SCHEMA)} "
            f"(optional: {list(POC_OPTIONAL)}). Rename your columns to match."
        )
    df["segment"] = pd.Categorical(df["segment"], categories=SEGMENTS, ordered=True)
    if not sim_kwargs.get("log_urgency", False) and "urgency" in df.columns:
        df = df.drop(columns="urgency")
    return df, None

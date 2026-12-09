"""Simulated B2B SaaS account data with a known causal structure.

The story: "Northwind Analytics" sells a data science publishing platform on annual
contracts. Customer Success runs a *guided onboarding program* for some accounts.
Did it cause more renewals?

Everything here is simulated, so the true effects are known and every exercise can
be checked. To use your own extract instead, pass a path to `load_accounts` with the
columns listed in ACCOUNT_SCHEMA.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]

ACCOUNT_SCHEMA = {
    "account_id": "unique id",
    "segment": "SMB | Mid-Market | Enterprise",
    "seats": "licensed seats (int)",
    "tenure_months": "months since first contract (int)",
    "usage_pre": "standardized product usage BEFORE the treatment decision (float)",
    "onboarded": "treatment: 1 if the account got the guided onboarding program",
    "adopted": "mediator: 1 if the account adopted scheduled publishing afterwards",
    "tickets": "support tickets filed after the treatment decision (int)",
    "renewed": "outcome: 1 if the account renewed",
    "nrr": "outcome: net revenue retention, percent (float)",
}

# Edges of the data generating process. Latent (unmeasured) nodes are in ACCOUNT_LATENT.
ACCOUNT_DAG = [
    ("segment", "seats"),
    ("segment", "usage_pre"),
    ("segment", "onboarded"),
    ("segment", "tickets"),
    ("segment", "renewed"),
    ("champion", "usage_pre"),
    ("champion", "renewed"),
    ("usage_pre", "onboarded"),
    ("usage_pre", "adopted"),
    ("usage_pre", "renewed"),
    ("onboarded", "adopted"),
    ("onboarded", "tickets"),
    ("onboarded", "renewed"),
    ("adopted", "renewed"),
    ("product_pain", "tickets"),
    ("product_pain", "renewed"),
]
ACCOUNT_LATENT = ["champion", "product_pain"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_accounts(n: int = 4000, seed: int = 7, effect_scale: float = 1.0):
    """Simulate accounts. Returns (observed DataFrame, truth dict).

    truth holds the latent variables, both potential outcomes for every account, and
    the true ATE / ATT / CATE-by-segment for `renewed` and `nrr`.
    """
    rng = np.random.default_rng(seed)
    seg = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    seg_c = seg - 1.0
    seats = np.maximum(3, np.round(rng.lognormal(np.array([2.3, 3.6, 5.0])[seg], 0.6))).astype(int)
    tenure = rng.integers(3, 61, size=n)

    champion = rng.normal(size=n)       # latent: strength of the internal champion
    product_pain = rng.normal(size=n)   # latent: how badly the product fits their stack

    usage_pre = 0.6 * champion + 0.3 * seg_c + rng.normal(0, 0.8, size=n)

    # Treatment: CSMs prioritise bigger accounts and accounts with weak early usage.
    p_t = _sigmoid(-0.4 + 0.7 * seg_c - 0.6 * usage_pre)
    t = rng.binomial(1, p_t)

    # Shared noise so both potential outcomes exist for every account.
    u_m, u_y = rng.uniform(size=n), rng.uniform(size=n)
    e_nrr = rng.normal(0, 6, size=n)

    def p_adopt(tt):
        return _sigmoid(-0.5 + 1.2 * effect_scale * tt + 0.8 * usage_pre)

    # Direct effect is heterogeneous: biggest for SMB and for low-usage accounts.
    direct = effect_scale * np.clip(np.array([0.60, 0.35, 0.15])[seg] - 0.15 * usage_pre, 0, None)

    def p_renew(tt, mm):
        return _sigmoid(0.6 + direct * tt + 0.9 * mm + 0.9 * usage_pre + 0.5 * champion
                        - 0.7 * product_pain + 0.3 * seg_c)

    def nrr_fn(tt, mm):
        return (95 + 6 * direct / 0.35 * tt + 8 * mm + 7 * usage_pre + 4 * champion
                - 5 * product_pain + e_nrr)

    m0, m1 = (u_m < p_adopt(0)).astype(int), (u_m < p_adopt(1)).astype(int)
    y0, y1 = (u_y < p_renew(0, m0)).astype(int), (u_y < p_renew(1, m1)).astype(int)
    y1_m0 = (u_y < p_renew(1, m0)).astype(int)  # for the natural direct effect
    nrr0, nrr1 = nrr_fn(0, m0), nrr_fn(1, m1)

    m = np.where(t == 1, m1, m0)
    y = np.where(t == 1, y1, y0)
    nrr = np.where(t == 1, nrr1, nrr0)
    tickets = rng.poisson(np.exp(0.3 + 0.5 * t + 0.6 * product_pain + 0.2 * seg_c))

    df = pd.DataFrame({
        "account_id": [f"A{i:05d}" for i in range(n)],
        "segment": pd.Categorical(np.array(SEGMENTS)[seg], categories=SEGMENTS, ordered=True),
        "seats": seats,
        "tenure_months": tenure,
        "usage_pre": usage_pre.round(3),
        "onboarded": t,
        "adopted": m,
        "tickets": tickets,
        "renewed": y,
        "nrr": nrr.round(1),
    })
    latent = pd.DataFrame({
        "account_id": df["account_id"], "champion": champion, "product_pain": product_pain,
        "p_treat": p_t, "renewed_0": y0, "renewed_1": y1, "renewed_1_m0": y1_m0,
        "adopted_0": m0, "adopted_1": m1, "nrr_0": nrr0, "nrr_1": nrr1,
    })
    truth = {
        "latent": latent,
        "ate_renewed": float((y1 - y0).mean()),
        "att_renewed": float((y1 - y0)[t == 1].mean()),
        "nde_renewed": float((y1_m0 - y0).mean()),
        "cate_renewed": {s: float((y1 - y0)[seg == i].mean()) for i, s in enumerate(SEGMENTS)},
        "ate_nrr": float((nrr1 - nrr0).mean()),
        "att_nrr": float((nrr1 - nrr0)[t == 1].mean()),
        "cate_nrr": {s: float((nrr1 - nrr0)[seg == i].mean()) for i, s in enumerate(SEGMENTS)},
        "naive_renewed": float(y[t == 1].mean() - y[t == 0].mean()),
        "naive_nrr": float(nrr[t == 1].mean() - nrr[t == 0].mean()),
    }
    return df, truth


def load_accounts(path: str | Path | None = None, **sim_kwargs):
    """Return (accounts, truth). With no path: simulated data and its ground truth.

    With a path to a CSV or Parquet file shaped like ACCOUNT_SCHEMA: your own data and
    truth=None (there is no answer key for real data; the checkers say so).
    """
    if path is None:
        return simulate_accounts(**sim_kwargs)
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in ACCOUNT_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. Expected: {list(ACCOUNT_SCHEMA)}. "
            "Rename your columns to match, or drop the ones a module does not use."
        )
    df["segment"] = pd.Categorical(df["segment"], categories=SEGMENTS, ordered=True)
    return df, None

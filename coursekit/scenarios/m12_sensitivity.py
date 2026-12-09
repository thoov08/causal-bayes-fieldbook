"""Module 12 scenario: the onboarding accounts, plus the columns a sensitivity analysis needs.

Same simulated company and the same accounts as `ck.saas.load_accounts` (Northwind Analytics,
guided onboarding program). This module adds five columns to them:

- `arr`             contract value in dollars, so effects can be turned into money
- `nrr_prior`       a negative control OUTCOME: last year's NRR, which this year's onboarding cannot
                    have caused, but which shares the hidden causes of this year's NRR
- `webinar_invited` a negative control EXPOSURE: marketing invites low-usage accounts to a webinar
                    that does nothing for retention
- `usage_proxy`     a noisy measurement of `usage_pre` (a kickoff-survey score)
- `nrr_recorded`    `nrr` with values missing not at random (finance closes the books on healthy
                    and on CSM-managed accounts more reliably)

Everything is simulated, so the truth is known.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import saas

PRICE_PER_SEAT = 1500.0   # dollars per seat per year
PROXY_ERROR_SD = 0.7      # measurement error sd of usage_proxy, "known from an audit"

SCHEMA = {
    **saas.ACCOUNT_SCHEMA,
    "arr": "annual recurring revenue at the start of the contract year, dollars (float)",
    "nrr_prior": "negative control outcome: NRR in the year BEFORE the onboarding decision (float)",
    "webinar_invited": "negative control exposure: 1 if marketing invited the account to a webinar",
    "usage_proxy": "noisy measurement of usage_pre from a kickoff survey (float)",
    "nrr_recorded": "nrr as it appears in the finance system; missing for some accounts (float)",
}

# Edges of the data generating process for the NRR outcome. Latent nodes are in LATENT.
DAG = [
    ("segment", "seats"), ("seats", "arr"),
    ("segment", "usage_pre"), ("segment", "onboarded"), ("segment", "nrr"),
    ("champion", "usage_pre"), ("champion", "nrr"), ("champion", "nrr_prior"),
    ("usage_pre", "onboarded"), ("usage_pre", "adopted"), ("usage_pre", "nrr"),
    ("usage_pre", "webinar_invited"), ("usage_pre", "usage_proxy"),
    ("onboarded", "adopted"), ("onboarded", "nrr"), ("adopted", "nrr"),
    ("product_pain", "nrr"), ("product_pain", "nrr_prior"), ("segment", "nrr_prior"),
    ("nrr", "nrr_recorded"), ("onboarded", "nrr_recorded"),
]
LATENT = ["champion", "product_pain"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(seed: int = 7, n: int = 4000, **kw):
    """Returns (accounts DataFrame, truth dict). Extends ck.saas.simulate_accounts."""
    df, truth = saas.simulate_accounts(n=n, seed=seed, **kw)
    rng = np.random.default_rng(seed + 1200)
    lat = truth["latent"]
    champion, pain = lat["champion"].to_numpy(), lat["product_pain"].to_numpy()
    seg_c = df["segment"].cat.codes.to_numpy() - 1.0
    usage, t, nrr = df["usage_pre"].to_numpy(), df["onboarded"].to_numpy(), df["nrr"].to_numpy()

    arr = (df["seats"].to_numpy() * PRICE_PER_SEAT * rng.lognormal(0, 0.15, size=n)).round(-2)
    nrr_prior = 96 + 5 * champion - 3 * pain + 2 * seg_c + rng.normal(0, 6, size=n)
    webinar = np.random.default_rng(seed + 1212).binomial(1, _sigmoid(-0.3 - 0.8 * usage))
    usage_proxy = usage + rng.normal(0, PROXY_ERROR_SD, size=n)
    p_recorded = _sigmoid(1.0 + 0.12 * (nrr - 95) + 1.0 * t)
    recorded = rng.uniform(size=n) < p_recorded

    df = df.assign(
        arr=arr,
        nrr_prior=nrr_prior.round(1),
        webinar_invited=webinar,
        usage_proxy=usage_proxy.round(3),
        nrr_recorded=np.where(recorded, nrr, np.nan),
    )
    gain = arr * (lat["nrr_1"].to_numpy() - lat["nrr_0"].to_numpy()) / 100.0
    truth = dict(truth)
    truth.update({
        "proxy_error_sd": PROXY_ERROR_SD,
        "dollar_gain": gain,                       # true revenue gain per account if onboarded
        "dollar_gain_by_segment": {s: float(gain[df["segment"] == s].mean()) for s in saas.SEGMENTS},
        "share_recorded": float(recorded.mean()),
    })
    return df, truth


def load(path: str | Path | None = None, **kw):
    """Return (accounts, truth). With a path to a CSV or Parquet shaped like SCHEMA: your own
    data and truth=None."""
    if path is None:
        return simulate(**kw)
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. Expected: {list(SCHEMA)}. "
            "Rename your columns to match. If you have no negative control, proxy or contract "
            "value, add a placeholder column and skip the sections that use it."
        )
    df["segment"] = pd.Categorical(df["segment"], categories=saas.SEGMENTS, ordered=True)
    return df, None

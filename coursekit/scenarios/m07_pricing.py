"""Module 7 scenarios: a packaging change rolled out by region, with known truth.

The story: Northwind Analytics launched a self-serve "Team" plan (and moved scheduled
publishing into it) in some sales regions. Nobody randomised which regions went first:
Sales Ops picked regions where trial-to-paid conversion was weak.

Two simulators, both fully synthetic:

* `simulate`     a region-by-month panel for difference-in-differences. One adoption month
                 or a staggered rollout, a known ATT, a knob that breaks parallel trends and
                 a knob for anticipation.
* `simulate_sc`  one treated region and a pool of donor regions whose monthly new ARR follows
                 a latent factor model, for synthetic control.

`load` and `load_sc` return (DataFrame, truth). Pass a path to use your own panel instead:
you get truth=None and every notebook cell still runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = [
    "US-Northeast", "US-Southeast", "US-Midwest", "US-Texas", "US-Mountain", "US-California",
    "US-Northwest", "Canada-East", "Canada-West", "Mexico", "Brazil", "Colombia", "UK-London",
    "UK-North", "Ireland", "France", "Benelux", "Germany-North", "Germany-South", "Switzerland",
    "Nordics", "Iberia", "Italy", "Poland", "Israel", "UAE", "India", "Singapore", "Japan",
    "Australia", "New-Zealand", "South-Korea", "South-Africa", "Chile", "Austria", "Czechia",
]

PANEL_SCHEMA = {
    "region": "unit id: sales region (str)",
    "month": "time index, consecutive integers starting at 1",
    "adopt_month": "first month the new plan was live in the region; 0 if never",
    "treated_region": "1 if the region ever gets the new plan",
    "plan_live": "treatment indicator D_it: 1 in region-months with the new plan live",
    "trials": "trials that started in the region-month (int)",
    "conversion": "outcome: trial-to-paid conversion, percent (float)",
}

SC_SCHEMA = {
    "region": "unit id: sales region (str)",
    "month": "time index, consecutive integers starting at 1",
    "treated_region": "1 for the single treated region, 0 for donors",
    "post": "1 in months at or after the launch",
    "new_arr": "outcome: new ARR booked in the region-month, $k (float)",
}

# Data generating process as an edge list. Latent nodes have no column.
PRICING_DAG = [
    ("region_baseline", "rollout_region"),
    ("region_baseline", "conversion"),
    ("calendar_month", "market_conditions"),
    ("market_conditions", "conversion"),
    ("rollout_region", "plan_live"),
    ("calendar_month", "plan_live"),
    ("plan_live", "conversion"),
    ("regional_momentum", "rollout_region"),
    ("regional_momentum", "conversion"),
]
PRICING_LATENT = ["region_baseline", "market_conditions", "regional_momentum"]

SC_DAG = [
    ("global_factors", "treated_new_arr"),
    ("global_factors", "donor_new_arr"),
    ("region_loadings", "treated_new_arr"),
    ("region_loadings", "donor_new_arr"),
    ("region_loadings", "launch_region"),
    ("launch_region", "plan_live"),
    ("calendar_month", "plan_live"),
    ("calendar_month", "global_factors"),
    ("plan_live", "treated_new_arr"),
]
SC_LATENT = ["global_factors", "region_loadings"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(seed: int = 7, n_regions: int = 30, n_months: int = 24, adopt_month: int = 13,
             staggered: bool = False, cohort_months=(9, 13, 17), effect: float = 2.0,
             effect_growth: float = 0.0, cohort_effects=(3.2, 2.0, 0.8),
             trend_violation: float = 0.0, anticipation: float = 0.0,
             anticipation_months: int = 2, noise: float = 0.7):
    """Region-by-month panel of trial-to-paid conversion. Returns (DataFrame, truth dict).

    effect             full-strength effect of the new plan, in conversion points
                       (single-adoption variant). It ramps in over three months.
    staggered          if True, treated regions adopt in `cohort_months` and each cohort has
                       its own effect size from `cohort_effects`, which grows by
                       `effect_growth` (a fraction per month since adoption).
    trend_violation    extra points per month that rollout regions gain with or without the
                       plan. Zero means parallel trends holds.
    anticipation       shift in conversion during the `anticipation_months` months before
                       adoption (negative: prospects wait for the announced plan).
    """
    rng = np.random.default_rng(seed)
    regions = REGIONS[:n_regions] if n_regions <= len(REGIONS) else [f"Region-{i:02d}" for i in range(n_regions)]
    months = np.arange(1, n_months + 1)

    baseline = rng.normal(0, 2.5, size=n_regions)           # latent region effect
    size = rng.lognormal(0, 0.4, size=n_regions)
    shocks = rng.normal(0, 0.6, size=n_months)
    market = 1.2 * np.sin(2 * np.pi * months / 12) + 0.10 * months + shocks   # latent time effect

    # Selection: Sales Ops rolls out where conversion is weak. Selection on the LEVEL is fine
    # for DiD. Selection on the TREND (trend_violation) is not.
    p_roll = _sigmoid(-0.2 - 0.6 * baseline)
    treated = rng.uniform(size=n_regions) < p_roll
    if treated.sum() < 6 or (~treated).sum() < 6:   # keep both groups usable for any seed
        order = np.argsort(-p_roll)
        treated = np.zeros(n_regions, dtype=bool)
        treated[order[: n_regions // 2]] = True

    adopt = np.zeros(n_regions, dtype=int)
    unit_scale = np.clip(rng.normal(1.0, 0.25, size=n_regions), 0.3, None)   # effect heterogeneity
    full_effect = np.zeros(n_regions)
    if staggered:
        idx = np.flatnonzero(treated)
        idx = idx[np.argsort(baseline[idx])]                 # weakest regions go first
        for k, chunk in enumerate(np.array_split(idx, len(cohort_months))):
            adopt[chunk] = cohort_months[k]
            full_effect[chunk] = cohort_effects[k] * unit_scale[chunk]
    else:
        adopt[treated] = adopt_month
        full_effect[treated] = effect * unit_scale[treated]

    t_grid, a_grid = np.meshgrid(months, adopt, indexing="xy")      # shape (regions, months)
    event_time = np.where(a_grid > 0, t_grid - a_grid, -999)
    live = (a_grid > 0) & (event_time >= 0)
    ramp = np.clip((event_time + 1) / 3.0, 0, 1)
    growth = 1.0 + effect_growth * np.clip(event_time, 0, None)
    tau = np.where(live, full_effect[:, None] * ramp * growth, 0.0)
    antic = np.where((a_grid > 0) & (event_time < 0) & (event_time >= -anticipation_months),
                     anticipation, 0.0)

    eps = rng.normal(0, noise, size=(n_regions, n_months)) / np.sqrt(size)[:, None]
    y0 = (18.0 + baseline[:, None] + market[None, :]
          + trend_violation * treated[:, None] * (months[None, :] - 1) + eps)
    y = y0 + tau + antic
    trials = rng.poisson(350 * size[:, None] * (1 + 0.1 * np.sin(2 * np.pi * months / 12))[None, :])

    r_idx, m_idx = np.meshgrid(np.arange(n_regions), np.arange(n_months), indexing="ij")
    df = pd.DataFrame({
        "region": np.array(regions)[r_idx.ravel()],
        "month": months[m_idx.ravel()],
        "adopt_month": adopt[r_idx.ravel()],
        "treated_region": treated[r_idx.ravel()].astype(int),
        "plan_live": live.ravel().astype(int),
        "trials": trials.ravel(),
        "conversion": y.ravel().round(3),
    })
    cells = df[["region", "month", "adopt_month"]].assign(
        event_time=np.where(a_grid > 0, event_time, np.nan).ravel(), tau=tau.ravel(),
        anticipation=antic.ravel(), y0=y0.ravel())
    post = cells[df["plan_live"] == 1]
    first, last = (min(cohort_months), n_months) if staggered else (adopt_month, n_months)
    pre_mask, post_mask = months < first, months >= first
    truth = {
        "att": float(post["tau"].mean()),
        "att_trial_weighted": float(np.average(post["tau"], weights=df.loc[post.index, "trials"])),
        "att_by_event_time": post.groupby("event_time")["tau"].mean(),
        "att_by_cohort": post.groupby("adopt_month")["tau"].mean().to_dict(),
        "att_by_cohort_month": post.groupby(["adopt_month", "month"])["tau"].mean(),
        "cells": cells,
        "region": pd.DataFrame({"region": regions, "baseline": baseline, "size": size,
                                "treated_region": treated.astype(int), "adopt_month": adopt,
                                "full_effect": full_effect}),
        "market": pd.Series(market, index=months, name="market_conditions"),
        "naive_post_gap": float(y[treated][:, post_mask].mean() - y[~treated][:, post_mask].mean()),
        "naive_before_after": float(y[treated][:, post_mask].mean() - y[treated][:, pre_mask].mean()),
        "params": {"effect": effect, "staggered": staggered, "trend_violation": trend_violation,
                   "anticipation": anticipation, "anticipation_months": anticipation_months,
                   "effect_growth": effect_growth, "adopt_month": adopt_month,
                   "cohort_months": tuple(cohort_months), "window": (first, last)},
    }
    return df, truth


def simulate_sc(seed: int = 11, n_donors: int = 15, n_pre: int = 36, n_post: int = 12,
                effect: float = 14.0, noise: float = 2.0, treated_name: str = "UK-London"):
    """One treated region, `n_donors` donors, monthly new ARR ($k). Returns (DataFrame, truth).

    New ARR follows a latent factor model: every region loads on a growth factor and a
    seasonal factor with its own loadings. The treated region loads heavily on growth, so
    its untreated path is NOT parallel to the donor average, and DiD is biased. Its loadings
    are a convex combination of a few donors, so a weighted donor average can track it.
    """
    rng = np.random.default_rng(seed)
    n_months = n_pre + n_post
    months = np.arange(1, n_months + 1)
    donors = [r for r in REGIONS if r != treated_name][:n_donors]

    growth = np.cumsum(rng.normal(0.8, 0.9, size=n_months))             # latent factor 1
    season = 6.0 * np.sin(2 * np.pi * months / 12 + 0.6)                 # latent factor 2
    cycle = np.cumsum(rng.normal(0, 1.2, size=n_months))                 # latent factor 3
    factors = np.column_stack([growth, season, cycle])

    load = np.column_stack([rng.uniform(0.2, 1.6, n_donors), rng.uniform(0.0, 1.5, n_donors),
                            rng.normal(0, 1.0, n_donors)])
    level = rng.uniform(60, 140, size=n_donors)
    # Treated region: a convex combination of the three donors that load most on growth.
    top = np.argsort(-load[:, 0])[:3]
    w_true = np.zeros(n_donors)
    w_true[top] = [0.5, 0.3, 0.2]
    load_treated, level_treated = w_true @ load, float(w_true @ level)

    y_donors = level[None, :] + factors @ load.T + rng.normal(0, noise, size=(n_months, n_donors))
    y0_treated = level_treated + factors @ load_treated + rng.normal(0, noise, size=n_months)
    k = np.arange(n_post)
    effect_path = np.concatenate([np.zeros(n_pre), effect * np.clip((k + 1) / 4.0, 0, 1)])
    y_treated = y0_treated + effect_path

    frames = [pd.DataFrame({"region": treated_name, "month": months, "treated_region": 1,
                            "post": (months > n_pre).astype(int), "new_arr": y_treated.round(2)})]
    for j, name in enumerate(donors):
        frames.append(pd.DataFrame({"region": name, "month": months, "treated_region": 0,
                                    "post": (months > n_pre).astype(int),
                                    "new_arr": y_donors[:, j].round(2)}))
    df = pd.concat(frames, ignore_index=True)
    post = months > n_pre
    did = float((y_treated[post].mean() - y_treated[~post].mean())
                - (y_donors[post].mean() - y_donors[~post].mean()))
    truth = {
        "effect_path": pd.Series(effect_path, index=months, name="effect"),
        "cumulative": float(effect_path.sum()),
        "avg_post_effect": float(effect_path[post].mean()),
        "y0": pd.Series(y0_treated, index=months, name="y0"),
        "weights": pd.Series(w_true, index=donors, name="true_weight"),
        "loadings": pd.DataFrame(load, index=donors, columns=["growth", "season", "cycle"]),
        "factors": pd.DataFrame(factors, index=months, columns=["growth", "season", "cycle"]),
        "naive_did": did,
        "params": {"n_pre": n_pre, "n_post": n_post, "effect": effect, "noise": noise,
                   "treated_name": treated_name},
    }
    return df, truth


def _read(path, schema):
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. Expected: {list(schema)}. "
            "Rename your columns to match. One row per unit and period, no gaps.")
    return df


def load(path: str | Path | None = None, **sim_kwargs):
    """Return (panel, truth). With no path: the simulated rollout and its answer key.

    With a path to a CSV or Parquet file shaped like PANEL_SCHEMA: your own balanced panel
    and truth=None.
    """
    if path is None:
        return simulate(**sim_kwargs)
    df = _read(path, PANEL_SCHEMA)
    counts = df.groupby("region")["month"].nunique()
    if counts.nunique() != 1 or df.duplicated(["region", "month"]).any():
        raise ValueError("The panel must be balanced: every region observed once in every month.")
    return df.sort_values(["region", "month"]).reset_index(drop=True), None


def load_sc(path: str | Path | None = None, **sim_kwargs):
    """Return (panel, truth) for synthetic control: exactly one region with treated_region=1."""
    if path is None:
        return simulate_sc(**sim_kwargs)
    df = _read(path, SC_SCHEMA)
    if df.loc[df["treated_region"] == 1, "region"].nunique() != 1:
        raise ValueError("Synthetic control needs exactly one region with treated_region == 1.")
    return df.sort_values(["region", "month"]).reset_index(drop=True), None

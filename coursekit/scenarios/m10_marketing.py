"""Module 10 scenario: three years of weekly marketing spend and qualified pipeline.

Northwind Analytics spends on four channels: paid search, paid social (LinkedIn),
events and webinars. The CMO wants to know what each dollar returns and how to move
next year's budget.

Everything here is simulated. Each channel has a geometric adstock (carry-over) and a
saturating response, so the true contribution, ROAS and marginal ROAS of every channel
are known. One thing makes the problem hard on purpose: a latent *demand* process
raises branded-search volume, and so paid-search spend, and also raises pipeline
directly. A model that ignores it gives paid search credit for demand.

`simulate_geo` adds a geo holdout lift test in the 20 weeks after the modelling
window: paid search is switched off in half of the sales regions for 12 weeks.

To use your own extract, pass a path to `load` (weekly) or `load_geo` (region x week).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["search", "social", "events", "webinars"]
MAX_LAG = 8
N_WEEKS = 156
GEO_PRE_WEEKS, GEO_TEST_WEEKS = 8, 12

WEEKLY_SCHEMA = {
    "week": "week start date",
    "spend_search": "paid search spend, $k (float)",
    "spend_social": "paid social spend, $k (float)",
    "spend_events": "events and conferences spend, $k (float)",
    "spend_webinars": "content and webinars spend, $k (float)",
    "launch": "control: 1 from the week of the major product launch onward",
    "category_index": "demand proxy: search-interest index for the product category (float)",
    "pipeline": "outcome: qualified pipeline created that week, $k (float)",
}
GEO_SCHEMA = {
    "region": "sales region id",
    "week": "week start date",
    "period": "'pre' or 'test'",
    "holdout": "1 if paid search was withheld from this region during the test",
    "region_share": "region's share of national pipeline before the test (float, sums to 1 over regions)",
    "spend_search_planned": "paid search spend the region would have had, $k",
    "spend_search": "paid search spend the region actually had, $k",
    "pipeline": "outcome: qualified pipeline created in the region that week, $k",
}

# The data generating process, collapsed over time (adstock means spend also acts with a lag).
MMM_DAG = [
    ("demand", "spend_search"),
    ("demand", "category_index"),
    ("demand", "pipeline"),
    ("budget_plan", "spend_search"),
    ("budget_plan", "spend_social"),
    ("budget_plan", "spend_webinars"),
    ("season", "spend_events"),
    ("season", "pipeline"),
    ("launch", "spend_social"),
    ("launch", "pipeline"),
    ("spend_search", "pipeline"),
    ("spend_social", "pipeline"),
    ("spend_events", "pipeline"),
    ("spend_webinars", "pipeline"),
]
MMM_LATENT = ["demand", "budget_plan"]

# True response parameters: adstock decay, half-saturation spend ($k/week), ceiling ($k pipeline/week).
TRUE_PARAMS = {
    "search": {"alpha": 0.20, "half_sat": 25.0, "ceiling": 150.0},
    "social": {"alpha": 0.40, "half_sat": 40.0, "ceiling": 180.0},
    "events": {"alpha": 0.70, "half_sat": 50.0, "ceiling": 140.0},
    "webinars": {"alpha": 0.50, "half_sat": 15.0, "ceiling": 90.0},
}
_DEMAND_TO_PIPELINE = 55.0
_DEMAND_TO_SEARCH = 4.0


def geometric_adstock(x, alpha, max_lag=MAX_LAG):
    """Weighted moving sum with weights alpha**lag, normalised to sum to 1."""
    w = alpha ** np.arange(max_lag)
    w = w / w.sum()
    padded = np.concatenate([np.zeros(max_lag - 1), np.asarray(x, dtype=float)])
    return np.array([padded[i:i + max_lag][::-1] @ w for i in range(len(x))])


def saturation(x, half_sat):
    """Michaelis-Menten curve: 0 at no spend, 0.5 at half_sat, approaching 1."""
    return x / (x + half_sat)


def channel_contribution(spend, channel):
    p = TRUE_PARAMS[channel]
    return p["ceiling"] * saturation(geometric_adstock(spend, p["alpha"]), p["half_sat"])


def _national(seed: int, n_weeks: int):
    """National weekly series for n_weeks. Returns (frame with spends and components, demand)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    week = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    woy = 2 * np.pi * (week.dayofyear.to_numpy() / 365.25)
    season = 28 * np.sin(woy - 1.2) + 14 * np.cos(2 * woy)

    demand = np.zeros(n_weeks)
    shocks = rng.normal(0, np.sqrt(1 - 0.85**2), size=n_weeks)
    demand[0] = rng.normal()
    for i in range(1, n_weeks):
        demand[i] = 0.85 * demand[i - 1] + shocks[i]

    quarter = t // 13
    n_q = quarter.max() + 1
    plan_social = rng.uniform(14, 46, size=n_q)[quarter]       # quarterly budget decisions
    plan_search = rng.normal(0, 6, size=n_q)[quarter]
    launch_week = 96
    launch = (t >= launch_week).astype(int)
    launch_push = np.where((t >= launch_week) & (t < launch_week + 8), 14.0, 0.0)

    spend = {
        "search": np.clip(22 + plan_search + _DEMAND_TO_SEARCH * demand + rng.normal(0, 2, n_weeks), 3, None),
        "social": np.clip(plan_social + launch_push + rng.normal(0, 3, n_weeks), 2, None),
        "webinars": np.clip(0.34 * plan_social + 2 + rng.normal(0, 2.0, n_weeks), 1, None),
    }
    # Events: a few big conference weeks each year, in spring and autumn, and a trickle otherwise.
    events = rng.uniform(1, 5, n_weeks)
    for year_start in range(0, n_weeks, 52):
        for offset in (9, 14, 19, 24, 37, 41, 45, 48):
            wk = year_start + offset + rng.integers(-1, 2)
            if wk < n_weeks:
                events[wk] += rng.uniform(60, 190)
    spend["events"] = events

    frame = pd.DataFrame({"week": week, **{f"spend_{c}": spend[c].round(2) for c in CHANNELS}, "launch": launch})
    frame["category_index"] = (100 + 15 * demand + rng.normal(0, 4, n_weeks)).round(1)
    base = 420 + 0.6 * t + season + 60 * launch + _DEMAND_TO_PIPELINE * demand
    return frame, demand, base, rng


def _marginal_roas(spend, channel, bump=0.10):
    extra = channel_contribution(spend * (1 + bump), channel).sum() - channel_contribution(spend, channel).sum()
    return float(extra / (bump * spend.sum()))


def simulate(seed: int = 10, n_weeks: int = N_WEEKS):
    """Simulate weekly national data. Returns (DataFrame, truth dict)."""
    frame, demand, base, rng = _national(seed, n_weeks + GEO_PRE_WEEKS + GEO_TEST_WEEKS)
    frame, demand, base = frame.iloc[:n_weeks].copy(), demand[:n_weeks], base[:n_weeks]
    contrib = pd.DataFrame({c: channel_contribution(frame[f"spend_{c}"].to_numpy(), c) for c in CHANNELS})
    noise = np.random.default_rng(seed + 1).normal(0, 30, n_weeks)
    frame["pipeline"] = (base + contrib.sum(axis=1).to_numpy() + noise).round(1)
    spend_total = {c: float(frame[f"spend_{c}"].sum()) for c in CHANNELS}
    truth = {
        "latent": pd.DataFrame({"week": frame["week"], "demand": demand, "baseline": base}),
        "params": TRUE_PARAMS,
        "contribution_weekly": contrib,
        "contribution": {c: float(contrib[c].sum()) for c in CHANNELS},
        "contribution_share": {c: float(contrib[c].sum() / frame["pipeline"].sum()) for c in CHANNELS},
        "roas": {c: float(contrib[c].sum() / spend_total[c]) for c in CHANNELS},
        "marginal_roas": {c: _marginal_roas(frame[f"spend_{c}"].to_numpy(), c) for c in CHANNELS},
        "media_share": float(contrib.to_numpy().sum() / frame["pipeline"].sum()),
    }
    return frame, truth


def reallocation_gain(frame, multipliers):
    """TRUE change in total pipeline ($k) if each channel's weekly spend were scaled by multipliers[channel]."""
    gain = 0.0
    for c in CHANNELS:
        s = frame[f"spend_{c}"].to_numpy()
        gain += channel_contribution(s * multipliers.get(c, 1.0), c).sum() - channel_contribution(s, c).sum()
    return float(gain)


def simulate_geo(seed: int = 10, n_regions: int = 12, n_weeks: int = N_WEEKS):
    """Geo holdout test in the weeks right after the modelling window. Returns (DataFrame, truth dict).

    Paid search is withheld from half of the regions (chosen at random) for GEO_TEST_WEEKS weeks.
    Regions share national demand, season and the other channels in proportion to their size.
    """
    total = n_weeks + GEO_PRE_WEEKS + GEO_TEST_WEEKS
    frame, demand, base, _ = _national(seed, total)
    rng = np.random.default_rng(seed + 2)
    other = sum(channel_contribution(frame[f"spend_{c}"].to_numpy(), c) for c in CHANNELS if c != "search")
    share = rng.dirichlet(np.full(n_regions, 6.0))
    level = 1 + rng.normal(0, 0.08, n_regions)
    holdout = np.zeros(n_regions, dtype=int)
    holdout[rng.choice(n_regions, n_regions // 2, replace=False)] = 1
    window = slice(n_weeks, total)
    is_test = np.arange(total) >= n_weeks + GEO_PRE_WEEKS
    national_search = frame["spend_search"].to_numpy()

    rows, lost, withheld = [], 0.0, 0.0
    for r in range(n_regions):
        planned_equiv = national_search.copy()                      # region spend at national-equivalent intensity
        actual_equiv = np.where(is_test & (holdout[r] == 1), 0.0, planned_equiv)
        contrib_planned = channel_contribution(planned_equiv, "search")
        contrib_actual = channel_contribution(actual_equiv, "search")
        noise = rng.normal(0, 45, total)
        pipeline = share[r] * (level[r] * (base + other) + contrib_actual + noise)
        lost += share[r] * (contrib_planned - contrib_actual)[window].sum()
        withheld += share[r] * (planned_equiv - actual_equiv)[window].sum()
        rows.append(pd.DataFrame({
            "region": f"G{r:02d}", "week": frame["week"].to_numpy()[window],
            "period": np.where(is_test[window], "test", "pre"), "holdout": holdout[r], "region_share": round(float(share[r]), 4),
            "spend_search_planned": (share[r] * planned_equiv[window]).round(3),
            "spend_search": (share[r] * actual_equiv[window]).round(3),
            "pipeline": pipeline[window].round(2),
        }))
    geo = pd.concat(rows, ignore_index=True)
    truth = {
        "incremental_roas": float(lost / withheld),
        "pipeline_lost": float(lost),
        "spend_withheld": float(withheld),
        "test_mean_national_spend": float(national_search[n_weeks + GEO_PRE_WEEKS:total].mean()),
    }
    return geo, truth


def _read(path, schema, date_col="week"):
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. Expected: {list(schema)}. "
            "Rename your channels to the four spend_* columns (sum or drop the rest), and use any "
            "pre-determined demand indicator as category_index."
        )
    df[date_col] = pd.to_datetime(df[date_col])
    return df.sort_values(date_col).reset_index(drop=True)


def load(path: str | Path | None = None, **sim_kwargs):
    """Return (weekly, truth). No path: simulated data and its answer key. With a path: truth=None."""
    if path is None:
        return simulate(**sim_kwargs)
    return _read(path, WEEKLY_SCHEMA), None


def load_geo(path: str | Path | None = None, **sim_kwargs):
    """Return (geo, truth) for the geo holdout test. With a path shaped like GEO_SCHEMA: truth=None."""
    if path is None:
        return simulate_geo(**sim_kwargs)
    return _read(path, GEO_SCHEMA), None

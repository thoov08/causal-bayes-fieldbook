"""Module 5 helpers: real NFL fourth downs, plus a semi-synthetic version with a known effect.

Two things live here.

1. `prepare(seasons)` takes the REAL fourth-down decisions from `ck.nfl.fourth_downs` and
   adds the pre-snap context a causal analysis needs (who is favoured, how the offence has
   played so far in this game, whether the team went on to win).

2. `semi_synthetic(df, ...)` keeps the real situations and the real go/kick decisions and
   replaces the outcome with a SIMULATED one whose causal effect is known. Real data has no
   answer key. This gives the estimator one before you point it at the real outcome.

`simulate` and `load` follow the convention of the other scenario files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import nfl

SCHEMA = {
    "ydstogo": "yards needed for a first down",
    "yardline_100": "yards from the opponent's end zone (1 = goal line, 99 = own 1)",
    "score_differential": "offence score minus defence score before the play",
    "game_seconds_remaining": "seconds left in the game",
    "wp": "pre-snap win probability of the offence (nflfastR model)",
    "posteam_spread": "points the offence was favoured by before kickoff (negative = underdog)",
    "form_epa": "offence's mean EPA per play on downs 1 to 3 earlier in this game",
    "coach": "head coach of the offence",
    "went": "treatment: 1 = went for it, 0 = kicked (punt or field goal)",
    "wpa": "outcome: win probability added by the play (nflfastR model)",
}

# The process that generates a fourth-down row. Dashed (latent) nodes are things the coach
# knows and the play-by-play does not record.
FOURTH_DOWN_DAG = [
    ("situation", "went"),
    ("situation", "wpa"),
    ("team_strength", "went"),
    ("team_strength", "wpa"),
    ("team_strength", "situation"),
    ("coach_aggressiveness", "went"),
    ("coach_aggressiveness", "short_yardage_package"),
    ("short_yardage_package", "went"),
    ("short_yardage_package", "wpa"),
    ("matchup_and_game_plan", "went"),
    ("matchup_and_game_plan", "wpa"),
    ("matchup_and_game_plan", "form_epa"),
    ("weather", "went"),
    ("weather", "wpa"),
]
FOURTH_DOWN_LATENT = ["coach_aggressiveness", "short_yardage_package", "matchup_and_game_plan"]


def prepare(seasons=range(2018, 2025)) -> pd.DataFrame:
    """Real fourth-down decisions with pre-snap context added. One row per decision.

    Added columns: `home`, `posteam_spread`, `won` (1 / 0.5 / 0 for the offence),
    `form_epa` and `form_plays` (the offence's EPA per play on downs 1 to 3 earlier in the
    same game, and how many plays that is), `minutes_left`, `kick_type`.
    """
    seasons = list(seasons)
    fd = nfl.fourth_downs(seasons)
    pbp = nfl.load_pbp(seasons)

    key = pbp[["game_id", "play_id", "posteam_type", "spread_line", "result"]]
    fd = fd.merge(key, on=["game_id", "play_id"], how="left", validate="one_to_one",
                  suffixes=("", "_pbp"))
    home = (fd["posteam_type"] == "home").to_numpy()
    fd["home"] = home.astype(int)
    fd["posteam_spread"] = np.where(home, fd["spread_line_pbp"], -fd["spread_line_pbp"])
    margin = np.where(home, fd["result"], -fd["result"])
    fd["won"] = np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, 0.5))

    # In-game form: mean EPA of this offence on earlier downs 1-3 in the same game.
    early = pbp[pbp["down"].isin([1, 2, 3]) & pbp["play_type"].isin(["pass", "run"])
                & pbp["epa"].notna()][["game_id", "play_id", "posteam", "epa"]]
    early = early.sort_values(["game_id", "posteam", "play_id"])
    grp = early.groupby(["game_id", "posteam"])["epa"]
    early = early.assign(cum_epa=grp.cumsum(), cum_n=grp.cumcount() + 1)
    fd = fd.sort_values("play_id")
    early = early.sort_values("play_id")
    fd = pd.merge_asof(fd, early[["game_id", "posteam", "play_id", "cum_epa", "cum_n"]],
                       on="play_id", by=["game_id", "posteam"], allow_exact_matches=False)
    fd["form_plays"] = fd["cum_n"].fillna(0).astype(int)
    # Shrink toward zero when few plays have been run (10 pseudo-plays of average EPA).
    fd["form_epa"] = (fd["cum_epa"].fillna(0.0) / (fd["form_plays"] + 10.0)).astype(float)

    fd["minutes_left"] = fd["game_seconds_remaining"] / 60.0
    fd["kick_type"] = np.where(fd["yardline_100"] <= 40, "field_goal", "punt")
    drop = ["posteam_type", "spread_line_pbp", "result", "cum_epa", "cum_n"]
    return (fd.drop(columns=drop).sort_values(["game_id", "play_id"]).reset_index(drop=True))


def true_effect(df: pd.DataFrame, effect_scale: float = 1.0) -> np.ndarray:
    """The simulated effect of going for it, in win probability, for each row.

    Largest on 4th and 1, shrinking by 0.4 points of win probability per extra yard, with a
    bonus of one point between the opponent's 35 and 55.
    """
    yd = df["ydstogo"].to_numpy(float)
    yl = df["yardline_100"].to_numpy(float)
    return effect_scale * (0.020 - 0.004 * (yd - 1.0) + 0.010 * ((yl > 35) & (yl <= 55)))


def semi_synthetic(df: pd.DataFrame, seed: int = 5, effect_scale: float = 1.0,
                   hidden_strength: float = 0.0):
    """Keep real situations and real decisions; simulate the outcome. Returns (df, truth).

    The returned frame is `df` with `wpa` REPLACED by a simulated outcome (the real one is
    kept as `wpa_real`). The baseline is built so that situations where coaches go are
    situations where the kick is worth less, which makes the raw go-minus-kick gap badly
    wrong. `hidden_strength` > 0 adds a confounder `u` that is correlated with the real
    decision and is NOT returned in the frame: it plays the part of what the coach saw.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    yd = df["ydstogo"].to_numpy(float)
    wp = df["wp"].to_numpy(float)
    went = df["went"].to_numpy(int)

    tau = true_effect(df, effect_scale)
    yl = df["yardline_100"].to_numpy(float)
    base = (0.035 * (np.sqrt(np.minimum(yd, 16.0)) - 2.0) + 0.05 * (wp - 0.5)
            + 0.0005 * (yl - 40.0))
    leverage = 0.5 + 2.0 * wp * (1.0 - wp)
    # Kick outcomes: one heavy-tailed bump. Go outcomes: two bumps (converted or stopped),
    # like the real thing. Both noise terms have mean zero, so `tau` is the true mean effect.
    wobble = rng.standard_t(5, size=n) / np.sqrt(5.0 / 3.0)
    p_convert = 0.55
    converted = rng.uniform(size=n) < p_convert
    swing = np.where(converted, 0.055, -0.055 * p_convert / (1.0 - p_convert))
    noise_kick = 0.030 * leverage * wobble
    noise_go = leverage * (swing + 0.030 * wobble)

    # Hidden confounder: correlated with the real decision beyond what situation explains.
    u = 0.9 * (went - went.mean()) / went.std() + rng.normal(0, 1.0, size=n)
    u = (u - u.mean()) / u.std()
    gamma = 0.01 * hidden_strength

    y0 = base + gamma * u + noise_kick
    y1 = base + gamma * u + tau + noise_go
    out = df.copy()
    if "wpa" in out.columns:
        out["wpa_real"] = out["wpa"]
    out["wpa"] = np.where(went == 1, y1, y0)

    truth = {
        "tau": tau,
        "u": u,
        "ate": float(tau.mean()),
        "att": float(tau[went == 1].mean()),
        "atu": float(tau[went == 0].mean()),
        "naive": float(out["wpa"][went == 1].mean() - out["wpa"][went == 0].mean()),
        "cate_by_ydstogo": pd.Series(tau).groupby(yd).mean().to_dict(),
        "hidden_gamma": gamma,
        "hidden_gap": float(u[went == 1].mean() - u[went == 0].mean()),
        "effect_scale": effect_scale,
    }
    return out, truth


def simulate(seed: int = 5, seasons=range(2018, 2025), **kw):
    """Semi-synthetic fourth downs on all real decisions in `seasons`: (DataFrame, truth)."""
    return semi_synthetic(prepare(seasons), seed=seed, **kw)


def load(path: str | Path | None = None, seasons=range(2018, 2025)):
    """Return (fourth_downs, truth). With no path: the real nflverse data, truth=None
    (real outcomes have no answer key). With a path: your own CSV/Parquet shaped like SCHEMA."""
    if path is None:
        return prepare(seasons), None
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}. Expected: {list(SCHEMA)}.")
    return df, None

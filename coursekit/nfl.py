"""Real NFL play-by-play via nflreadpy (nflverse), cached as Parquet under data/nfl/."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[1] / "data" / "nfl"

_KEEP = [
    "game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "posteam_type",
    "home_coach", "away_coach", "qtr", "down", "ydstogo", "yardline_100", "score_differential",
    "game_seconds_remaining", "half_seconds_remaining", "play_type", "epa", "wp", "wpa", "vegas_wp",
    "spread_line", "total_line", "roof", "temp", "wind", "qb_dropback", "pass_attempt", "rush_attempt",
    "passer_player_id", "passer_player_name", "receiver_player_id", "receiver_player_name",
    "air_yards", "cpoe", "complete_pass", "yards_gained", "success", "penalty", "sack",
    "fourth_down_converted", "fourth_down_failed", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "result",
]


_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"


def _download(season: int, dest: Path) -> None:
    """Fetch one season from the nflverse release with a timeout; fall back to nflreadpy."""
    import io
    import urllib.request

    try:
        with urllib.request.urlopen(_URL.format(season=season), timeout=90) as resp:
            raw = pd.read_parquet(io.BytesIO(resp.read()))
        raw[[c for c in _KEEP if c in raw.columns]].to_parquet(dest, index=False)
    except Exception:
        import nflreadpy as nfl

        raw = nfl.load_pbp([season])
        raw.select([c for c in _KEEP if c in raw.columns]).write_parquet(dest)


def load_pbp(seasons) -> pd.DataFrame:
    """Play-by-play for the given seasons as pandas. Downloads once, then reads the cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in sorted(set(int(s) for s in seasons)):
        f = CACHE / f"pbp_{season}.parquet"
        if not f.exists():
            _download(season, f)
        frames.append(pd.read_parquet(f))
    pbp = pd.concat(frames, ignore_index=True)
    pbp["coach"] = np.where(pbp["posteam_type"] == "home", pbp["home_coach"], pbp["away_coach"])
    return pbp


def fourth_downs(seasons=range(2018, 2025)) -> pd.DataFrame:
    """One row per real fourth-down decision: go for it, punt, or kick a field goal.

    `went` is the treatment (1 = went for it). `wpa` and `epa` are outcomes. The rest are
    the game situation the coach saw before deciding.
    """
    pbp = load_pbp(seasons)
    d = pbp[(pbp["down"] == 4) & pbp["play_type"].isin(["pass", "run", "punt", "field_goal"])
            & (pbp["season_type"] == "REG")].copy()
    d = d.dropna(subset=["wp", "wpa", "epa", "ydstogo", "yardline_100", "score_differential",
                         "game_seconds_remaining"])
    d["decision"] = d["play_type"].map({"pass": "go", "run": "go", "punt": "punt",
                                        "field_goal": "field_goal"})
    d["went"] = (d["decision"] == "go").astype(int)
    d["converted"] = d["fourth_down_converted"].fillna(0).astype(int)
    cols = ["game_id", "play_id", "season", "week", "posteam", "defteam", "coach", "qtr", "ydstogo",
            "yardline_100", "score_differential", "game_seconds_remaining",
            "half_seconds_remaining", "wp", "vegas_wp", "spread_line", "roof", "temp", "wind",
            "decision", "went", "converted", "epa", "wpa"]
    return d[cols].reset_index(drop=True)


def qb_dropbacks(seasons=range(2021, 2025), min_dropbacks: int = 150) -> pd.DataFrame:
    """One row per regular-season dropback for quarterbacks with enough volume."""
    pbp = load_pbp(seasons)
    d = pbp[(pbp["qb_dropback"] == 1) & (pbp["season_type"] == "REG")
            & pbp["passer_player_id"].notna() & pbp["epa"].notna()].copy()
    n = d.groupby("passer_player_id")["epa"].transform("size")
    d = d[n >= min_dropbacks]
    cols = ["game_id", "play_id", "season", "week", "posteam", "defteam", "coach",
            "passer_player_id", "passer_player_name", "down", "ydstogo", "yardline_100",
            "score_differential", "air_yards", "cpoe", "complete_pass", "sack", "success", "epa", "wp"]
    return d[cols].reset_index(drop=True)

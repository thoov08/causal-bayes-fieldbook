"""Simulated PGA Tour round-level strokes-gained data with known player skill.

There is no free, redistributable strokes-gained feed, so this simulates one in the
shape of a round-level export (one row per player-round). If you have your own export
(for example from Data Golf), pass its path to `load_rounds` with the columns in
ROUND_SCHEMA and every notebook runs on it unchanged, minus the answer key.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SG = ["sg_ott", "sg_app", "sg_arg", "sg_putt"]
ROUND_SCHEMA = {
    "season": "int", "event_id": "int", "course": "course name", "round_num": "1-4",
    "player": "player name", "age": "age that season (float)",
    "tee_wave": "AM or PM tee time (rounds 1-2; randomly drawn, flips between rounds)",
    "sg_ott": "strokes gained off the tee", "sg_app": "strokes gained approach",
    "sg_arg": "strokes gained around the green", "sg_putt": "strokes gained putting",
    "sg_total": "sum of the four categories", "made_cut": "1 if the player made the cut",
}
# Optional column: distance_premium (course-level, z-scored: how much the course rewards length).


def simulate_rounds(n_players: int = 160, n_seasons: int = 3, events_per_season: int = 28,
                    n_courses: int = 20, field_size: int = 120, seed: int = 11):
    """Returns (rounds DataFrame, truth dict)."""
    rng = np.random.default_rng(seed)
    skill_sd = np.array([0.35, 0.45, 0.22, 0.28])
    noise_sd = np.array([0.80, 1.10, 0.70, 1.15])
    # Correlated category skills: ball-strikers tend to be good at both OTT and APP.
    corr = np.array([[1, .45, .05, -.05], [.45, 1, .20, .05], [.05, .20, 1, .25], [-.05, .05, .25, 1]])
    cov = corr * np.outer(skill_sd, skill_sd)
    skill = rng.multivariate_normal(np.zeros(4), cov, size=n_players)
    distance = 0.7 * skill[:, 0] / skill_sd[0] + np.sqrt(1 - 0.49) * rng.normal(size=n_players)
    age0 = rng.uniform(22, 44, size=n_players)
    players = [f"Player {i:03d}" for i in range(n_players)]
    start_prob = np.exp(0.6 * skill.sum(axis=1)); start_prob /= start_prob.sum()

    course_names = [f"Course {chr(65 + i)}" for i in range(n_courses)]
    distance_premium = rng.normal(size=n_courses)   # how much a course rewards length
    fit_coef, age_peak, age_curv = 0.12, 31.0, 0.0022

    rows, waves, event_id = [], [], 0
    for s in range(n_seasons):
        for _ in range(events_per_season):
            event_id += 1
            c = rng.integers(n_courses)
            field = rng.choice(n_players, size=field_size, replace=False, p=start_prob)
            age = age0[field] + s
            mu = skill[field].copy()
            mu[:, 0] += fit_coef * distance_premium[c] * distance[field]
            mu[:, 0] -= age_curv * 4 * (age - age_peak) ** 2 / 4      # distance fades with age
            mu[:, 3] -= age_curv * 0.5 * np.clip(age - 36, 0, None) ** 2
            am_first = rng.permutation(field_size) < field_size // 2
            wave_fx = rng.normal(0, 0.55, size=2)   # strokes the PM wave gains, rounds 1 and 2
            totals = np.zeros(field_size)
            made_cut = np.ones(field_size, dtype=bool)
            for r in (1, 2, 3, 4):
                playing = np.arange(field_size) if r <= 2 else np.flatnonzero(made_cut)
                sg = mu[playing] + rng.normal(0, noise_sd, size=(len(playing), 4))
                wave = np.full(len(playing), None, dtype=object)
                if r <= 2:
                    pm = ~am_first[playing] if r == 1 else am_first[playing]
                    wave = np.where(pm, "PM", "AM")
                    # weather hits approach play and putting
                    sg[:, 1] += 0.6 * wave_fx[r - 1] * (pm - 0.5)
                    sg[:, 3] += 0.4 * wave_fx[r - 1] * (pm - 0.5)
                    waves.append({"event_id": event_id, "round_num": r, "pm_advantage": wave_fx[r - 1]})
                sg -= sg.mean(axis=0)   # strokes gained is relative to the field that day
                totals[playing] += sg.sum(axis=1)
                for j, i in enumerate(playing):
                    rows.append((2022 + s, event_id, course_names[c], r, players[field[i]],
                                 round(age[i], 1), wave[j], *sg[j].round(2)))
                if r == 2:
                    made_cut = totals >= np.sort(totals)[::-1][64]
            cut_lookup = dict(zip(field, made_cut))
            for k in range(len(rows) - 1, -1, -1):
                if rows[k][1] != event_id:
                    break
                rows[k] = rows[k] + (int(cut_lookup[players.index(rows[k][4])]),)
    df = pd.DataFrame(rows, columns=["season", "event_id", "course", "round_num", "player", "age",
                                     "tee_wave", *SG, "made_cut"])
    df.insert(df.columns.get_loc("made_cut"), "sg_total", df[SG].sum(axis=1).round(2))
    df["distance_premium"] = df["course"].map(dict(zip(course_names, distance_premium.round(3))))
    truth = {
        "players": pd.DataFrame(skill, columns=[f"skill_{c[3:]}" for c in SG]).assign(
            player=players, distance=distance, age_2022=age0,
            skill_total=skill.sum(axis=1)).set_index("player"),
        "courses": pd.DataFrame({"course": course_names, "distance_premium": distance_premium}),
        "waves": pd.DataFrame(waves),
        "fit_coef": fit_coef, "skill_sd": dict(zip(SG, skill_sd)), "noise_sd": dict(zip(SG, noise_sd)),
        "wave_sd": 0.55,
        "age_peak": age_peak, "age_curvature_ott": age_curv, "putt_decline_after": 36.0,
        "putt_decline_curvature": age_curv * 0.5,
    }
    return df, truth


def load_rounds(path: str | Path | None = None, **sim_kwargs):
    """Return (rounds, truth). With a path: your own export and truth=None."""
    if path is None:
        return simulate_rounds(**sim_kwargs)
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in ROUND_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}. Expected: {list(ROUND_SCHEMA)}.")
    return df, None

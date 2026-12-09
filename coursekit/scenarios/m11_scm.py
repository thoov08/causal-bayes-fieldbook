"""Module 11 helpers: structural causal models with known individual counterfactuals.

Everything here is SIMULATED (the NFL numbers used in the notebook are real, but the SCM
wrapped around them is an assumption and is labelled as one).

- `response_types`, `simulate_response_scm`: a family of binary SCMs indexed by `hurt`. Every
  member has the same P(Y | X) and the same P(Y | do(X)). They differ in who responds, so
  they differ on every counterfactual.
- `gaussian_counterfactual`: the continuous version. The correlation of the noise across the
  two worlds is invisible to any experiment and decides the individual counterfactual.
- `simulate` / `load`: the Northwind accounts of `ck.saas`, with a `coupling` knob. At
  coupling=1 it IS `ck.saas.simulate_accounts`: one renewal noise per account, shared by both
  worlds, which makes onboarding monotone (it never causes churn). Below 1, a share of
  accounts draw fresh renewal noise in the onboarded world. Rung 1 and rung 2 do not change.
  Rung 3 does.
- `experiment`: a randomised trial of onboarding built from the same potential outcomes.
- `pc_inputs`, `pc_bounds`, `true_pc`: probabilities of causation, bounded and exact.
- `regret_scm`: counterfactual win probability for a fourth-down decision.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import saas

SCHEMA = saas.ACCOUNT_SCHEMA

# The renewal SCM the module works with (reduced form: adoption is folded into the arrow
# onboarded -> renewed). U nodes are exogenous noise. `u_renewed` is the node rung 3 is about.
RENEWAL_SCM_DAG = [
    ("segment", "usage_pre"),
    ("segment", "onboarded"),
    ("segment", "renewed"),
    ("usage_pre", "onboarded"),
    ("usage_pre", "renewed"),
    ("onboarded", "renewed"),
    ("u_onboarded", "onboarded"),
    ("u_renewed", "renewed"),
]
RENEWAL_SCM_LATENT = ["u_onboarded", "u_renewed"]


# ---------------------------------------------------------------- same rung 2, different rung 3
def response_types(p0: float, p1: float, hurt: float = 0.0) -> dict:
    """Shares of the four response types given P(Y=1|do(X=0))=p0, P(Y=1|do(X=1))=p1.

    `hurt` is the share of units with Y_0=1, Y_1=0. It is free: any value from
    max(0, p0 - p1) to min(p0, 1 - p1) gives the same two interventional distributions.
    Also returns PN, PS, PNS for a randomised X.
    """
    lo, hi = max(0.0, p0 - p1), min(p0, 1.0 - p1)
    hurt = float(np.clip(hurt, lo, hi))
    helped = p1 - p0 + hurt
    always = p0 - hurt
    never = 1.0 - p1 - hurt
    return {
        "helped": helped, "hurt": hurt, "always": always, "never": never,
        "hurt_min": lo, "hurt_max": hi,
        "pns": helped,
        "pn": helped / p1 if p1 > 0 else np.nan,           # P(Y_0=0 | X=1, Y=1)
        "ps": helped / (1.0 - p0) if p0 < 1 else np.nan,   # P(Y_1=1 | X=0, Y=0)
    }


def simulate_response_scm(p0: float, p1: float, hurt: float = 0.0, n: int = 20_000, seed: int = 0):
    """Draw units from the SCM with those response-type shares and a coin-flip X.

    Returns (DataFrame with x, y, and both potential outcomes; truth dict)."""
    rng = np.random.default_rng(seed)
    types = response_types(p0, p1, hurt)
    u = rng.uniform(size=n)   # exogenous noise: which response type the unit is
    cuts = np.cumsum([types["always"], types["helped"], types["hurt"]])
    kind = np.digitize(u, cuts)             # 0 always, 1 helped, 2 hurt, 3 never
    y0 = np.isin(kind, [0, 2]).astype(int)
    y1 = np.isin(kind, [0, 1]).astype(int)
    x = rng.binomial(1, 0.5, size=n)
    df = pd.DataFrame({"x": x, "y": np.where(x == 1, y1, y0), "y0": y0, "y1": y1,
                       "type": np.array(["always", "helped", "hurt", "never"])[kind]})
    return df, types


def gaussian_counterfactual(tau: float, rho: float, y_obs: float):
    """Y_x = tau * x + N_x with (N_0, N_1) standard normal, correlation rho.

    A unit is observed with X=0 and Y=y_obs. Returns the mean and sd of its Y_1.
    rho=1 is the usual additive-noise SCM. No experiment can estimate rho."""
    return tau + rho * y_obs, float(np.sqrt(max(1.0 - rho ** 2, 0.0)))


# ---------------------------------------------------------------- Northwind with a coupling knob
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n: int = 4000, seed: int = 7, coupling: float = 1.0, effect_scale: float = 1.0):
    """Northwind accounts with known potential outcomes. Returns (DataFrame, truth).

    coupling=1.0 reproduces `ck.saas.simulate_accounts` exactly. With coupling < 1, a random
    share (1 - coupling) of accounts get an independent renewal draw in the onboarded world,
    with the same probability as before. Every observable distribution, and every
    interventional one, is unchanged in expectation. Individual counterfactuals change:
    some accounts would now renew without onboarding and churn with it.
    """
    df, truth = saas.simulate_accounts(n=n, seed=seed, effect_scale=effect_scale)
    latent = truth["latent"].copy()
    seg = df["segment"].cat.codes.to_numpy()
    usage = df["usage_pre"].to_numpy(float)
    # Mirrors the renewal mechanism in coursekit/saas.py.
    direct = effect_scale * np.clip(np.array([0.60, 0.35, 0.15])[seg] - 0.15 * usage, 0, None)
    base = (0.6 + 0.9 * usage + 0.5 * latent["champion"].to_numpy()
            - 0.7 * latent["product_pain"].to_numpy() + 0.3 * (seg - 1.0))
    p_renew_0 = _sigmoid(base + 0.9 * latent["adopted_0"].to_numpy())
    p_renew_1 = _sigmoid(base + direct + 0.9 * latent["adopted_1"].to_numpy())

    df = df.copy()
    if coupling < 1.0:
        rng = np.random.default_rng(seed + 1000)
        fresh = rng.uniform(size=n) > coupling
        y1 = np.where(fresh, (rng.uniform(size=n) < p_renew_1).astype(int),
                      latent["renewed_1"].to_numpy())
        latent["renewed_1"] = y1
        t = df["onboarded"].to_numpy()
        df["renewed"] = np.where(t == 1, y1, latent["renewed_0"].to_numpy())
    latent["p_renew_0"], latent["p_renew_1"] = p_renew_0, p_renew_1

    y0, y1, t = latent["renewed_0"].to_numpy(), latent["renewed_1"].to_numpy(), df["onboarded"].to_numpy()
    truth = dict(truth)
    truth.update({
        "latent": latent, "coupling": coupling,
        "ate_renewed": float((y1 - y0).mean()),
        "att_renewed": float((y1 - y0)[t == 1].mean()),
        "naive_renewed": float(df["renewed"][t == 1].mean() - df["renewed"][t == 0].mean()),
        "share_helped": float(((y1 == 1) & (y0 == 0)).mean()),
        "share_hurt": float(((y1 == 0) & (y0 == 1)).mean()),
    })
    truth.update(true_pc(df, truth))
    return df, truth


def load(path: str | Path | None = None, **sim_kwargs):
    """(accounts, truth). No path: simulated, with truth. A path: your own extract shaped like
    `ck.saas.ACCOUNT_SCHEMA`, truth=None."""
    if path is None:
        return simulate(**sim_kwargs)
    return saas.load_accounts(path)


def true_pc(df: pd.DataFrame, truth: dict) -> dict:
    """Exact probabilities of causation from the simulator's potential outcomes."""
    lat = truth["latent"]
    y0, y1 = lat["renewed_0"].to_numpy(), lat["renewed_1"].to_numpy()
    t, y = df["onboarded"].to_numpy(), df["renewed"].to_numpy()
    return {
        "pns": float(((y1 == 1) & (y0 == 0)).mean()),
        "pn": float((y0[(t == 1) & (y == 1)] == 0).mean()),   # onboarded and renewed: needed it?
        "ps": float((y1[(t == 0) & (y == 0)] == 1).mean()),   # not onboarded and churned: enough?
    }


def experiment(df: pd.DataFrame, truth: dict, seed: int = 11, p_treat: float = 0.5) -> pd.DataFrame:
    """A randomised trial on the same accounts: onboarding by coin flip, renewal from the
    account's own potential outcome. Simulated, like everything else about Northwind."""
    rng = np.random.default_rng(seed)
    t = rng.binomial(1, p_treat, size=len(df))
    lat = truth["latent"]
    y = np.where(t == 1, lat["renewed_1"].to_numpy(), lat["renewed_0"].to_numpy())
    return pd.DataFrame({"account_id": df["account_id"].to_numpy(), "onboarded": t, "renewed": y})


def pc_inputs(observational: pd.DataFrame, p_y1: float, p_y0: float,
              treatment: str = "onboarded", outcome: str = "renewed") -> dict:
    """The six numbers the bounds need: P(y_1), P(y_0) from an experiment (or a valid
    adjustment), and the four observational joint probabilities P(x, y)."""
    t, y = observational[treatment].to_numpy(), observational[outcome].to_numpy()
    return {"p_y1": float(p_y1), "p_y0": float(p_y0),
            "p_x1_y1": float(((t == 1) & (y == 1)).mean()), "p_x1_y0": float(((t == 1) & (y == 0)).mean()),
            "p_x0_y1": float(((t == 0) & (y == 1)).mean()), "p_x0_y0": float(((t == 0) & (y == 0)).mean())}


def pc_bounds(p_y1, p_y0, p_x1_y1, p_x1_y0, p_x0_y1, p_x0_y0) -> dict:
    """Tian-Pearl bounds on PNS, PN, PS from experimental plus observational data, and the
    point values that hold if the treatment is monotone (never flips a 1 to a 0)."""
    p_y = p_x1_y1 + p_x0_y1
    pns = (max(0.0, p_y1 - p_y0, p_y - p_y0, p_y1 - p_y),
           min(p_y1, 1.0 - p_y0, p_x1_y1 + p_x0_y0, p_y1 - p_y0 + p_x1_y0 + p_x0_y1))
    pn = (max(0.0, (p_y - p_y0) / p_x1_y1), min(1.0, ((1.0 - p_y0) - p_x0_y0) / p_x1_y1))
    ps = (max(0.0, (p_y1 - p_y) / p_x0_y0), min(1.0, (p_y1 - p_x1_y1) / p_x0_y0))
    return {
        "pns": pns, "pn": pn, "ps": ps,
        "pns_monotone": p_y1 - p_y0,
        "pn_monotone": (p_y - p_y0) / p_x1_y1,
        "ps_monotone": (p_y1 - p_y) / p_x0_y0,
    }


# ---------------------------------------------------------------- fourth-down regret
def regret_scm(p_convert, wp_convert, wp_fail, wp_punt, coupling: float = 1.0,
               n: int = 200_000, seed: int = 0) -> dict:
    """Counterfactual for "they punted and lost; would they have won had they gone for it?"

    The SCM (an assumption, stated in the notebook):
        converted := 1[u_play < p_convert]
        wp_after  := wp_punt if punt, wp_convert if go and converted, wp_fail otherwise
        won       := 1[u_game < wp_after]
    `u_game` is the rest-of-game luck. coupling=1 shares it across the punt world and the go
    world. coupling=0 redraws it. Runs abduction, action, prediction by Monte Carlo.
    """
    rng = np.random.default_rng(seed)
    u_play = rng.uniform(size=n)
    u_game = rng.uniform(size=n)
    # Abduction: keep the noise draws consistent with the facts (punted, lost).
    keep = u_game >= wp_punt
    u_play, u_game = u_play[keep], u_game[keep]
    # A share of worlds get fresh rest-of-game luck in the counterfactual.
    fresh = rng.uniform(size=keep.sum()) > coupling
    u_game_cf = np.where(fresh, rng.uniform(size=keep.sum()), u_game)
    # Action and prediction: set decision = go, push the noise through.
    converted = u_play < p_convert
    won_cf = u_game_cf < np.where(converted, wp_convert, wp_fail)
    shared = (p_convert * max(0.0, wp_convert - wp_punt) + (1 - p_convert) * max(0.0, wp_fail - wp_punt)) / (1 - wp_punt)
    independent = p_convert * wp_convert + (1 - p_convert) * wp_fail
    return {
        "p_win_counterfactual": float(won_cf.mean()),
        "analytic": float(coupling * shared + (1 - coupling) * independent),
        "p_win_go_ex_ante": float(independent),
        "ex_ante_regret": float(independent - wp_punt),
    }

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="05 · Fourth down")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import statsmodels.formula.api as smf
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict

    import coursekit as ck
    from coursekit.scenarios import m05_fourth_down as m05
    return HistGradientBoostingClassifier, ck, cross_val_predict, m05, mo, np, pd, plt, pm, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 5 · Fourth down: a causal question on real data

    **Case:** every regular-season fourth-down decision from 2018 to 2024 (real nflverse
    play-by-play). Does going for it add win probability compared with kicking, in which
    situations, and for which coaches?
    **Time:** about 2 hours. **You need:** Modules 1 to 4 (DAGs, the backdoor criterion,
    Bayesian g-computation).

    By the end you can:

    1. Write a causal query on real data precisely enough that someone could disagree with it:
       treatment contrast, outcome, population, estimand.
    2. Draw the DAG including what the coach saw and you did not, and say which backdoor
       paths stay open.
    3. Find the region of common support and restrict the estimand to it.
    4. Validate an estimator on a semi-synthetic copy of the real data before trusting it on
       the real outcome.
    5. Report ATT and ATU separately, and say which one a claim needs.
    6. Stress the result with a negative control, a placebo and a sensitivity analysis.

    Modules 1 to 4 ran on simulated accounts, so every estimate could be checked against the
    truth. Real data has no answer key. This module is about the discipline that replaces it.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m05")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Query: what exactly is being compared?

    "Coaches are too conservative on fourth down" is a rung-2 claim. It says that if coaches
    intervened on their own decision and went for it more, they would win more. The data is
    rung 1: what happened after the decisions coaches chose to make.

    Pin the query down before touching a model.

    | Piece | Choice | Why it needs saying |
    |---|---|---|
    | Unit | one fourth-down decision | not a drive, not a game |
    | Treatment $A=1$ | run or pass on fourth down | includes fake punts and botched snaps, which the play-by-play cannot tell apart from planned attempts |
    | Control $A=0$ | the kick this coach would otherwise choose here: punt or field goal | two different actions share one label; field position decides which |
    | Outcome $Y$ | `wpa`: win probability after the play minus before, for the offence | produced by a model (nflfastR), not observed. Section 8 returns to this |
    | Population | situations where both actions are live options | defined from the data in section 3 |

    Three estimands, all in points of win probability per decision:

    $$\text{ATE}=E[Y_1-Y_0],\qquad \text{ATT}=E[Y_1-Y_0\mid A=1],\qquad \text{ATU}=E[Y_1-Y_0\mid A=0]$$

    ATT asks whether the attempts coaches made were good ones. ATU asks whether the kicks they
    made should have been attempts. Keep those apart; section 7 shows why.
    """)
    return


@app.cell
def _(m05):
    SEASONS = range(2018, 2025)
    fourth = m05.prepare(SEASONS)
    fourth[["season", "posteam", "coach", "ydstogo", "yardline_100", "score_differential",
            "minutes_left", "wp", "posteam_spread", "decision", "went", "converted", "wpa"]].head(8)
    return SEASONS, fourth


@app.cell
def _(fourth, mo):
    raw_gap = fourth.loc[fourth.went == 1, "wpa"].mean() - fourth.loc[fourth.went == 0, "wpa"].mean()
    mo.hstack([
        mo.stat(f"{len(fourth):,}", label="Fourth-down decisions", caption="Real data, 2018 to 2024"),
        mo.stat(f"{fourth.went.mean():.1%}", label="Went for it"),
        mo.stat(f"{100 * raw_gap:+.2f} pts", label="Rung 1: mean WPA, go minus kick",
                caption="All situations pooled. Not an effect."),
    ], justify="start", gap=2)
    return


@app.cell
def _(fourth, mo):
    decision_table = (fourth.groupby("decision")
                      .agg(decisions=("wpa", "size"), mean_ydstogo=("ydstogo", "mean"),
                           mean_wp_before=("wp", "mean"), mean_wpa=("wpa", "mean"), sd_wpa=("wpa", "std"))
                      .round(3))
    mo.vstack([
        decision_table,
        mo.md("Attempts happen on shorter distances and when the offence is already losing "
              "(mean win probability before the play is far lower). The three groups are different "
              "situations, so their mean outcomes are not comparable."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Model: the DAG, with what the coach saw

    The play-by-play records the **situation**: distance, field position, score, clock, and
    the pre-snap win probability built from them. The betting line gives a decent proxy for
    **team strength**. Roof type is a crude stand-in for **weather**.

    The coach also acts on things with no column:

    - **short-yardage package**: does this offence have a quarterback sneak that works, a
      healthy line, a play it trusts?
    - **matchup and game plan**: how this offence is doing against this defence today.
    - **coach aggressiveness**: a disposition, and also a roster-building philosophy.

    Dashed nodes are latent. `form_epa` (how the offence has played so far in this game) is
    an observed symptom of the latent matchup node. It gets used in section 8.
    """)
    return


@app.cell
def _(ck, m05):
    ck.dags.draw(m05.FOURTH_DOWN_DAG, latent=m05.FOURTH_DOWN_LATENT, treatment="went", outcome="wpa",
                 adjusted=["situation", "team_strength", "weather"], figsize=(10, 5))
    return


@app.cell
def _(ck, m05, mo, pd):
    def identification_table():
        observed = ["situation", "team_strength", "weather"]
        rows = []
        for label, extra in [("Observed only: situation, team strength, weather", []),
                             ("+ short-yardage package", ["short_yardage_package"]),
                             ("+ matchup and game plan", ["matchup_and_game_plan"]),
                             ("+ both latents", ["short_yardage_package", "matchup_and_game_plan"])]:
            rows.append({"adjustment set": label,
                         "satisfies backdoor criterion": ck.dags.is_valid_backdoor_set(
                             m05.FOURTH_DOWN_DAG, "went", "wpa", observed + extra)})
        return pd.DataFrame(rows)

    open_paths = [" ← ".join(p[:2]) + " → " + " → ".join(p[2:])
                  for p in ck.dags.backdoor_paths(m05.FOURTH_DOWN_DAG, "went", "wpa")
                  if not {"situation", "team_strength", "weather"} & set(p)]
    mo.vstack([
        mo.md("### Identify\nCheck the backdoor criterion mechanically, as in Module 1."),
        identification_table(),
        mo.md("Backdoor paths that the observed set leaves open:\n\n" + "\n".join(f"- `{p}`" for p in open_paths)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The honest reading: **with the columns available, the effect is not identified.** Two or
    three backdoor paths run through latent nodes. What follows is an estimate under the
    assumption that those paths are weak once the situation is held fixed, and then an attempt
    to find out how weak they would need to be.

    Where the argument is strongest and weakest:

    | Assumption | Status |
    |---|---|
    | Situation and team strength are measured well | Good. The situation is the best-measured confounder in sports |
    | No hidden cause of both the decision and WPA | **Weak.** Coaches go when they like their play. That raises the chance of converting |
    | The direction of that bias | Known: it flatters going for it |
    | Which estimand it hits | Mostly ATU. Section 9 works this out |
    | Positivity: both actions occur in every situation | False in general. Fixable by restricting the population. Next section |
    | Consistency: "kick" is one well-defined action | Tolerable. It means "the kick the coach would pick", so the estimate cannot rank punts against field goals |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Overlap: where does a comparison exist at all?

    Nobody goes for it on 4th and 18 from their own 10. A model will still produce a number for
    that situation. The number is extrapolation from 4th and 2 at midfield, and no diagnostic
    will flag it. **Positivity** requires $0 < P(A=1\mid X=x) < 1$ for every $x$ you average
    over. Where it fails, the fix is to change the question, not the model.

    Move the sliders and watch the counts. Find a window with fewer than 20 attempts.
    """)
    return


@app.cell
def _(mo):
    overlap_distance = mo.ui.range_slider(1, 20, 1, value=[1, 3], label="Yards to go", show_value=True)
    overlap_field = mo.ui.range_slider(1, 99, 1, value=[30, 60], label="Yards from opponent's end zone",
                                       show_value=True)
    mo.hstack([overlap_distance, overlap_field], justify="start", gap=2)
    return overlap_distance, overlap_field


@app.cell
def _(fourth, mo, np, overlap_distance, overlap_field, pd, plt):
    def overlap_view(d_lo, d_hi, f_lo, f_hi):
        inside = fourth[fourth.ydstogo.between(d_lo, d_hi) & fourth.yardline_100.between(f_lo, f_hi)]
        n_go, n_kick = int(inside.went.sum()), int((1 - inside.went).sum())
        grid = fourth.assign(yd=fourth.ydstogo.clip(upper=20).astype(int),
                             field=pd.cut(fourth.yardline_100, np.arange(0, 101, 10), labels=False))
        share = grid.pivot_table(index="yd", columns="field", values="went", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        im = ax.imshow(share.to_numpy(), origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1,
                       extent=[0, 100, 0.5, 20.5])
        ax.add_patch(plt.Rectangle((f_lo - 0.5, d_lo - 0.5), f_hi - f_lo + 1, d_hi - d_lo + 1,
                                   fill=False, ec="#d9822b", lw=2))
        ax.set_xlabel("Yards from opponent's end zone (0 = goal line)")
        ax.set_ylabel("Yards to go (20 = 20 or more)")
        ax.set_title("Share of decisions that were attempts", loc="left", fontsize=10)
        fig.colorbar(im, ax=ax, label="P(go)")
        fig.tight_layout()
        verdict = ("Both actions are common here. A comparison is possible." if min(n_go, n_kick) >= 100 else
                   "One action is rare here. Any effect estimate for this window is mostly model.")
        stats = mo.hstack([
            mo.stat(f"{n_go:,}", label="Went for it"),
            mo.stat(f"{n_kick:,}", label="Kicked"),
            mo.stat(f"{n_go / max(n_go + n_kick, 1):.0%}", label="Share that went"),
        ], justify="start", gap=2)
        return mo.vstack([stats, fig, mo.md(verdict)])

    overlap_view(*overlap_distance.value, *overlap_field.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Distance and field position are two of several inputs. Late and trailing by two scores,
    everybody goes. Up three scores, nobody does. To handle all inputs together, estimate the
    **propensity score** $e(x)=P(A=1\mid X=x)$ and keep the decisions where it is away from 0
    and 1.

    Two restrictions come first, and both are judgment calls you should state:

    - pre-snap win probability between 5% and 95% (outside that range the decision is forced
      or irrelevant, and WPA is close to zero by construction);
    - 10 yards to go or fewer.

    The propensity model is gradient boosting with 5-fold cross-fitting, so no decision is
    scored by a model that saw it. It is used only to define the population. The effect
    estimate does not use it.
    """)
    return


@app.cell
def _(HistGradientBoostingClassifier, cross_val_predict, fourth):
    PROPENSITY_FEATURES = ["ydstogo", "yardline_100", "score_differential", "minutes_left",
                           "half_seconds_remaining", "wp", "posteam_spread"]
    pool = fourth[fourth.wp.between(0.05, 0.95) & (fourth.ydstogo <= 10)].reset_index(drop=True)
    pool["propensity"] = cross_val_predict(
        HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.08, random_state=0),
        pool[PROPENSITY_FEATURES], pool["went"], cv=5, method="predict_proba")[:, 1]
    return (pool,)


@app.cell
def _(mo):
    trim = mo.ui.slider(0.02, 0.30, 0.01, value=0.10, show_value=True,
                        label="Keep decisions with propensity between this and one minus this")
    trim
    return (trim,)


@app.cell
def _(mo, np, plt, pool, trim):
    def trim_view(cut):
        kept = pool[pool.propensity.between(cut, 1 - cut)]
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        bins = np.linspace(0, 1, 41)
        ax.hist(pool.loc[pool.went == 0, "propensity"], bins=bins, color="#667085", alpha=0.75, label="kicked")
        ax.hist(pool.loc[pool.went == 1, "propensity"], bins=bins, color="#2f6fde", alpha=0.75, label="went")
        ax.axvspan(cut, 1 - cut, color="#d9822b", alpha=0.12)
        ax.set_yscale("log")
        ax.set_xlabel("Estimated propensity to go")
        ax.set_ylabel("Decisions (log scale)")
        ax.legend(frameon=False)
        fig.tight_layout()
        stats = mo.hstack([
            mo.stat(f"{len(kept):,}", label="Decisions kept", caption=f"of {len(pool):,} in the pool"),
            mo.stat(f"{int(kept.went.sum()):,}", label="Attempts kept",
                    caption=f"of {int(pool.went.sum()):,}"),
            mo.stat(f"{kept.went.mean():.0%}", label="Share that went, inside the band"),
        ], justify="start", gap=2)
        return mo.vstack([stats, fig])

    trim_view(trim.value)
    return


@app.cell
def _(mo, pd, pool):
    TRIM = 0.10
    support = pool[pool.propensity.between(TRIM, 1 - TRIM)].reset_index(drop=True)

    def support_profile():
        cells = pool.assign(kept=pool.propensity.between(TRIM, 1 - TRIM),
                            distance=pool.ydstogo.clip(upper=8).astype(int),
                            field=pd.cut(pool.yardline_100, [0, 20, 35, 45, 55, 99],
                                         labels=["1-20", "21-35", "36-45", "46-55", "56-99"]))
        return cells.pivot_table(index="distance", columns="field", values="kept", aggfunc="mean",
                                 observed=True).round(2)

    mo.vstack([
        mo.md(f"""
    The rest of the module fixes the band at **{TRIM:.2f} to {1 - TRIM:.2f}**. That keeps
    **{len(support):,}** decisions, of which **{int(support.went.sum()):,}** were attempts
    ({support.went.mean():.0%}). The table shows the share of each situation that survives
    (distance 8 means 8 to 10).
    """),
        support_profile(),
        mo.md("""
    Read the table as the definition of the population. It is mostly 4th and 1 to 3 over most of
    the field, plus 4th and 4 to 7 in the dead zone around the opponent's 40, where a punt gains
    little and a field goal is long. Positivity fails in both directions. Deep in your own half
    past 4th and 1, almost nobody goes. On 4th and 1 around the opponent's 40, almost everybody
    goes, so most of those decisions drop out too: there are too few kicks to compare with.

    **Every estimate below is about these decisions and no others.** Nothing here says anything
    about 4th and 8 from your own 25. The slider above shows the trade: a tighter band gives a
    cleaner comparison about fewer decisions.
    """),
    ])
    return TRIM, support


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Estimate: Bayesian g-computation

    G-computation, as in Module 4: model $E[Y\mid A, X]$, predict every decision under
    $A=1$ and under $A=0$, average the difference over the rows the estimand names.

    The outcome model, with WPA in points of win probability (WPA × 100):

    $$
    \begin{aligned}
    y_i &\sim \text{Normal}(\mu_i,\ \sigma_i)\\
    \mu_i &= \alpha + \alpha^{\text{dist}}_{d[i]} + \alpha^{\text{zone}}_{z[i]} + x_i^\top\beta + A_i\,\tau_i\\
    \tau_i &= \bar\tau + \tau^{\text{dist}}_{d[i]} + \tau^{\text{zone}}_{z[i]} + \tau^{\text{coach}}_{c[i]} + m_i^\top\delta\\
    \log\sigma_i &= s_{A_i} + s^{\text{lev}}\,\ell_i + s^{\text{late}}\,t_i
    \end{aligned}
    $$

    - The effect $\tau_i$ varies by distance bin, field zone and coach, each partially pooled
      (non-centred, sum-to-zero for the bins). That is the "flexible" part, placed where the
      question is.
    - $m_i$ holds three continuous effect modifiers: **leverage** $4\,wp(1-wp)$, how late it is,
      and yards to go (so the effect can change within a distance bin). A play in a tied fourth
      quarter moves win probability more than the same play up 17.
    - The noise scale differs by arm and grows with leverage. Attempts are far more variable
      than kicks.

    One trap worth knowing. A model with unequal variances weights low-variance rows more. If
    the effect also varies with whatever drives the variance, and you model the effect as
    constant, the estimate is a precision-weighted average and not the ATT. Leaving leverage
    out of $\tau_i$ here moves the ATT by about 0.4 points. The modifiers are there to stop that.
    """)
    return


@app.cell
def _(np, pd, pm, smf):
    DIST_LABELS = ["1", "2", "3", "4", "5", "6-7", "8-10"]
    ZONE_LABELS = ["1-20", "21-35", "36-45", "46-55", "56-99"]
    FEATURE_NAMES = ["wp", "wp_squared", "minutes", "score", "spread", "yardline", "late_leverage", "outdoors"]
    MODIFIER_NAMES = ["leverage", "late", "distance"]
    POSTERIOR_VARS = ["baseline", "beta", "baseline_dist", "baseline_zone", "tau_mean", "sd_tau_dist",
                      "sd_tau_zone", "sd_tau_coach", "z_tau_dist", "z_tau_zone", "z_tau_coach", "tau_dist",
                      "tau_zone", "tau_coach", "tau_modifier", "log_sigma", "sigma_leverage", "sigma_late"]

    def design_matrices(df):
        """Numeric inputs for the outcome model. Everything is pre-snap."""
        wp = df["wp"].to_numpy(float)
        late = 1.0 - df["minutes_left"].to_numpy(float) / 60.0
        leverage = 4.0 * wp * (1.0 - wp)
        distance = (df["ydstogo"].to_numpy(float) - 3.0) / 3.0
        features = np.column_stack([
            wp - 0.5, 4.0 * (wp - 0.5) ** 2, -late, df["score_differential"].to_numpy(float) / 10.0,
            df["posteam_spread"].to_numpy(float) / 7.0, (df["yardline_100"].to_numpy(float) - 40.0) / 25.0,
            leverage * late, (df["roof"].to_numpy() == "outdoors").astype(float)])
        modifiers = np.column_stack([leverage, late, distance])
        coaches, coach_idx = np.unique(df["coach"].to_numpy().astype(str), return_inverse=True)
        return {
            "dist_idx": np.digitize(df["ydstogo"].to_numpy(), [2, 3, 4, 5, 6, 8]),
            "zone_idx": np.digitize(df["yardline_100"].to_numpy(), [21, 36, 46, 56]),
            "coach_idx": coach_idx, "coaches": coaches,
            "features": features - features.mean(axis=0), "modifiers": modifiers - modifiers.mean(axis=0),
            "log_leverage": np.log(0.5 + leverage / 2.0), "late": late - late.mean(),
        }

    def build_outcome_model(df, y_points):
        """The g-computation outcome model. `y_points` is the outcome in points of win probability."""
        dm = design_matrices(df)
        coords = {"coach": dm["coaches"], "dist": DIST_LABELS, "zone": ZONE_LABELS,
                  "feature": FEATURE_NAMES, "modifier": MODIFIER_NAMES, "arm": ["kick", "go"]}
        with pm.Model(coords=coords) as model:
            went = pm.Data("went", df["went"].to_numpy(int))
            baseline = pm.Normal("baseline", 0, 2)
            beta = pm.Normal("beta", 0, 2, dims="feature")
            baseline_dist = pm.ZeroSumNormal("baseline_dist", sigma=2, dims="dist")
            baseline_zone = pm.ZeroSumNormal("baseline_zone", sigma=2, dims="zone")

            tau_mean = pm.Normal("tau_mean", 0, 3)
            sd_tau_dist = pm.HalfNormal("sd_tau_dist", 2)
            sd_tau_zone = pm.HalfNormal("sd_tau_zone", 2)
            sd_tau_coach = pm.HalfNormal("sd_tau_coach", 1)
            tau_dist = pm.Deterministic(
                "tau_dist", sd_tau_dist * pm.ZeroSumNormal("z_tau_dist", sigma=1, dims="dist"), dims="dist")
            tau_zone = pm.Deterministic(
                "tau_zone", sd_tau_zone * pm.ZeroSumNormal("z_tau_zone", sigma=1, dims="zone"), dims="zone")
            tau_coach = pm.Deterministic(
                "tau_coach", sd_tau_coach * pm.Normal("z_tau_coach", 0, 1, dims="coach"), dims="coach")
            tau_modifier = pm.Normal("tau_modifier", 0, 2, dims="modifier")
            tau = (tau_mean + tau_dist[dm["dist_idx"]] + tau_zone[dm["zone_idx"]]
                   + tau_coach[dm["coach_idx"]] + pm.math.dot(dm["modifiers"], tau_modifier))

            mu = pm.Deterministic("mu", baseline + baseline_dist[dm["dist_idx"]] + baseline_zone[dm["zone_idx"]]
                                  + pm.math.dot(dm["features"], beta) + went * tau)
            log_sigma = pm.Normal("log_sigma", 1.5, 1, dims="arm")
            sigma_leverage = pm.Normal("sigma_leverage", 1, 1)
            sigma_late = pm.Normal("sigma_late", 0, 1)
            sigma = pm.math.exp(log_sigma[went] + sigma_leverage * dm["log_leverage"] + sigma_late * dm["late"])
            pm.Normal("wpa", mu=mu, sigma=sigma, observed=y_points)
        return model

    def fit_gcomp(df, y_points, seed=5):
        """Prior predictive, fit, posterior predictive, then predict every row under go and under kick.

        Returns a dict. `tau` has one row per (thinned) posterior draw and one column per decision:
        the difference in expected WPA, in points, between going and kicking.
        """
        observed_went = df["went"].to_numpy(int)
        model = build_outcome_model(df, y_points)
        with model:
            prior = pm.sample_prior_predictive(200, random_seed=seed)
            # `mu` has one value per decision; keep it out of the trace and compute it on demand.
            idata = pm.sample(random_seed=seed, target_accept=0.95, progressbar=False, var_names=POSTERIOR_VARS)
            thinned = idata.isel(draw=slice(None, None, 4))
            ppc = pm.sample_posterior_predictive(thinned, var_names=["wpa"], random_seed=seed, progressbar=False)
            pm.set_data({"went": np.ones_like(observed_went)})
            mu_go = pm.sample_posterior_predictive(thinned, var_names=["mu"], predictions=True,
                                                   random_seed=seed, progressbar=False)
            pm.set_data({"went": np.zeros_like(observed_went)})
            mu_kick = pm.sample_posterior_predictive(thinned, var_names=["mu"], predictions=True,
                                                     random_seed=seed, progressbar=False)
            pm.set_data({"went": observed_went})
        tau = (mu_go["predictions"]["mu"] - mu_kick["predictions"]["mu"]).to_numpy().reshape(-1, len(df))
        return {
            "model": model, "idata": idata, "tau": tau, "went": observed_went == 1,
            "prior_wpa": prior["prior_predictive"]["wpa"].to_numpy().reshape(-1, len(df)),
            "ppc_wpa": ppc["posterior_predictive"]["wpa"].to_numpy().reshape(-1, len(df)),
        }

    def summarize_effects(fit):
        """Posterior draws of ATT, ATU and ATE from the row-level effects."""
        return {"ATT": fit["tau"][:, fit["went"]].mean(axis=1),
                "ATU": fit["tau"][:, ~fit["went"]].mean(axis=1),
                "ATE": fit["tau"].mean(axis=1)}

    # A fast frequentist version of the same idea, for the exercises and the refutation checks.
    OLS_CONTROLS = ("C(dist_bin) + C(zone_bin) + ydstogo + wp + I(wp**2) + minutes_left"
                    " + score_differential + posteam_spread + yardline_100")

    def add_bins(df):
        return df.assign(
            dist_bin=pd.cut(df["ydstogo"], [0, 1, 2, 3, 4, 5, 7, 10], labels=DIST_LABELS).astype(str),
            zone_bin=pd.cut(df["yardline_100"], [0, 20, 35, 45, 55, 99], labels=ZONE_LABELS).astype(str))

    def gcomp_ols(df, outcome="wpa", extra=""):
        """G-computation with OLS: effect varies by distance bin and field zone. Returns win-probability units."""
        binned = add_bins(df)
        ols_fit = smf.ols(f"{outcome} ~ went * (C(dist_bin) + C(zone_bin) + ydstogo) + {OLS_CONTROLS}{extra}",
                          data=binned).fit()
        tau = (ols_fit.predict(binned.assign(went=1)) - ols_fit.predict(binned.assign(went=0))).to_numpy()
        is_go = binned["went"].to_numpy() == 1
        return {"att": float(tau[is_go].mean()), "atu": float(tau[~is_go].mean()), "ate": float(tau.mean()),
                "tau": tau}

    return (
        DIST_LABELS,
        OLS_CONTROLS,
        ZONE_LABELS,
        add_bins,
        design_matrices,
        fit_gcomp,
        gcomp_ols,
        summarize_effects,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Before the real outcome: does the estimator work here?

    On simulated accounts you could compare with the truth. Here you cannot, so build the next
    best thing: a **semi-synthetic** dataset.

    - Keep every real row: the real situations, the real coaches, the real go/kick decisions,
      with all their real correlations.
    - Throw away the real outcome. Simulate a new one from a formula you control, with a known
      effect of going for it.
    - Run the exact pipeline. If it cannot recover an effect you planted, it has no business
      estimating one you do not know.

    The simulated effect is 2.0 points on 4th and 1, falls by 0.4 points per extra yard, and
    gets a 1.0 point bonus between the opponent's 35 and 55. The simulated baseline makes short
    distances worth less regardless of the decision, so the raw gap is biased. Attempt outcomes
    are simulated with two bumps (converted or stopped), because the real ones look like that.
    See `coursekit/scenarios/m05_fourth_down.py`. **This outcome is simulated. The rows are real.**
    """)
    return


@app.cell
def _(m05, mo, support):
    semi, semi_truth = m05.semi_synthetic(support, seed=1)
    mo.hstack([
        mo.stat(f"{100 * semi_truth['naive']:+.2f} pts", label="Raw gap, go minus kick",
                caption="Semi-synthetic outcome"),
        mo.stat(f"{100 * semi_truth['att']:+.2f} pts", label="True ATT", caption="Known: we planted it"),
        mo.stat(f"{100 * semi_truth['atu']:+.2f} pts", label="True ATU"),
    ], justify="start", gap=2)
    return semi, semi_truth


@app.cell
def _(fit_gcomp, semi):
    semi_fit = fit_gcomp(semi, 100 * semi["wpa"].to_numpy(), seed=1)
    return (semi_fit,)


@app.cell
def _(mo, np, plt, semi, semi_fit):
    def prior_predictive_figure(prior_draws, observed_points):
        fig, ax = plt.subplots(figsize=(7, 2.6))
        bins = np.linspace(-60, 60, 81)
        ax.hist(prior_draws.ravel(), bins=bins, density=True, color="#98a2b3", label="prior predictive")
        ax.hist(observed_points, bins=bins, density=True, histtype="step", color="#101828", lw=1.5, label="data")
        ax.set_xlabel("WPA, points of win probability")
        ax.set_yticks([])
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([
        mo.md("**Prior predictive check.** One play cannot move win probability by more than 100 "
              "points, and rarely moves it by more than 30. The priors allow a wider range than the "
              "data and put almost no mass on impossible values."),
        prior_predictive_figure(semi_fit["prior_wpa"], 100 * semi["wpa"].to_numpy()),
    ])
    return (prior_predictive_figure,)


@app.cell
def _(ck, mo, semi_fit):
    mo.vstack([mo.md("**Diagnostics** for the semi-synthetic fit:"), ck.check.diagnostics(semi_fit["idata"])])
    return


@app.cell
def _(mo, np, plt, semi, semi_fit, semi_truth, summarize_effects):
    def recovery_figure():
        effects = summarize_effects(semi_fit)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 1.4]})
        for pos, name in enumerate(["ATT", "ATU", "ATE"]):
            lo, mid, hi = np.quantile(effects[name], [0.055, 0.5, 0.945])
            axes[0].plot([lo, hi], [pos, pos], color="#2f6fde", lw=3)
            axes[0].plot(mid, pos, "o", color="#2f6fde")
            axes[0].plot(100 * semi_truth[name.lower()], pos, "|", color="#101828", ms=22, mew=2)
        axes[0].plot(100 * semi_truth["naive"], 0, "x", color="#d9822b", ms=9, mew=2)
        axes[0].set_yticks(range(3), ["ATT", "ATU", "ATE"])
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Points of win probability")
        axes[0].set_title("Bar: 89% posterior. Tick: truth. Cross: raw gap", loc="left", fontsize=9)

        distance = semi["ydstogo"].to_numpy().astype(int)
        for yd in range(1, 11):
            draws = semi_fit["tau"][:, distance == yd].mean(axis=1)
            lo, mid, hi = np.quantile(draws, [0.055, 0.5, 0.945])
            axes[1].plot([yd, yd], [lo, hi], color="#2f6fde", lw=3)
            axes[1].plot(yd, mid, "o", color="#2f6fde")
            axes[1].plot(yd, 100 * semi_truth["cate_by_ydstogo"][float(yd)], "_", color="#101828", ms=16, mew=2)
        axes[1].axhline(0, color="#667085", lw=0.8, ls=":")
        axes[1].set_xlabel("Yards to go")
        axes[1].set_ylabel("Effect of going, points")
        axes[1].set_title("By distance. Dash: truth", loc="left", fontsize=9)
        fig.tight_layout()
        return fig, effects

    recovery_fig, semi_effects = recovery_figure()
    semi_att_lo, semi_att_hi = np.quantile(semi_effects["ATT"], [0.055, 0.945])
    mo.vstack([
        recovery_fig,
        mo.md(f"""
    The pipeline recovers what was planted. ATT posterior mean **{semi_effects['ATT'].mean():.2f}**
    points, 89% interval [{semi_att_lo:.2f}, {semi_att_hi:.2f}], against a true
    **{100 * semi_truth['att']:.2f}**. The raw gap was {100 * semi_truth['naive']:.2f}. The by-distance
    effects track the truth, with wider intervals at long distances where there are few rows.

    One recovery could be luck, and one miss could be bad luck. The next cell repeats the test.
    """),
    ])
    return


@app.cell
def _(gcomp_ols, m05, mo, np, plt, support):
    def repeated_recovery(n_repeats=40):
        errors = []
        for seed in range(100, 100 + n_repeats):
            sim, sim_truth = m05.semi_synthetic(support, seed=seed)
            est = gcomp_ols(sim)
            errors.append((100 * (est["att"] - sim_truth["att"]), 100 * (est["atu"] - sim_truth["atu"]),
                           100 * (sim_truth["naive"] - sim_truth["att"])))
        errors = np.array(errors)
        fig, ax = plt.subplots(figsize=(7, 2.5))
        bins = np.linspace(-1.4, 0.6, 41)
        ax.hist(errors[:, 0], bins=bins, alpha=0.7, color="#2f6fde", label="ATT, g-computation")
        ax.hist(errors[:, 1], bins=bins, alpha=0.7, color="#d9822b", label="ATU, g-computation")
        ax.hist(errors[:, 2], bins=bins, alpha=0.7, color="#98a2b3", label="raw gap (as an ATT estimate)")
        ax.axvline(0, color="#101828", lw=0.8, ls=":")
        ax.set_xlabel("Estimate minus truth, points of win probability")
        ax.set_ylabel("Simulated outcomes")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return fig, errors

    repeat_fig, repeat_errors = repeated_recovery()
    mo.vstack([
        repeat_fig,
        mo.md(f"""
    Forty fresh simulated outcomes on the same real rows, each estimated with `gcomp_ols` (the fast
    OLS version of the same g-computation, defined above, so this takes seconds). Mean error:
    **{repeat_errors[:, 0].mean():+.2f}** points for the ATT and **{repeat_errors[:, 1].mean():+.2f}** for the
    ATU, with a spread of about {repeat_errors[:, 0].std():.2f} from one simulated outcome to the next. The raw
    gap misses by {repeat_errors[:, 2].mean():+.2f} every time. The estimator is unbiased here, and the
    run-to-run spread matches the width of the posterior, which is what honest intervals look like.

    Be exact about what this buys. It shows that **given a valid adjustment set**, this model on
    these rows has enough flexibility and enough data to find an effect of this size. It says
    nothing about whether the adjustment set is valid on the real outcome. Exercise 3 makes that
    concrete by planting a hidden confounder.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The real outcome

    Same rows, same model, same code. The only change is that `wpa` is now the real one.
    """)
    return


@app.cell
def _(fit_gcomp, support):
    real_fit = fit_gcomp(support, 100 * support["wpa"].to_numpy(), seed=5)
    return (real_fit,)


@app.cell
def _(ck, mo, real_fit):
    mo.vstack([mo.md("**Diagnostics** for the real-data fit:"), ck.check.diagnostics(real_fit["idata"])])
    return


@app.cell
def _(mo, np, pd, plt, real_fit, support):
    def ppc_figure():
        observed = 100 * support["wpa"].to_numpy()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=False)
        bins = np.linspace(-40, 40, 81)
        rows = []
        for ax, label, mask in [(axes[0], "Kicked", ~real_fit["went"]), (axes[1], "Went for it", real_fit["went"])]:
            ax.hist(real_fit["ppc_wpa"][:, mask].ravel(), bins=bins, density=True, color="#98a2b3",
                    label="posterior predictive")
            ax.hist(observed[mask], bins=bins, density=True, histtype="step", color="#101828", lw=1.5, label="data")
            ax.set_title(label, loc="left", fontsize=10)
            ax.set_xlabel("WPA, points")
            ax.set_yticks([])
            rows.append({"arm": label, "mean, data": observed[mask].mean(),
                         "mean, model": real_fit["ppc_wpa"][:, mask].mean(),
                         "sd, data": observed[mask].std(), "sd, model": real_fit["ppc_wpa"][:, mask].std()})
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return fig, pd.DataFrame(rows).round(2)

    ppc_fig, ppc_table = ppc_figure()
    mo.vstack([
        mo.md("**Posterior predictive check**, by arm."),
        ppc_fig, ppc_table,
        mo.md("""
    The check passes where the estimand needs it and fails where it does not. Means and
    spreads match in both arms. The **shape** of the attempt distribution does not: real attempts
    have two bumps (converted, stopped) and a Normal has one. Kicks are also more peaked than a
    Normal.

    For a difference in means that is acceptable: a Normal likelihood with the right mean
    structure estimates conditional means consistently whatever the shape, and the semi-synthetic
    test above used two-bump attempts and still recovered the truth. It would not be acceptable
    for a question about the distribution, such as "what is the chance this attempt loses more
    than 10 points?". For that you would model conversion and the outcome given conversion
    separately.
    """),
    ])
    return


@app.cell
def _(SEASONS, mo, np, plt, real_fit, summarize_effects, support):
    real_effects = summarize_effects(real_fit)

    def effects_figure():
        fig, ax = plt.subplots(figsize=(7, 2.6))
        for name, color in [("ATT", "#2f6fde"), ("ATU", "#d9822b"), ("ATE", "#667085")]:
            ax.hist(real_effects[name], bins=40, density=True, alpha=0.55, color=color, label=name)
        ax.axvline(0, color="#101828", lw=0.8, ls=":")
        ax.set_xlabel("Effect of going for it, points of win probability per decision")
        ax.set_yticks([])
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    def interval_text(draws):
        lo, hi = np.quantile(draws, [0.055, 0.945])
        return f"{draws.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"

    kicks_per_team_season = (~real_fit["went"]).sum() / len(SEASONS) / 32
    wins_left = real_effects["ATU"] / 100 * kicks_per_team_season
    raw_gap_support = 100 * (support.loc[support.went == 1, "wpa"].mean() - support.loc[support.went == 0, "wpa"].mean())
    mo.vstack([
        mo.md("### Result, conditional on the adjustment set being sufficient"),
        mo.hstack([
            mo.stat(interval_text(real_effects["ATT"]), label="ATT, points", caption="On the attempts coaches made"),
            mo.stat(interval_text(real_effects["ATU"]), label="ATU, points", caption="On the kicks coaches made"),
            mo.stat(interval_text(wins_left), label="Wins per team-season",
                    caption=f"ATU × {kicks_per_team_season:.1f} such kicks per team per season"),
        ], justify="start", gap=2),
        effects_figure(),
        mo.md(f"""
    Posterior mean and 89% interval. Inside the region of common support, going for it is worth
    about two points of win probability per decision, and the estimate is similar for the attempts
    coaches made and the kicks they made. The raw gap over all fourth downs was under half a point.
    Inside the region it is {raw_gap_support:+.2f} points: restricting to common support already
    removed most of the visible confounding, which is what it is for.

    Scale it. A team makes about {kicks_per_team_season:.0f} kicks a season in this region. At the ATU,
    converting all of them to attempts is worth about {wins_left.mean():.2f} wins a season. That is
    small per decision and not small per season in a 17-game league. It is also the number most exposed
    to hidden confounding, as section 9 shows.
    """),
    ])
    return (real_effects,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. ATT, ATU, and what "too conservative" needs

    | Claim | Estimand it needs | Counterfactual being imputed |
    |---|---|---|
    | "The attempts coaches made were good decisions" | ATT > 0 | what the attempts would have earned as kicks |
    | "Coaches kick when they should go" (too conservative) | ATU > 0 | what the kicks would have earned as attempts |
    | "A league rule forcing attempts here would help" | ATE > 0 | both |

    A positive ATT does **not** show coaches are too conservative. A coach with perfect judgment
    goes exactly when going is better. That coach has a large positive ATT and a negative ATU, and
    should change nothing. The conservatism claim is about the plays where they kicked.

    The ATU is also the harder one to defend. It imputes $Y_1$ for kicked plays from attempts in
    similar situations. If coaches go precisely when their private read says the attempt will work,
    then attempts overstate what the kicked plays would have done. Exercise 4 has you compare
    the two posteriors.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Heterogeneity: which situations, which coaches

    Pick a situation. The posterior is for the average effect over the real decisions in that
    cell (at their real clock, score and coaches). Check the counts before believing a cell.
    """)
    return


@app.cell
def _(DIST_LABELS, ZONE_LABELS, mo):
    cell_distance = mo.ui.dropdown(DIST_LABELS, value="2", label="Yards to go")
    cell_zone = mo.ui.dropdown(ZONE_LABELS, value="36-45", label="Yards from opponent's end zone")
    mo.hstack([cell_distance, cell_zone], justify="start", gap=2)
    return cell_distance, cell_zone


@app.cell
def _(DIST_LABELS, ZONE_LABELS, cell_distance, cell_zone, design_matrices, mo, np, plt, real_fit, support):
    support_design = design_matrices(support)

    def cell_view(dist_label, zone_label):
        mask = ((support_design["dist_idx"] == DIST_LABELS.index(dist_label))
                & (support_design["zone_idx"] == ZONE_LABELS.index(zone_label)))
        n_go, n_kick = int((mask & real_fit["went"]).sum()), int((mask & ~real_fit["went"]).sum())
        if mask.sum() == 0:
            return mo.callout(mo.md("No decisions in this cell survive the common-support restriction. "
                                    "There is nothing to estimate here."), kind="warn")
        draws = real_fit["tau"][:, mask].mean(axis=1)
        lo, hi = np.quantile(draws, [0.055, 0.945])
        fig, ax = plt.subplots(figsize=(6.5, 2.3))
        ax.hist(draws, bins=40, density=True, color="#2f6fde", alpha=0.7)
        ax.axvline(0, color="#101828", lw=0.8, ls=":")
        ax.set_xlabel("Effect of going, points of win probability")
        ax.set_yticks([])
        fig.tight_layout()
        thin = min(n_go, n_kick) < 30
        return mo.vstack([
            mo.hstack([mo.stat(f"{n_go}", label="Attempts in cell"), mo.stat(f"{n_kick}", label="Kicks in cell"),
                       mo.stat(f"{draws.mean():+.2f}", label="Posterior mean, points", caption=f"89%: [{lo:+.2f}, {hi:+.2f}]"),
                       mo.stat(f"{(draws > 0).mean():.0%}", label="P(effect > 0)")], justify="start", gap=2),
            fig,
            mo.md("Fewer than 30 decisions in one arm. The posterior here leans on partial pooling from "
                  "neighbouring cells." if thin else "Both arms are well populated in this cell."),
        ])

    cell_view(cell_distance.value, cell_zone.value)
    return (support_design,)


@app.cell
def _(DIST_LABELS, ZONE_LABELS, mo, np, plt, real_fit, support, support_design):
    def heterogeneity_figure():
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 0.8, 1.3]})
        for ax, labels, idx, title in [(axes[0], DIST_LABELS, support_design["dist_idx"], "Yards to go"),
                                       (axes[1], ZONE_LABELS, support_design["zone_idx"], "Yards from end zone")]:
            for pos, label in enumerate(labels):
                draws = real_fit["tau"][:, idx == pos].mean(axis=1)
                lo, mid, hi = np.quantile(draws, [0.055, 0.5, 0.945])
                ax.plot([pos, pos], [lo, hi], color="#2f6fde", lw=3)
                ax.plot(pos, mid, "o", color="#2f6fde")
            ax.axhline(0, color="#667085", lw=0.8, ls=":")
            ax.set_xticks(range(len(labels)), labels)
            ax.set_xlabel(title)
        axes[0].set_ylabel("Effect of going, points")

        coach_counts = support["coach"].value_counts()
        top_coaches = coach_counts.index[:14]
        coach_draws = real_fit["idata"]["posterior"]["tau_coach"].sel(coach=list(top_coaches)).to_numpy().reshape(-1, len(top_coaches))
        order = np.argsort(coach_draws.mean(axis=0))
        for pos, j in enumerate(order):
            lo, mid, hi = np.quantile(coach_draws[:, j], [0.055, 0.5, 0.945])
            axes[2].plot([lo, hi], [pos, pos], color="#667085", lw=3)
            axes[2].plot(mid, pos, "o", color="#101828")
        axes[2].set_yticks(range(len(order)), [f"{top_coaches[j]} ({coach_counts[top_coaches[j]]})" for j in order], fontsize=8)
        axes[2].axvline(0, color="#667085", lw=0.8, ls=":")
        axes[2].set_xlabel("Coach deviation from the average effect, points")
        fig.tight_layout()
        return fig

    sd_coach = real_fit["idata"]["posterior"]["sd_tau_coach"].to_numpy().ravel()
    leverage_gap = (1 - 4 * 0.05 * 0.95) * real_fit["idata"]["posterior"]["tau_modifier"].sel(modifier="leverage").to_numpy().ravel()
    mo.vstack([
        heterogeneity_figure(),
        mo.md(f"""
    **Situations.** The point estimate is positive in every distance bin and every field zone. It
    is about two points through 4th and 4 and falls after that; at 8 to 10 yards the interval
    includes zero. Differences between field zones are mostly smaller than their intervals. Do not
    read a ranking of cells off this chart. The clearest modifier is leverage: the effect in a
    50/50 game is about {leverage_gap.mean():.1f} points larger than at the 5% or 95% edge of the
    population (89% interval [{np.quantile(leverage_gap, 0.055):.1f},
    {np.quantile(leverage_gap, 0.945):.1f}]). That is partly arithmetic. Win probability cannot move
    much when the game is nearly decided.

    **Coaches.** The 14 coaches with the most decisions in the region are shown with their counts.
    Every interval covers zero by a wide margin. The between-coach standard deviation has posterior mean
    {sd_coach.mean():.2f} points with an 89% interval of [{np.quantile(sd_coach, 0.055):.2f},
    {np.quantile(sd_coach, 0.945):.2f}]. With 100 to 200 decisions per coach and a noise standard
    deviation near 8 points, **this data cannot rank coaches on fourth-down payoff**, and the model
    says so by shrinking them together. Note also what a coach effect would mean if one appeared:
    the effect of going *for that coach's roster*, quarterback and line included.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Refute: three attempts to break the result

    There is no answer key, so try to break the estimate. Each check below could have failed.

    ### 8a. Negative control outcome
    Pick an outcome the treatment **cannot** have caused, and run the same adjustment. Any
    "effect" you find is confounding or selection that the adjustment set missed.

    `form_epa` is the offence's EPA per play on first to third downs **earlier in the same game**.
    A fourth-down decision cannot change the past. In the DAG, `form_epa` is a child of the latent
    matchup node, so an association with `went` after adjustment means coaches are acting on how
    the game is going, beyond what the situation records.
    """)
    return


@app.cell
def _(OLS_CONTROLS, add_bins, gcomp_ols, mo, smf, support):
    def negative_control():
        binned = add_bins(support)
        nc_fit = smf.ols(f"form_epa ~ went + {OLS_CONTROLS}", data=binned).fit(cov_type="HC1")
        coef, se = nc_fit.params["went"], nc_fit.bse["went"]
        wpa_fit = smf.ols(f"wpa ~ went * (C(dist_bin) + C(zone_bin) + ydstogo) + {OLS_CONTROLS} + form_epa",
                          data=binned).fit(cov_type="HC1")
        return {"coef": coef, "lo": coef - 1.96 * se, "hi": coef + 1.96 * se,
                "gap_sd": coef / support["form_epa"].std(),
                "form_on_wpa": 100 * wpa_fit.params["form_epa"] * support["form_epa"].std(),
                "form_on_wpa_se": 100 * wpa_fit.bse["form_epa"] * support["form_epa"].std()}

    nc = negative_control()
    att_plain, att_with_form = gcomp_ols(support)["att"], gcomp_ols(support, extra=" + form_epa")["att"]
    atu_plain, atu_with_form = gcomp_ols(support)["atu"], gcomp_ols(support, extra=" + form_epa")["atu"]
    mo.vstack([
        mo.hstack([
            mo.stat(f"{nc['coef']:+.3f}", label="'Effect' of going on earlier-in-game EPA per play",
                    caption=f"95% CI [{nc['lo']:+.3f}, {nc['hi']:+.3f}]. Should be zero."),
            mo.stat(f"{nc['gap_sd']:+.2f} SD", label="Same gap in standard deviations of form"),
        ], justify="start", gap=2),
        mo.md(f"""
    **The negative control fails.** In the same situation, coaches go more often when their offence
    has been playing well today. The gap is small ({nc['gap_sd']:.2f} standard deviations) and clearly
    not zero. This is direct evidence for the dashed arrow `matchup_and_game_plan → went`.

    A failed negative control tells you selection exists. It does not tell you how much bias it
    causes. For that you need the other half of the backdoor path: does the thing coaches select on
    also move the outcome? Here there is a measured proxy, so check. Adding `form_epa` to the
    adjustment set moves the OLS g-computation ATT from {100 * att_plain:.2f} to
    {100 * att_with_form:.2f} points and the ATU from {100 * atu_plain:.2f} to
    {100 * atu_with_form:.2f}. One standard deviation of form is associated with
    {nc['form_on_wpa']:+.2f} points of WPA (standard error {nc['form_on_wpa_se']:.2f}). Coaches select
    on form, and form barely predicts fourth-down WPA, so this path carries almost no bias.

    That clears one measured proxy. It does not clear the latent node. The coach's read of *this
    play against this front* is not in `form_epa`.
    """),
    ])
    return (nc,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 8b. A model-free outcome
    `wpa` is the nflfastR win probability after the play minus before. Both come from a model
    fitted to league-average behaviour. Three consequences:

    - The outcome inherits that model's errors. If it undervalues field position, punts look
      worse than they are, and this analysis cannot detect it.
    - It values the state after the play assuming average teams and average future decisions.
    - Much of the "effect" is the model's own valuation of a first down versus a turnover on
      downs, weighted by how often real attempts convert. The data contributes the conversion
      rate and the selection of situations.

    The game result is not model output. Replace the outcome with `won − wp` (1 if the offence
    won, minus its pre-snap win probability) and rerun the same adjustment.
    """)
    return


@app.cell
def _(OLS_CONTROLS, add_bins, mo, np, plt, real_effects, smf, support):
    def win_outcome_check():
        binned = add_bins(support.assign(won_minus_wp=support["won"] - support["wp"]))
        results = {}
        for name in ["wpa", "won_minus_wp"]:
            check_fit = smf.ols(f"{name} ~ went + {OLS_CONTROLS}", data=binned).fit(
                cov_type="cluster", cov_kwds={"groups": binned["game_id"]})
            results[name] = (100 * check_fit.params["went"], 100 * check_fit.bse["went"])
        fig, ax = plt.subplots(figsize=(7, 2.1))
        for pos, (name, label) in enumerate([("wpa", "Modelled WPA"), ("won_minus_wp", "Actual win minus pre-snap WP")]):
            est, se = results[name]
            ax.plot([est - 1.96 * se, est + 1.96 * se], [pos, pos], color="#2f6fde", lw=3)
            ax.plot(est, pos, "o", color="#101828")
        ax.axvline(0, color="#667085", lw=0.8, ls=":")
        ax.set_yticks([0, 1], ["Modelled WPA", "Actual win minus pre-snap WP"])
        ax.set_ylim(-0.6, 1.6)
        ax.invert_yaxis()
        ax.set_xlabel("Effect of going, points (constant-effect OLS, 95% CI, clustered by game)")
        fig.tight_layout()
        return fig, results

    win_fig, win_results = win_outcome_check()
    win_ratio = (win_results["won_minus_wp"][1] / win_results["wpa"][1]) ** 2
    mo.vstack([
        win_fig,
        mo.md(f"""
    With real wins the estimate is {win_results['won_minus_wp'][0]:+.1f} points with a standard error of
    {win_results['won_minus_wp'][1]:.1f}. The interval contains zero and contains the WPA-based
    estimate of {win_results['wpa'][0]:+.1f}. **Real wins neither confirm nor contradict the result.**
    A single fourth down is a small push on a coin that is flipped once. Matching the precision of the
    WPA analysis would take about {win_ratio:.0f} times as many decisions, which is more seasons than
    the league has played.

    So the conclusion is conditional twice over: on the adjustment set, and on the win probability
    model being right about what a first down is worth. The posterior interval of
    [{np.quantile(real_effects['ATT'], 0.055):.2f}, {np.quantile(real_effects['ATT'], 0.945):.2f}]
    for the ATT reflects neither condition.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Sensitivity: how much would the coach need to know?

    The open backdoor path is `went ← short_yardage_package → wpa`, and its twin through the
    matchup. Give the hidden variable a concrete form. Suppose that in a given situation, the
    plays coaches chose to attempt had a conversion probability that was higher by some **edge**
    than the plays they chose to kick would have had.

    That biases the two estimands differently:

    - **ATT** compares attempts with what they would have earned as kicks. A read about whether
      the attempt will convert says little about the punt. Bias: small.
    - **ATU** imputes what kicked plays would have earned as attempts, using real attempts. Those
      attempts had the edge. Bias: the edge times the swing in WPA between converting and failing.

    $$\text{ATU}_{\text{adjusted}} = \text{ATU}_{\text{estimated}} - \text{edge} \times (\overline{Y}_{\text{converted}} - \overline{Y}_{\text{stopped}})$$
    """)
    return


@app.cell
def _(mo):
    edge = mo.ui.slider(0, 30, 1, value=5, show_value=True,
                        label="Hidden conversion edge on attempted plays, percentage points")
    edge
    return (edge,)


@app.cell
def _(edge, mo, np, plt, real_effects, support):
    attempts = support[support.went == 1]
    swing = 100 * (attempts.loc[attempts.converted == 1, "wpa"].mean() - attempts.loc[attempts.converted == 0, "wpa"].mean())
    tipping_edge = real_effects["ATU"].mean() / swing * 100

    def sensitivity_view(edge_pp):
        adjusted = real_effects["ATU"] - edge_pp / 100 * swing
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.hist(real_effects["ATU"], bins=40, density=True, color="#98a2b3", alpha=0.7, label="ATU as estimated")
        ax.hist(adjusted, bins=40, density=True, color="#d9822b", alpha=0.7, label="ATU with this hidden edge")
        ax.axvline(0, color="#101828", lw=0.8, ls=":")
        ax.set_xlabel("Points of win probability per kick")
        ax.set_yticks([])
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        lo, hi = np.quantile(adjusted, [0.055, 0.945])
        return mo.vstack([
            mo.hstack([mo.stat(f"{adjusted.mean():+.2f}", label="Adjusted ATU, points", caption=f"89%: [{lo:+.2f}, {hi:+.2f}]"),
                       mo.stat(f"{(adjusted > 0).mean():.0%}", label="P(adjusted ATU > 0)")], justify="start", gap=2),
            fig,
        ])

    mo.vstack([
        sensitivity_view(edge.value),
        mo.md(f"""
    In the region, attempts convert {attempts.converted.mean():.0%} of the time. Converting is worth
    {swing:.1f} points of win probability more than being stopped. So the ATU point estimate reaches
    zero at a hidden edge of about **{tipping_edge:.0f} percentage points**: the conservatism claim
    survives unless the plays coaches attempted were that much more likely to convert than the
    plays they kicked in the same recorded situation.

    Is that plausible? It is a judgment, and it is now a judgment about a football quantity
    instead of an abstract confounder. A sneak-heavy team against a light front versus a team
    missing its centre could differ by that much. An average edge that large across all attempts
    would mean coaches read conversion chances far better than distance alone predicts. A reader who
    believes in an edge of 5 points should knock about {0.05 * swing:.1f} points off the ATU and keep
    the sign.
    """),
    ])
    return swing, tipping_edge


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Exercises

    Exercises 2, 3 and 5 use `gcomp_ols(df)`, the fast OLS version of the g-computation, so
    nothing here waits on MCMC. It returns a dict with `att`, `atu`, `ate` in win-probability
    units (0.02 = 2 points).

    ### Exercise 1 · Count before you model
    A colleague wants the effect of going for it on **4th and 8 or more from inside your own 30**
    (`yardline_100 >= 70`) in competitive games (`wp` between 0.2 and 0.8). Using `fourth`, count
    the attempts in that window. Then decide whether the question is answerable.
    """)
    return


@app.cell
def _():
    # TODO: number of rows of `fourth` in that window with went == 1
    ex1_attempts = None
    return (ex1_attempts,)


@app.cell(hide_code=True)
def _(ck, ex1_attempts, fourth, mo):
    ex1_window = fourth[(fourth.ydstogo >= 8) & (fourth.yardline_100 >= 70) & fourth.wp.between(0.2, 0.8)]
    mo.vstack([
        ck.check.number(ex1_attempts, float(ex1_window.went.sum()), tol=0.5, label="Exercise 1:", fmt=".0f"),
        ck.check.hint("Filter `fourth` on `ydstogo`, `yardline_100` and `wp.between(0.2, 0.8)`, then sum `went`."),
        ck.check.solution("""
    window = fourth[(fourth.ydstogo >= 8) & (fourth.yardline_100 >= 70) & fourth.wp.between(0.2, 0.8)]
    ex1_attempts = window.went.sum()
    len(window)   # compare with the number of kicks
    """, notes=f"There are {int(ex1_window.went.sum())} attempts against {int((1 - ex1_window.went).sum()):,} kicks, "
               "and some of those attempts are likely fake punts or broken plays, which the data cannot separate. "
               "Positivity fails. The honest answer to "
               "the colleague is that the data cannot speak to this window, and a model that returns a number "
               "for it is extrapolating from short-yardage plays."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Validate on a different planted effect
    One recovery could be luck. `ex2_data` is a new semi-synthetic dataset on the same rows with
    a different seed and **twice** the effect. Estimate the ATT with `gcomp_ols` and store it
    (win-probability units).
    """)
    return


@app.cell
def _(m05, support):
    ex2_data, ex2_truth = m05.semi_synthetic(support, seed=2, effect_scale=2.0)
    # TODO: the ATT from gcomp_ols on ex2_data
    ex2_att = None
    return ex2_att, ex2_data, ex2_truth


@app.cell(hide_code=True)
def _(ck, ex2_att, ex2_truth, mo):
    mo.vstack([
        ck.check.number(ex2_att, ex2_truth["att"], tol=0.004, label="Exercise 2:", fmt=".4f"),
        ck.check.hint("`gcomp_ols(ex2_data)` returns a dict. You want its `'att'` entry. "
                      "Compare with `ex2_truth['naive']` to see what the raw gap would have said."),
        ck.check.solution("""
    ex2_att = gcomp_ols(ex2_data)["att"]
    ex2_truth["att"], ex2_truth["naive"]
    """, notes="A second estimator recovering a second planted effect is better evidence than one. Notice that "
               "OLS g-computation and the PyMC model agree here. When the adjustment set is right and overlap is "
               "good, the choice of estimator matters little."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Plant a hidden confounder
    `ex3_data` has a confounder `u` that is correlated with the real decisions and affects the
    simulated outcome. It is **not** in the data frame, like the coach's read. `ex3_truth` holds
    `hidden_gamma` (effect of one SD of `u` on the outcome) and `hidden_gap` (mean of `u` among
    attempts minus among kicks, in SDs).

    First predict the bias in the ATT with the omitted-variable formula
    $\text{bias} \approx \gamma \times \text{gap}$. Then measure it: estimate the ATT with
    `gcomp_ols` and subtract the true ATT. Store the measured bias.
    """)
    return


@app.cell
def _(m05, support):
    ex3_data, ex3_truth = m05.semi_synthetic(support, seed=5, hidden_strength=1.5)
    # TODO: estimated ATT minus true ATT
    ex3_bias = None
    return ex3_bias, ex3_data, ex3_truth


@app.cell(hide_code=True)
def _(ck, ex3_bias, ex3_truth, mo):
    mo.vstack([
        ck.check.number(ex3_bias, ex3_truth["hidden_gamma"] * ex3_truth["hidden_gap"], tol=0.004,
                        label="Exercise 3:", fmt=".4f"),
        ck.check.hint("Predicted: `ex3_truth['hidden_gamma'] * ex3_truth['hidden_gap']`. "
                      "Measured: `gcomp_ols(ex3_data)['att'] - ex3_truth['att']`."),
        ck.check.solution("""
    predicted = ex3_truth["hidden_gamma"] * ex3_truth["hidden_gap"]
    ex3_bias = gcomp_ols(ex3_data)["att"] - ex3_truth["att"]
    """, notes="The estimate is off by about two points of win probability, more than the true effect, and "
               "nothing in the fit warns you: diagnostics, posterior predictive checks and the interval width "
               "would all look the same. This is the limit of the semi-synthetic test. It validates the "
               "estimator given the adjustment set. It cannot validate the adjustment set, because the "
               "simulation's outcome only depends on what you chose to put in it."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · Do coaches pick their spots?
    If coaches choose well, the attempts they made should have a larger effect than the kicks they
    made would have had: ATT > ATU. `real_effects["ATT"]` and `real_effects["ATU"]` hold paired
    posterior draws. Compute the posterior probability that ATT exceeds ATU.
    """)
    return


@app.cell
def _():
    # TODO: a number between 0 and 1
    ex4_prob_att_above_atu = None
    return (ex4_prob_att_above_atu,)


@app.cell(hide_code=True)
def _(ck, ex4_prob_att_above_atu, mo, real_effects):
    ex4_reference = float((real_effects["ATT"] > real_effects["ATU"]).mean())
    ex4_gap = real_effects["ATT"] - real_effects["ATU"]
    mo.vstack([
        ck.check.number(ex4_prob_att_above_atu, ex4_reference, tol=0.02, label="Exercise 4:"),
        ck.check.hint("The draws are paired, so compare them elementwise: `(a > b).mean()`."),
        ck.check.solution("""
    ex4_prob_att_above_atu = (real_effects["ATT"] > real_effects["ATU"]).mean()
    (real_effects["ATT"] - real_effects["ATU"]).mean()
    """, notes=f"The posterior mean of ATT minus ATU is {ex4_gap.mean():+.2f} points. Coaches' attempts sit in "
               "slightly better spots than their kicks, by the model's measured modifiers (distance, zone, "
               "leverage, coach). The gap is small next to the ATU itself. On measured features, coaches are "
               "not sorting plays sharply into 'go helps' and 'go hurts'. Any sharper sorting they do on "
               "unmeasured features is invisible here, and section 9 is the tool for that."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · Placebo treatment
    Shuffle `went` **within** each distance-bin by field-zone cell of `support`, so the placebo
    keeps the real go rate in every cell and has no relation to anything else. Run `gcomp_ols`
    on the shuffled data and store the ATT. It should be near zero. Use `add_bins(support)` to
    get the `dist_bin` and `zone_bin` columns.
    """)
    return


@app.cell
def _():
    # TODO: ATT from gcomp_ols after shuffling `went` within cells
    ex5_placebo_att = None
    return (ex5_placebo_att,)


@app.cell(hide_code=True)
def _(ck, ex5_placebo_att, mo):
    mo.vstack([
        ck.check.passed(None if ex5_placebo_att is None else abs(ex5_placebo_att) < 0.008, label="Exercise 5:",
                        ok="The placebo effect is within noise of zero, well below the real estimate.",
                        fail="Expected an absolute value below 0.008. Check that you shuffled within cells and "
                             "passed the shuffled frame to gcomp_ols."),
        ck.check.hint("`groupby(['dist_bin', 'zone_bin'])['went'].transform(lambda s: rng.permutation(s.to_numpy()))` "
                      "with `rng = np.random.default_rng(0)`."),
        ck.check.solution("""
    rng = np.random.default_rng(0)
    shuffled = add_bins(support)
    shuffled["went"] = shuffled.groupby(["dist_bin", "zone_bin"])["went"].transform(
        lambda s: rng.permutation(s.to_numpy()))
    ex5_placebo_att = gcomp_ols(shuffled)["att"]
    """, notes="A placebo treatment checks the estimator for a different failure than the negative control "
               "does. It would catch a model that manufactures effects from the covariates alone, for example "
               "through leakage or an interaction term that soaks up noise. It cannot detect confounding, because "
               "shuffling destroys the confounding along with the effect."),
    ])
    return


@app.cell(hide_code=True)
def _(ck, mo, nc, np, real_effects, tipping_edge):
    mo.vstack([
        ck.check.brief("The head coach has read the analytics column", """
    Monday morning. Your team punted on 4th and 2 from the opponent's 44 with nine minutes left, up
    one, and lost. The local paper's analytics column says the punt "cost 3% win probability" and that
    the coach "leaves a win a year on the table". He asks you, his analyst:

    *"Is that true? And don't tell me what the league does. Tell me what you'd bet on for **us**, and
    what would change your mind."*

    Write the one-page answer. It should (1) state the estimand behind "leaves a win on the table" and
    whether it is ATT or ATU, (2) give the estimate for that situation with its interval and say what
    population it is about, (3) name the specific thing the coach knows that the data does not and say
    how large it would need to be to reverse the advice, (4) say what the analysis cannot tell him about
    his team in particular, and (5) propose one thing to start recording this season.

    Work in new cells. Use the situation picker in section 7 and the slider in section 9.
    """),
        mo.accordion({"Reference answer": mo.md(f"""
    **The claim.** "Leaves a win on the table" is about the kicks you made: it is the ATU, the average
    gain had those kicks been attempts. The column's 3% for one play is a model's valuation of one
    decision, and it is not something the data can verify play by play.

    **The estimate.** Across 2018 to 2024, in situations where coaches both go and kick in real numbers,
    the kicks would have been worth about {real_effects['ATU'].mean():.1f} points of win probability more
    as attempts (89% interval {np.quantile(real_effects['ATU'], 0.055):.1f} to
    {np.quantile(real_effects['ATU'], 0.945):.1f}). For 4th and 2 around the
    opponent's 40 the estimate is a little larger, though that cell is mostly attempts already. Over a
    season of such kicks the total is a fraction of a win, not a full one. This is about the average team in that
    situation, on a win probability scale that itself comes from a model.

    **What you know that I do not.** Whether our short-yardage play works against that front. The estimate
    assumes that, in the same recorded situation, the plays coaches attempted were no more likely to
    convert than the plays they kicked. If attempted plays had a hidden conversion edge of about
    {tipping_edge:.0f} percentage points, the average advantage disappears. I can show that coaches do
    select on something I can partly see: they go more when the offence is having a good day
    ({nc['gap_sd']:.2f} SD of in-game form). That proxy turned out not to matter for the result. Your read
    of a specific matchup could.

    **What I cannot say about us.** The data cannot separate coaches or rosters. The coach-level effects
    all overlap zero. So I cannot tell you that going is better or worse for this team than for the
    league, and one loss after one punt is no evidence either way.

    **What I would bet.** On 4th and 1 to 3 between the 35s in a close game, go, unless you have a
    specific reason to think our conversion chance is well below the league's. "It feels risky" is not
    one, because the estimate already includes the failures.

    **What to record.** Before each fourth down in this region, your own conversion probability estimate,
    written down before the snap. In a season we would have the hidden variable as a column and could
    test whether your read predicts conversions beyond distance.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - With no answer key, the work is: state the estimand, draw the DAG with the latents, name the
      open paths, restrict to common support, validate the estimator on semi-synthetic data, then
      try to break the result.
    - Positivity is a property of the data. Where it fails, narrow the population and say so. The
      estimate here is about short and medium fourth downs in live games, and nothing else.
    - A semi-synthetic test validates the estimator given the adjustment set. It cannot validate
      the adjustment set.
    - "Too conservative" is a claim about the ATU. The ATU is the estimand most exposed to what the
      coach saw. Report it with the hidden edge that would erase it, not with the interval alone.
    - A modelled outcome (WPA) buys precision by importing another model's assumptions. The
      model-free outcome is honest and has an interval too wide to use.

    **Make it yours.** Take one observational question at work where treatment is chosen by an expert
    (which deals get an executive sponsor, which accounts get a discount). Write the "what did they
    see that I do not" list, then define the region of common support before fitting anything. For
    golf: lay up or go for the green in two is the same problem, with wind and lie as the latents.

    **Next:** Module 6 goes deeper on the hierarchical part of this model: strokes-gained skill and
    course fit on the PGA Tour, and separating quarterback from coach. The coach effects that would
    not separate here are that module's subject.
    """)
    return


if __name__ == "__main__":
    app.run()

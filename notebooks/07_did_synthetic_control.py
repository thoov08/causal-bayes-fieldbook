import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="07 · Difference-in-differences and synthetic control")


@app.cell
def _():
    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import statsmodels.formula.api as smf
    from scipy.optimize import nnls

    import coursekit as ck
    from coursekit.scenarios import m07_pricing as m7
    return az, ck, m7, mo, nnls, np, pd, plt, pm, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 7 · Quasi-experiments I: difference-in-differences and synthetic control

    **Cases:** (work, simulated) Northwind launched a self-serve Team plan in some sales regions.
    Did it raise trial-to-paid conversion and new ARR? (sports, real NFL data) Does firing the head
    coach mid-season fix an offense?
    **Time:** about 2 hours. **You need:** DAGs and the backdoor criterion, hierarchical models in PyMC.

    By the end you can:

    1. State the DiD estimand (the ATT), write parallel trends as a claim about an unobserved
       counterfactual, and say which threats it does and does not survive.
    2. Fit DiD as a Bayesian model with unit and time effects, and read an event study without
       mistaking a clean pre-period for proof.
    3. Explain why two-way fixed effects fails under staggered adoption, and fix it with
       cohort-by-time effects that you aggregate yourself.
    4. Build a Bayesian synthetic control with weights on a simplex, and report a counterfactual
       path and a cumulative effect with uncertainty.
    5. Choose between the two designs, and say plainly when neither identifies the effect.

    Modules 4 to 6 removed confounding by adjusting for measured causes. This module handles
    confounders you **cannot** measure, by using time. The price is an assumption about how the
    treated units would have moved without treatment. No amount of data tests it directly.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m07")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The estimand and the assumption

    Northwind launched the Team plan in 18 of 30 regions at month 13. Sales Ops picked regions
    where conversion was weak. Write $Y_{it}(1)$ and $Y_{it}(0)$ for region $i$'s conversion in
    month $t$ with and without the plan. The target is the **average treatment effect on the
    treated**, over the region-months where the plan was live:

    $$\text{ATT} = E\big[\,Y_{it}(1) - Y_{it}(0) \mid \text{plan live}\,\big]$$

    $Y_{it}(1)$ is observed for those cells. $Y_{it}(0)$ is not. Each simple comparison fills the
    gap with a different stand-in:

    | Comparison | Stand-in for the missing $Y(0)$ | Fails when |
    |---|---|---|
    | Treated vs control, after launch | Control regions' level | Regions differ in level (they do: that is why they were picked) |
    | Treated, after vs before | Treated regions' own past | Anything else changes over time (seasonality, market) |
    | Difference-in-differences | Treated regions' past **plus the control regions' change** | The two groups would have **changed** differently |

    DiD assumes **parallel trends**: without the plan, the average change in the treated regions
    would have equalled the average change in the control regions,

    $$E[Y_{\text{post}}(0) - Y_{\text{pre}}(0) \mid \text{treated}] = E[Y_{\text{post}}(0) - Y_{\text{pre}}(0) \mid \text{control}].$$

    The left side involves $Y_{\text{post}}(0)$ for treated regions, which nobody observes. The
    assumption is about a counterfactual, so it is untestable. Pre-period data can make it more or
    less believable and nothing more.

    Here is the process that made the data. Dashed nodes have no column.
    """)
    return


@app.cell
def _(ck, m7):
    ck.dags.draw(m7.PRICING_DAG, latent=m7.PRICING_LATENT, treatment="plan_live", outcome="conversion",
                 figsize=(9.5, 4.4))
    return


@app.cell
def _(ck, m7, mo):
    did_backdoor_ok = ck.dags.is_valid_backdoor_set(m7.PRICING_DAG, "plan_live", "conversion",
                                                    ["rollout_region", "calendar_month"])
    mo.md(rf"""
    Read the graph the way Module 1 taught. `region_baseline` is a latent unit effect: it drives
    both which regions got the plan and how well they convert. `market_conditions` is a latent time
    effect. `regional_momentum` is a latent **trend** that may differ between rollout and control
    regions.

    `ck.dags.is_valid_backdoor_set(..., ["rollout_region", "calendar_month"])` returns
    **{did_backdoor_ok}**. Graphically, the region group and the month block every backdoor path. So
    why is this not just a backdoor adjustment? Because `plan_live` is a deterministic function of
    those two variables. Inside a (group, month) stratum every row has the same treatment, so
    there is **no overlap** and nothing to compare. DiD gets around that with a functional form:
    unit effects and time effects **add**. Additivity is parallel trends. The DAG cannot express
    it, because a DAG says which variables matter and not how they combine.

    That is the precise sense in which DiD is weaker than a backdoor adjustment with overlap. It
    identifies by extrapolating an additive model into cells where no untreated row exists.
    A latent `region_baseline` that shifts the level is harmless. A latent `regional_momentum`
    that shifts the slope breaks it, and the graph looks the same either way.
    """)
    return


@app.cell
def _(mo):
    # Bring your own data: set DATA_PATH to a CSV or Parquet region-by-month panel with the columns
    # in m7.PANEL_SCHEMA (region, month, adopt_month, treated_region, plan_live, trials, conversion).
    # Leave it as None to use the simulated rollout and its answer key.
    DATA_PATH = None
    mo.md("`DATA_PATH = None` → using the simulated rollout with a known answer key.") if DATA_PATH is None else mo.md(f"Using your data: `{DATA_PATH}`")
    return (DATA_PATH,)


@app.cell
def _(DATA_PATH, m7):
    panel, truth = m7.load(DATA_PATH)
    has_truth = truth is not None
    first_month = int(panel.loc[panel.adopt_month > 0, "adopt_month"].min())
    panel.head(6)
    return first_month, has_truth, panel, truth


@app.cell
def _(first_month, has_truth, mo, panel, truth):
    def did_2x2(df, first, outcome="conversion"):
        """(treated after - treated before) - (control after - control before)."""
        means = df.assign(after=df["month"] >= first).groupby(["treated_region", "after"])[outcome].mean()
        return (means[1, True] - means[1, False]) - (means[0, True] - means[0, False])

    def simple_comparisons(df, first):
        after = df[df.month >= first]
        gap_after = after.loc[after.treated_region == 1, "conversion"].mean() - after.loc[after.treated_region == 0, "conversion"].mean()
        rollout = df[df.treated_region == 1]
        before_after = rollout.loc[rollout.month >= first, "conversion"].mean() - rollout.loc[rollout.month < first, "conversion"].mean()
        return gap_after, before_after

    gap_after_launch, gap_before_after = simple_comparisons(panel, first_month)
    did_estimate = did_2x2(panel, first_month)
    mo.hstack([
        mo.stat(f"{gap_after_launch:+.2f} pts", label="Treated vs control, after launch", caption="Wrong sign: weak regions were picked"),
        mo.stat(f"{gap_before_after:+.2f} pts", label="Treated regions, after vs before", caption="Takes credit for the market"),
        mo.stat(f"{did_estimate:+.2f} pts", label="Difference-in-differences", caption="Four means, one subtraction"),
        mo.stat(f"{truth['att']:+.2f} pts" if has_truth else "unknown", label="True ATT", caption="Known because the data is simulated"),
    ], justify="start", gap=2)
    return did_2x2, did_estimate


@app.cell
def _(first_month, has_truth, panel, plt, truth):
    def group_paths_figure(df, answer, first):
        fig, ax = plt.subplots(figsize=(8, 3.4))
        paths = df.groupby(["month", "treated_region"])["conversion"].mean().unstack()
        ax.plot(paths.index, paths[0], color="#667085", marker="o", ms=3, label="Control regions")
        ax.plot(paths.index, paths[1], color="#2f6fde", marker="o", ms=3, label="Rollout regions (observed)")
        if answer is not None:
            cells = answer["cells"]
            rollout_regions = df.loc[df.treated_region == 1, "region"].unique()
            y0 = cells[cells.region.isin(rollout_regions)].groupby("month")["y0"].mean()
            ax.plot(y0.index, y0, color="#2f6fde", ls="--", label="Rollout regions without the plan (true Y(0))")
        shifted = paths[0] + (paths.loc[paths.index < first, 1].mean() - paths.loc[paths.index < first, 0].mean())
        ax.plot(shifted.index, shifted, color="#d9822b", ls=":", label="DiD's stand-in: control path, shifted")
        ax.axvline(first - 0.5, color="#101828", lw=1)
        ax.set_xlabel("Month"); ax.set_ylabel("Trial-to-paid conversion, %")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    group_paths_figure(panel, truth if has_truth else None, first_month)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The dotted orange line is what DiD believes would have happened: the control path, moved up
    or down to match the rollout regions before launch. With the answer key you can see the
    dashed blue line, the real $Y(0)$. Where the two agree, DiD is right. On your own data you
    only ever get the orange line.

    ## 2. Break parallel trends yourself

    Two knobs. **Differential trend** adds points per month to the rollout regions whether or not
    the plan launches (say Sales Ops chose regions where a new reseller was already ramping).
    **Anticipation** shifts conversion in the two months before launch (the plan was
    pre-announced and prospects waited for it). The true ATT is fixed. Watch the estimate.
    """)
    return


@app.cell
def _(mo):
    violation_slider = mo.ui.slider(-0.10, 0.20, 0.02, value=0.0, show_value=True,
                                    label="Differential trend in rollout regions (pts per month)")
    anticipation_slider = mo.ui.slider(-2.0, 0.0, 0.25, value=0.0, show_value=True,
                                       label="Anticipation in the 2 months before launch (pts)")
    mo.hstack([violation_slider, anticipation_slider], justify="start", gap=2)
    return anticipation_slider, violation_slider


@app.cell
def _(np, smf):
    def event_study_ols(df, outcome="conversion"):
        """Lead and lag coefficients relative to the month before adoption, with 95% intervals."""
        rel = np.where(df["adopt_month"] > 0, df["month"] - df["adopt_month"], -1)
        fit = smf.ols(f"{outcome} ~ C(rel, Treatment(reference=-1)) + C(region) + C(month)",
                      data=df.assign(rel=rel)).fit()
        rows = fit.params.index[fit.params.index.str.startswith("C(rel")]
        out = fit.conf_int().loc[rows].rename(columns={0: "lo", 1: "hi"}).assign(est=fit.params[rows])
        out["k"] = [int(name.split("[T.")[1].rstrip("]")) for name in rows]
        return out.sort_values("k").reset_index(drop=True)

    def twfe_ols(df, outcome="conversion"):
        """Static two-way fixed effects: one coefficient on plan_live."""
        return smf.ols(f"{outcome} ~ plan_live + C(region) + C(month)", data=df).fit().params["plan_live"]

    return event_study_ols, twfe_ols


@app.cell
def _(anticipation_slider, did_2x2, event_study_ols, m7, mo, plt, violation_slider):
    def violation_demo(violation, anticipation):
        df, answer = m7.simulate(trend_violation=violation, anticipation=anticipation)
        estimate = did_2x2(df, 13)
        leads_lags = event_study_ols(df)
        fig, (ax_path, ax_event) = plt.subplots(1, 2, figsize=(10.5, 3.3))
        paths = df.groupby(["month", "treated_region"])["conversion"].mean().unstack()
        rollout_regions = df.loc[df.treated_region == 1, "region"].unique()
        y0 = answer["cells"][answer["cells"].region.isin(rollout_regions)].groupby("month")["y0"].mean()
        shifted = paths[0] + (paths.loc[:12, 1].mean() - paths.loc[:12, 0].mean())
        ax_path.plot(paths.index, paths[1], color="#2f6fde", label="Rollout, observed")
        ax_path.plot(y0.index, y0, color="#2f6fde", ls="--", label="Rollout, true Y(0)")
        ax_path.plot(shifted.index, shifted, color="#d9822b", ls=":", label="DiD stand-in")
        ax_path.axvline(12.5, color="#101828", lw=1)
        ax_path.set_xlabel("Month"); ax_path.set_ylabel("Conversion, %"); ax_path.legend(fontsize=8, frameon=False)
        ax_event.errorbar(leads_lags.k, leads_lags.est, yerr=[leads_lags.est - leads_lags.lo, leads_lags.hi - leads_lags.est],
                          fmt="o", ms=3, color="#101828", lw=1)
        ax_event.axhline(0, color="#667085", lw=1); ax_event.axvline(-0.5, color="#101828", lw=1)
        ax_event.set_xlabel("Months since launch"); ax_event.set_ylabel("Lead / lag estimate (pts)")
        ax_event.set_title("Event study (OLS, 95% intervals)", fontsize=10, loc="left")
        fig.tight_layout()
        leads = leads_lags[leads_lags.k < -1]
        flagged = int(((leads.lo > 0) | (leads.hi < 0)).sum())
        bias = estimate - answer["att"]
        verdict = mo.md(
            f"DiD estimate **{estimate:+.2f}** pts, true ATT **{answer['att']:+.2f}**, bias **{bias:+.2f}** "
            f"({bias / answer['att']:+.0%} of the truth). Leads whose 95% interval excludes zero: "
            f"**{flagged} of {len(leads)}**.")
        return mo.vstack([fig, verdict])

    violation_demo(violation_slider.value, anticipation_slider.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try, and what each shows:

    - **Differential trend 0.04.** The estimate is about 29% too high, and none of the eleven
      lead intervals excludes zero. A reviewer who eyeballs the event study signs it off.
      The pre-trend check has low power exactly where the bias is still large enough to matter.
    - **Differential trend 0.12.** The leads now slope visibly. The check catches large
      violations, which is its real use.
    - **Anticipation −1.0.** The dip sits in the two months before launch. It lowers the
      pre-period mean, so DiD overstates the effect. In the event study the reference month is
      itself inside the dip, so every earlier lead sits about a point **above** zero. The fix is
      to move the baseline back before the announcement (Exercise 2).
    - **A negative trend.** Bias can go either way. A DiD estimate is not "conservative".

    This demo uses OLS so it can redraw instantly. The Bayesian model below gives the same point
    estimate on a balanced panel.

    ## 3. Bayesian DiD with unit and time effects

    The 2x2 subtraction is a model in disguise:

    $$\text{conversion}_{it} \sim \mathcal N\big(\mu + \alpha_i + \gamma_t + \tau\, D_{it},\ \sigma\big),
    \qquad \alpha_i \sim \mathcal N(0, \sigma_\alpha),\quad \gamma_t \sim \mathcal N(0, \sigma_\gamma)$$

    $\alpha_i$ absorbs `region_baseline`, $\gamma_t$ absorbs `market_conditions`, $D_{it}$ is
    `plan_live` and $\tau$ is the ATT. Writing it as a model buys three things: a posterior for
    $\tau$, an easy route to leads, lags and cohort-specific effects, and partial pooling when
    those extra effects get noisy.

    One caution about the hierarchical prior on $\alpha_i$. Treatment was assigned on the level,
    so $\alpha_i$ is correlated with treatment. If the model shrank $\alpha_i$ hard, part of the
    level difference would leak into $\tau$. With 24 months per region the data pins each
    $\alpha_i$ down and shrinkage is negligible. With three periods per unit it would not be;
    then use a wide fixed prior on $\alpha_i$ or add the unit's treatment share as a predictor.

    Priors are scaled to the outcome's standard deviation so the cell also runs on your own
    panel. In the simulated data that is about 3 conversion points, so the prior on $\tau$ says a
    packaging change that moves conversion by more than 6 points would be a surprise.
    """)
    return


@app.cell
def _(np, panel, pd, pm):
    did_regions = sorted(panel["region"].unique())
    did_months = np.sort(panel["month"].unique())
    did_region_idx = pd.Categorical(panel["region"], categories=did_regions).codes
    did_month_idx = np.searchsorted(did_months, panel["month"].to_numpy())
    did_y = panel["conversion"].to_numpy()
    did_scale = float(did_y.std())

    def build_did_model(y, region_idx, month_idx, live, effect_idx=None, effect_coords=None):
        """Unit + time effects. One ATT, or one effect per entry of `effect_coords`."""
        coords = {"region": did_regions, "month": did_months}
        if effect_coords is not None:
            coords["effect"] = effect_coords
        with pm.Model(coords=coords) as model:
            baseline = pm.Normal("baseline", y.mean(), 2 * did_scale)
            sigma_region = pm.HalfNormal("sigma_region", did_scale)
            sigma_month = pm.HalfNormal("sigma_month", did_scale)
            region_fx = pm.ZeroSumNormal("region_fx", sigma=sigma_region, dims="region")
            month_fx = pm.ZeroSumNormal("month_fx", sigma=sigma_month, dims="month")
            sigma = pm.HalfNormal("sigma", did_scale)
            mu = baseline + region_fx[region_idx] + month_fx[month_idx]
            if effect_coords is None:
                att = pm.Normal("att", 0, did_scale)
                mu = mu + att * live
            else:
                delta = pm.Normal("delta", 0, did_scale, dims="effect")
                mu = mu + delta[effect_idx] * live
            pm.Normal("conversion", mu, sigma, observed=y)
        return model

    did_model = build_did_model(did_y, did_region_idx, did_month_idx, panel["plan_live"].to_numpy())
    with did_model:
        did_prior = pm.sample_prior_predictive(draws=300, random_seed=7)
    return (
        build_did_model,
        did_model,
        did_month_idx,
        did_prior,
        did_region_idx,
        did_scale,
        did_y,
    )


@app.cell
def _(did_model, pm):
    with did_model:
        did_idata = pm.sample(draws=1000, chains=4, random_seed=7, progressbar=False)
        did_idata.update(pm.sample_posterior_predictive(did_idata, random_seed=7, progressbar=False))
    return (did_idata,)


@app.cell
def _(np, plt):
    def predictive_figure(prior_draws, posterior_draws, observed, xlabel, n_show=40):
        """Left: prior predictive vs the observed range. Right: posterior predictive vs observed."""
        fig, (ax_prior, ax_post) = plt.subplots(1, 2, figsize=(10, 2.8))
        lo, hi = np.quantile(prior_draws, [0.005, 0.995])
        ax_prior.hist(prior_draws.ravel(), bins=60, range=(lo, hi), color="#c9d6ee", density=True)
        ax_prior.axvspan(observed.min(), observed.max(), color="#d9822b", alpha=0.25, label="Observed range")
        ax_prior.set_title("Prior predictive", fontsize=10, loc="left"); ax_prior.set_xlabel(xlabel)
        ax_prior.set_yticks([]); ax_prior.legend(fontsize=8, frameon=False)
        bins = np.linspace(observed.min(), observed.max(), 30)
        pick = np.random.default_rng(0).choice(len(posterior_draws), size=min(n_show, len(posterior_draws)), replace=False)
        ax_post.hist(posterior_draws[pick].T, bins=bins, histtype="step", color=["#9db7e8"] * len(pick), lw=0.5, density=True)
        ax_post.hist(observed, bins=bins, histtype="step", color="#101828", lw=1.6, density=True, label="Observed")
        ax_post.set_title("Posterior predictive (thin lines are replicated datasets)", fontsize=10, loc="left")
        ax_post.set_xlabel(xlabel); ax_post.set_yticks([]); ax_post.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    def flat_draws(tree, group, name):
        """(chain, draw, obs) -> (sample, obs)."""
        values = tree[group][name].values
        return values.reshape(-1, values.shape[-1])

    return flat_draws, predictive_figure


@app.cell
def _(ck, did_idata, did_prior, did_y, flat_draws, mo, predictive_figure):
    mo.vstack([
        ck.check.diagnostics(did_idata),
        predictive_figure(flat_draws(did_prior, "prior_predictive", "conversion"),
                          flat_draws(did_idata, "posterior_predictive", "conversion"), did_y, "Conversion, %"),
    ])
    return


@app.cell
def _(did_estimate, did_idata, has_truth, mo, np, panel, truth):
    ARR_PER_TEAM_CONVERSION = 6.0   # $k of ARR per converted trial. An assumption: replace with your ACV.
    att_draws = did_idata["posterior"]["att"].values.ravel()
    att_lo, att_hi = np.quantile(att_draws, [0.055, 0.945])
    trials_per_month = panel[panel.plan_live == 1].groupby("month")["trials"].sum().mean()
    extra_paid = att_draws / 100 * trials_per_month
    extra_arr = extra_paid * ARR_PER_TEAM_CONVERSION
    mo.vstack([
        mo.hstack([
            mo.stat(f"{att_draws.mean():+.2f} pts", label="Posterior mean ATT", caption=f"89% interval {att_lo:.2f} to {att_hi:.2f}"),
            mo.stat(f"{did_estimate:+.2f} pts", label="2x2 DiD", caption="Same number, no uncertainty"),
            mo.stat(f"{truth['att']:+.2f} pts" if has_truth else "unknown", label="True ATT"),
            mo.stat(f"{extra_paid.mean():.0f}", label="Extra paid conversions per month",
                    caption=f"89% interval {np.quantile(extra_paid, 0.055):.0f} to {np.quantile(extra_paid, 0.945):.0f}"),
            mo.stat(f"${extra_arr.mean():.0f}k", label="New ARR per month from the plan",
                    caption=f"at ${ARR_PER_TEAM_CONVERSION:.0f}k per conversion"),
        ], justify="start", gap=1.5),
        mo.md(f"""
    The prior predictive spans a wide but possible range of conversion rates, and the replicated
    datasets match the observed distribution. Diagnostics pass, so the parameters can be read.

    The plan is live in regions that start about {trials_per_month:,.0f} trials a month between them. A
    {att_draws.mean():.1f} point lift on that base is about {extra_paid.mean():.0f} extra paid accounts a month.
    This is an effect **on the regions that got the plan**. Those regions were chosen because
    conversion was weak. Nothing here says the control regions would respond the same way: the ATT
    is not the ATE, and DiD gives you no handle on the difference.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The event study: a pre-trend check that cannot prove anything

    Replace the single $\tau$ with one coefficient per month relative to launch,
    $\delta_k$ for $k = \dots,-3,-2,0,1,2,\dots$, with $k=-1$ as the reference:

    $$\mu_{it} = \mu + \alpha_i + \gamma_t + \sum_{k \ne -1} \delta_k \cdot 1[\text{treated}_i,\ t - \text{launch}_i = k]$$

    The **lags** ($k \ge 0$) show how the effect builds. The **leads** ($k < -1$) are placebo
    effects: the plan cannot affect conversion before it exists (absent anticipation), so each
    $\delta_k$ for $k<-1$ estimates how far the two groups' paths had already drifted apart.
    """)
    return


@app.cell
def _(build_did_model, did_month_idx, did_region_idx, did_y, np, panel, pm):
    def event_design(df):
        rel = np.where(df["adopt_month"] > 0, df["month"] - df["adopt_month"], -1)
        ks = [int(k) for k in np.unique(rel) if k != -1]
        position = {k: j for j, k in enumerate(ks)}
        idx = np.array([position.get(int(k), 0) for k in rel])
        on = ((df["adopt_month"] > 0) & (rel != -1)).to_numpy().astype(float)
        return ks, idx, on

    event_ks, event_idx, event_on = event_design(panel)
    event_model = build_did_model(did_y, did_region_idx, did_month_idx, event_on,
                                  effect_idx=event_idx, effect_coords=event_ks)
    with event_model:
        event_prior = pm.sample_prior_predictive(draws=300, random_seed=7)
        # The leads and lags share a poorly identified direction (see below), so ask nutpie
        # for a low-rank mass matrix, which adapts to correlated posteriors.
        event_idata = pm.sample(draws=1000, chains=4, random_seed=7, progressbar=False,
                                nuts={"adaptation": "low_rank"})
        event_idata.update(pm.sample_posterior_predictive(event_idata, random_seed=7, progressbar=False))
    return event_idata, event_ks, event_prior


@app.cell
def _(ck, did_y, event_idata, event_ks, event_prior, flat_draws, has_truth, mo, np, plt, predictive_figure, truth):
    def event_study_figure(idata, ks, answer):
        draws = idata["posterior"]["delta"].values.reshape(-1, len(ks))
        mean = draws.mean(axis=0)
        lo, hi = np.quantile(draws, [0.055, 0.945], axis=0)
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.errorbar(ks, mean, yerr=[mean - lo, hi - mean], fmt="o", ms=4, color="#2f6fde", lw=1.2, label="Posterior mean, 89% interval")
        ax.plot([-1], [0], "o", ms=4, color="#667085")
        if answer is not None:
            true_path = answer["att_by_event_time"]
            ax.step(true_path.index, true_path.values, where="mid", color="#101828", lw=1, label="True effect by month since launch")
        ax.axhline(0, color="#667085", lw=1); ax.axvline(-0.5, color="#101828", lw=1)
        ax.set_xlabel("Months since launch (k)"); ax.set_ylabel("Effect on conversion, pts")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    def lead_summary(idata, ks):
        draws = idata["posterior"]["delta"].values.reshape(-1, len(ks))
        lead_cols = [j for j, k in enumerate(ks) if k < -1]
        lead_mean = draws[:, lead_cols].mean(axis=1)
        return lead_mean.mean(), np.quantile(lead_mean, 0.055), np.quantile(lead_mean, 0.945)

    lead_avg, lead_lo, lead_hi = lead_summary(event_idata, event_ks)
    mo.vstack([
        ck.check.diagnostics(event_idata),
        predictive_figure(flat_draws(event_prior, "prior_predictive", "conversion"),
                          flat_draws(event_idata, "posterior_predictive", "conversion"), did_y, "Conversion, %"),
        event_study_figure(event_idata, event_ks, truth if has_truth else None),
        mo.md(f"Average of the leads: **{lead_avg:+.2f}** pts (89% interval {lead_lo:+.2f} to {lead_hi:+.2f})."),
    ])
    return


@app.cell
def _(did_2x2, event_study_ols, m7, mo):
    def quiet_violation(violation=0.04):
        df, answer = m7.simulate(trend_violation=violation)
        leads = event_study_ols(df).query("k < -1")
        flagged = int(((leads.lo > 0) | (leads.hi < 0)).sum())
        return flagged, len(leads), did_2x2(df, 13), answer["att"]

    quiet_flagged, quiet_n, quiet_did, quiet_att = quiet_violation()
    mo.md(rf"""
    A sampling note. Every $\delta_k$ is measured against the single reference month, so adding a
    constant to all of them and subtracting it from the rollout regions' $\alpha_i$ barely changes
    the fit. That is one long, correlated direction through 40 parameters. With the default
    diagonal mass matrix this model returns bulk ESS below 400 and R-hat above 1.01. The model is
    right and the geometry is awkward, so the fix is in the sampler: nutpie's low-rank mass
    matrix adaptation. The same weak direction is why each interval is three times wider than
    the ATT's. That is the price of asking 23 questions of the data and not one.

    **Reading it.** The lags show the three-month ramp to full effect. The leads scatter around zero.

    **Why a clean pre-period is not proof.** Three separate reasons:

    1. **It tests the wrong months.** Parallel trends is a claim about the post-period. A reseller
       that starts ramping the same month as the launch leaves the leads flat.
    2. **Low power.** Rerun the simulation with a differential trend of 0.04 points a month:
       {quiet_flagged} of {quiet_n} lead intervals exclude zero, and the DiD estimate is
       {quiet_did:.2f} against a true ATT of {quiet_att:.2f} ({(quiet_did - quiet_att) / quiet_att:.0%} too high). A drift too small to see in the
       leads accumulates over a twelve-month post-period.
    3. **Passing a test changes what you report.** If you only publish analyses whose leads look
       flat, the ones that pass by luck are over-represented, and their estimates are biased in
       the direction of the noise that let them pass.

    So use the leads to look for trouble and report how much drift they can rule out. Do not
    write "parallel trends holds". Write what trend would be needed to explain the result away,
    which Module 12 turns into a sensitivity analysis.

    ## 5. Staggered adoption: where two-way fixed effects goes wrong

    Real rollouts are rarely one date. Now 18 regions adopt in three waves, at months 9, 13 and
    17. The weakest regions go first and benefit most, and the effect keeps growing after launch.
    Everyone's first instinct is the same regression with `plan_live` switched on at each region's
    own date. That is **two-way fixed effects** (TWFE).
    """)
    return


@app.cell
def _(DATA_PATH, has_truth, m7, mo, panel, twfe_ols):
    # With your own data the staggered section runs on your panel. Otherwise it simulates a staggered rollout.
    stag_panel, stag_truth = (panel, None) if DATA_PATH is not None else m7.load(staggered=True, effect_growth=0.10)
    stag_twfe = twfe_ols(stag_panel)
    mo.hstack([
        mo.stat(f"{stag_twfe:+.2f} pts", label="TWFE coefficient on plan_live", caption="One number for the whole rollout"),
        mo.stat(f"{stag_truth['att']:+.2f} pts" if has_truth else "unknown", label="True ATT", caption="Average over all region-months with the plan live"),
        mo.stat(", ".join(f"m{g}: {v:.1f}" for g, v in stag_truth["att_by_cohort"].items()) if has_truth else "unknown",
                label="True ATT by adoption cohort"),
    ], justify="start", gap=2)
    return stag_panel, stag_truth, stag_twfe


@app.cell
def _(plt, stag_panel):
    def twfe_weights_figure(df):
        """TWFE is a weighted sum of outcomes. The weight on each treated cell is its residualised D."""
        wide = df.pivot(index="region", columns="month", values="plan_live").astype(float)
        resid = wide.sub(wide.mean(axis=1), axis=0).sub(wide.mean(axis=0), axis=1) + wide.values.mean()
        weights = resid / (resid.values ** 2).sum()
        adopt = df.groupby("region")["adopt_month"].first()
        fig, ax = plt.subplots(figsize=(8, 3.1))
        colors = ["#2f6fde", "#d9822b", "#101828", "#667085", "#7a5af8", "#12b76a"]
        for j, cohort in enumerate(sorted(c for c in adopt.unique() if c > 0)):
            members = adopt.index[adopt == cohort]
            live = [m for m in wide.columns if m >= cohort]
            ax.plot(live, weights.loc[members, live].mean(axis=0) * len(members), color=colors[j % len(colors)],
                    marker="o", ms=3, label=f"Cohort adopting in month {cohort}")
        ax.axhline(0, color="#667085", lw=1)
        ax.set_xlabel("Month"); ax.set_ylabel("TWFE weight on the cohort-month")
        ax.set_title("Weights TWFE puts on each cohort-month's effect (they sum to 1)", fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    twfe_weights_figure(stag_panel)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    TWFE is still a weighted average of the cohort-month effects, but you did not choose the
    weights. They come from the variance of `plan_live` after removing region and month means.
    The plot shows what that does: the earliest cohort's late months, where the effect is
    **largest**, get the **smallest** weight, close to zero. With fewer never-treated regions those
    weights turn negative.

    The mechanism: once the first cohort has had the plan for a while, TWFE uses it as a
    **control** for later cohorts. Its conversion is still rising because its effect is still
    growing. That rise is subtracted from the later cohorts' gains as if it were market trend.
    These are sometimes called forbidden comparisons: treated versus already-treated.

    TWFE is fine when the effect is one constant: same for every cohort, switching on at once
    and staying flat. Dial the heterogeneity down and watch the bias close.
    """)
    return


@app.cell
def _(mo):
    growth_slider = mo.ui.slider(0.0, 0.2, 0.02, value=0.10, show_value=True,
                                 label="Effect growth per month since adoption")
    cohort_dropdown = mo.ui.dropdown(["Early cohorts benefit more", "All cohorts benefit equally"],
                                     value="Early cohorts benefit more", label="Cohort effects")
    mo.hstack([growth_slider, cohort_dropdown], justify="start", gap=2)
    return cohort_dropdown, growth_slider


@app.cell
def _(cohort_dropdown, growth_slider, m7, mo, np, plt, smf, twfe_ols):
    def cohort_time_ols(df, outcome="conversion"):
        """Saturated version: one effect per (cohort, month) cell, averaged with cell-size weights."""
        cell = np.where(df["plan_live"] == 1, "g" + df["adopt_month"].astype(str) + "_m" + df["month"].astype(str), "none")
        fit = smf.ols(f"{outcome} ~ C(cell, Treatment(reference='none')) + C(region) + C(month)", data=df.assign(cell=cell)).fit()
        effects = fit.params[fit.params.index.str.startswith("C(cell")]
        effects.index = [name.split("[T.")[1].rstrip("]") for name in effects.index]
        sizes = df.assign(cell=cell).query("cell != 'none'").groupby("cell").size()
        return float((effects * sizes.reindex(effects.index)).sum() / sizes.sum())

    def staggered_demo(growth, equal_cohorts):
        cohort_effects = (2.0, 2.0, 2.0) if equal_cohorts else (3.2, 2.0, 0.8)
        df, answer = m7.simulate(staggered=True, effect_growth=growth, cohort_effects=cohort_effects)
        twfe, fixed = twfe_ols(df), cohort_time_ols(df)
        fig, ax = plt.subplots(figsize=(6.5, 2.3))
        ax.barh(["True ATT", "TWFE", "Cohort-by-time effects, aggregated"], [answer["att"], twfe, fixed],
                color=["#101828", "#d9822b", "#2f6fde"])
        ax.axvline(answer["att"], color="#101828", lw=1, ls=":")
        ax.invert_yaxis(); ax.set_xlabel("Estimated ATT, conversion points")
        fig.tight_layout()
        return mo.vstack([fig, mo.md(f"TWFE bias: **{twfe - answer['att']:+.2f}** pts "
                                     f"({(twfe - answer['att']) / answer['att']:+.0%}). Cohort-by-time bias: **{fixed - answer['att']:+.2f}** pts.")])

    staggered_demo(growth_slider.value, cohort_dropdown.value.startswith("All"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The fix: estimate every cohort-by-time effect, then aggregate on purpose

    Give each (cohort $g$, month $t$) cell with the plan live its own effect $\tau_{gt}$:

    $$\mu_{it} = \mu + \alpha_i + \gamma_t + \tau_{g(i),t}\cdot D_{it}, \qquad \tau_{gt} \sim \mathcal N(\mu_\tau, \sigma_\tau)$$

    Now no treated cell can serve as a control: every treated cell has its own parameter, so
    $\alpha_i$ and $\gamma_t$ are learned only from not-yet-treated and never-treated cells. This is
    the idea behind the estimators of Callaway and Sant'Anna, Sun and Abraham, and Wooldridge's
    extended TWFE. They differ in the comparison group and in how they aggregate.

    The hierarchical prior partially pools the cell effects. Each cell has only a handful of
    regions, and pooling steadies the noisy ones without forcing them to be equal. The summary you
    report is a weighted average **you** choose. Here: weight each cell by its number of
    region-months, which gives the ATT over everything treated. Averages by cohort or by months
    since adoption come from the same posterior.
    """)
    return


@app.cell
def _(did_scale, np, pd, pm, stag_panel):
    def cohort_cells(df):
        live = df[df["plan_live"] == 1]
        cells = live.groupby(["adopt_month", "month"]).size().reset_index(name="n")
        cells["event_time"] = cells["month"] - cells["adopt_month"]
        cells["label"] = "g" + cells["adopt_month"].astype(str) + "_m" + cells["month"].astype(str)
        lookup = {(g, m): j for j, (g, m) in enumerate(zip(cells["adopt_month"], cells["month"]))}
        idx = np.array([lookup.get((g, m), 0) for g, m in zip(df["adopt_month"], df["month"])])
        return cells, idx

    stag_cells, stag_cell_idx = cohort_cells(stag_panel)
    stag_regions = sorted(stag_panel["region"].unique())
    stag_months = np.sort(stag_panel["month"].unique())
    stag_y = stag_panel["conversion"].to_numpy()

    with pm.Model(coords={"region": stag_regions, "month": stag_months, "cell": stag_cells["label"].tolist()}) as stag_model:
        stag_baseline = pm.Normal("baseline", stag_y.mean(), 2 * did_scale)
        stag_sigma_region = pm.HalfNormal("sigma_region", did_scale)
        stag_sigma_month = pm.HalfNormal("sigma_month", did_scale)
        stag_region_fx = pm.ZeroSumNormal("region_fx", sigma=stag_sigma_region, dims="region")
        stag_month_fx = pm.ZeroSumNormal("month_fx", sigma=stag_sigma_month, dims="month")
        stag_mu_tau = pm.Normal("mu_tau", 0, did_scale)
        stag_sigma_tau = pm.HalfNormal("sigma_tau", did_scale)
        stag_tau = pm.Normal("tau", stag_mu_tau, stag_sigma_tau, dims="cell")
        stag_sigma = pm.HalfNormal("sigma", did_scale)
        pm.Deterministic("att", pm.math.sum(stag_tau * (stag_cells["n"].to_numpy() / stag_cells["n"].sum())))
        pm.Normal("conversion",
                  stag_baseline + stag_region_fx[pd.Categorical(stag_panel["region"], categories=stag_regions).codes]
                  + stag_month_fx[np.searchsorted(stag_months, stag_panel["month"].to_numpy())]
                  + stag_tau[stag_cell_idx] * stag_panel["plan_live"].to_numpy(),
                  stag_sigma, observed=stag_y)
        stag_prior = pm.sample_prior_predictive(draws=300, random_seed=7)
        stag_idata = pm.sample(draws=1000, chains=4, random_seed=7, progressbar=False)
        stag_idata.update(pm.sample_posterior_predictive(stag_idata, random_seed=7, progressbar=False))
    return stag_cells, stag_idata, stag_prior, stag_y


@app.cell
def _(ck, flat_draws, mo, predictive_figure, stag_idata, stag_prior, stag_y):
    mo.vstack([
        ck.check.diagnostics(stag_idata),
        predictive_figure(flat_draws(stag_prior, "prior_predictive", "conversion"),
                          flat_draws(stag_idata, "posterior_predictive", "conversion"), stag_y, "Conversion, %"),
    ])
    return


@app.cell
def _(has_truth, mo, np, pd, plt, stag_cells, stag_idata, stag_truth, stag_twfe):
    stag_tau_draws = stag_idata["posterior"]["tau"].values.reshape(-1, len(stag_cells))
    stag_att_draws = stag_idata["posterior"]["att"].values.ravel()

    def aggregate(draws, cells, by):
        """Posterior of the cell-size-weighted mean effect within each level of `by`."""
        rows = {}
        for level, group in cells.groupby(by):
            weights = group["n"].to_numpy() / group["n"].sum()
            agg = draws[:, group.index.to_numpy()] @ weights
            rows[level] = {"mean": agg.mean(), "lo89": np.quantile(agg, 0.055), "hi89": np.quantile(agg, 0.945)}
        return pd.DataFrame(rows).T.rename_axis(by)

    stag_by_cohort = aggregate(stag_tau_draws, stag_cells, "adopt_month")
    stag_by_event = aggregate(stag_tau_draws, stag_cells, "event_time")
    if has_truth:
        stag_by_cohort["truth"] = pd.Series(stag_truth["att_by_cohort"])

    def staggered_results_figure(by_event, answer):
        fig, ax = plt.subplots(figsize=(8, 3.0))
        ax.errorbar(by_event.index, by_event["mean"], yerr=[by_event["mean"] - by_event["lo89"], by_event["hi89"] - by_event["mean"]],
                    fmt="o", ms=4, color="#2f6fde", lw=1.2, label="Posterior, aggregated across cohorts")
        if answer is not None:
            ax.plot(answer["att_by_event_time"].index, answer["att_by_event_time"].values, color="#101828", lw=1, label="Truth")
        ax.axhline(0, color="#667085", lw=1)
        ax.set_xlabel("Months since adoption"); ax.set_ylabel("Effect, pts"); ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([
        mo.hstack([
            mo.stat(f"{stag_att_draws.mean():+.2f} pts", label="ATT, cohort-by-time model",
                    caption=f"89% interval {np.quantile(stag_att_draws, 0.055):.2f} to {np.quantile(stag_att_draws, 0.945):.2f}"),
            mo.stat(f"{stag_twfe:+.2f} pts", label="TWFE"),
            mo.stat(f"{stag_truth['att']:+.2f} pts" if has_truth else "unknown", label="True ATT"),
        ], justify="start", gap=2),
        mo.md("**By adoption cohort** (posterior mean, 89% interval, truth):"),
        stag_by_cohort.round(2),
        staggered_results_figure(stag_by_event, stag_truth if has_truth else None),
        mo.md("""
    The aggregated ATT recovers the truth and TWFE is about a third too low. The by-cohort table is
    the more useful output for a rollout decision: the regions that went last gained least. Note
    what the event-time plot mixes. Long horizons are only observed for the earliest cohort, so
    the right end of that curve is "the first cohort's late effect", not "what any region gets after
    15 months". Aggregation hides composition unless you look.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Synthetic control: one treated unit and no parallel trends

    New case, same company. Northwind launched the Team plan in a **single** region, UK-London,
    and the CFO wants the effect on **new ARR** over the following year. Fifteen other regions
    never got it.

    DiD with one treated unit needs London's untreated path to run parallel to the donor average.
    It does not. Regional ARR is driven by a few shared forces (overall growth, seasonality, a
    macro cycle) and every region loads on them differently. London loads heavily on growth, so it
    was pulling away from the average before the launch and would have kept doing so.

    **Synthetic control** replaces "the average control" with a weighted average of donors,
    chosen so that the weighted donor tracks the treated region over a long pre-period. If
    London's loadings are a mix of some donors' loadings, the same mix reproduces London's
    response to shocks nobody measured, including the ones after launch.
    """)
    return


@app.cell
def _(mo):
    # Bring your own data for this section: a region-by-month panel with the columns in m7.SC_SCHEMA
    # (region, month, treated_region, post, new_arr) and exactly one treated region.
    SC_PATH = None
    mo.md("`SC_PATH = None` → using the simulated single-region launch.") if SC_PATH is None else mo.md(f"Using your data: `{SC_PATH}`")
    return (SC_PATH,)


@app.cell
def _(SC_PATH, m7):
    sc_panel, sc_truth = m7.load_sc(SC_PATH)
    sc_has_truth = sc_truth is not None
    sc_wide = sc_panel.pivot(index="month", columns="region", values="new_arr")
    sc_treated_name = sc_panel.loc[sc_panel.treated_region == 1, "region"].iloc[0]
    sc_donors = [name for name in sc_wide.columns if name != sc_treated_name]
    sc_post = sc_panel.groupby("month")["post"].first().to_numpy().astype(bool)
    sc_y = sc_wide[sc_treated_name].to_numpy()
    sc_X = sc_wide[sc_donors].to_numpy()
    sc_months = sc_wide.index.to_numpy()
    return (
        sc_X,
        sc_donors,
        sc_has_truth,
        sc_months,
        sc_post,
        sc_treated_name,
        sc_truth,
        sc_y,
    )


@app.cell
def _(ck, m7, mo, plt, sc_X, sc_has_truth, sc_months, sc_post, sc_treated_name, sc_truth, sc_y):
    def sc_data_figure():
        fig, ax = plt.subplots(figsize=(8, 3.3))
        ax.plot(sc_months, sc_X, color="#c9d6ee", lw=0.8)
        ax.plot(sc_months, sc_X.mean(axis=1), color="#667085", lw=1.6, label="Donor average")
        ax.plot(sc_months, sc_y, color="#2f6fde", lw=1.8, label=f"{sc_treated_name} (treated)")
        ax.axvline(sc_months[sc_post][0] - 0.5, color="#101828", lw=1)
        ax.set_xlabel("Month"); ax.set_ylabel("New ARR, $k"); ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    sc_did_monthly = (sc_y[sc_post].mean() - sc_y[~sc_post].mean()) - (sc_X[sc_post].mean() - sc_X[~sc_post].mean())
    sc_did_cumulative = sc_did_monthly * sc_post.sum()
    mo.vstack([
        mo.hstack([ck.dags.draw(m7.SC_DAG, latent=m7.SC_LATENT, treatment="plan_live", outcome="treated_new_arr", figsize=(6.2, 3.3)),
                   sc_data_figure()], widths=[1, 1.3]),
        mo.hstack([
            mo.stat(f"${sc_did_cumulative:,.0f}k", label="DiD: cumulative new ARR effect", caption="Treated vs donor average"),
            mo.stat(f"${sc_truth['cumulative']:,.0f}k" if sc_has_truth else "unknown", label="True cumulative effect", caption="Over the post-launch months"),
        ], justify="start", gap=2),
    ])
    return (sc_did_cumulative,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    DiD roughly doubles the true effect. It credits the launch with growth London would have had anyway.

    **Query.** Cumulative new ARR in London over the 12 post-launch months, minus what London
    would have booked without the plan.

    **Model.** In the DAG, `global_factors` and `region_loadings` are latent. Region and month
    effects that merely add cannot absorb them, because loadings multiply factors.

    **Identify.** The effect is identified if (a) some fixed convex combination of donors
    reproduces London's untreated path, before and after launch; (b) donors are unaffected by
    London's launch (no spillover, no deals moving across borders); (c) no anticipation; (d) nothing
    else hit London alone at launch. Only (a) is partly checkable, through pre-period fit. A long
    pre-period matters: fitting 15 weights to 12 months can match noise.

    **Estimate.** The Bayesian version is short:

    $$y^{\text{London}}_t \sim \mathcal N\Big(\sum_j w_j\, y^{\text{donor } j}_t,\ \sigma\Big)\ \text{for pre-launch } t,
    \qquad w \sim \text{Dirichlet}(a, \dots, a)$$

    The Dirichlet keeps the weights non-negative and summing to one, so the synthetic region
    interpolates between donors and never extrapolates beyond them. The concentration $a$ is a
    real modelling choice. $a = 1$ is uniform on the simplex and pulls toward spreading weight
    over all donors, which is toward the donor average and DiD. $a < 1$ says "I expect a few
    donors to matter", which is the classical synthetic control's behaviour. We use $a = 0.3$ and
    check sensitivity to it below.
    """)
    return


@app.cell
def _(np, pm, sc_X, sc_donors, sc_post, sc_y):
    def fit_synthetic_control(concentration, seed=7):
        with pm.Model(coords={"donor": sc_donors}) as model:
            donors = pm.Data("donors", sc_X[~sc_post])
            weights = pm.Dirichlet("weights", a=np.full(len(sc_donors), concentration), dims="donor")
            sigma = pm.HalfNormal("sigma", sc_y[~sc_post].std())
            mu = pm.math.dot(donors, weights)
            pm.Normal("new_arr", mu, sigma, observed=sc_y[~sc_post], shape=mu.shape)
            prior = pm.sample_prior_predictive(draws=300, random_seed=seed)
            idata = pm.sample(draws=2000, chains=4, target_accept=0.95, random_seed=seed, progressbar=False)
            idata.update(pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False))
            # Counterfactual: feed in every month's donor values and predict the treated region.
            pm.set_data({"donors": sc_X})
            path = pm.sample_posterior_predictive(idata, var_names=["new_arr"], predictions=True,
                                                  random_seed=seed, progressbar=False)
        return prior, idata, path["predictions"]["new_arr"].values.reshape(-1, len(sc_y))

    sc_prior, sc_idata, sc_counterfactual = fit_synthetic_control(0.3)
    sc_gap_draws = sc_y[None, :] - sc_counterfactual      # (posterior draw, month): observed minus synthetic
    return fit_synthetic_control, sc_counterfactual, sc_gap_draws, sc_idata, sc_prior


@app.cell
def _(ck, flat_draws, mo, np, plt, sc_idata, sc_months, sc_post, sc_prior, sc_y):
    def sc_fit_figure():
        """With 36 observations a histogram says little, so check the pre-launch path month by month."""
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.0), sharey=True)
        panels = [("Prior predictive: synthetic paths the prior allows", flat_draws(sc_prior, "prior_predictive", "new_arr")),
                  ("Posterior predictive: pre-launch fit", flat_draws(sc_idata, "posterior_predictive", "new_arr"))]
        for ax, (title, draws) in zip(axes, panels):
            lo, hi = np.quantile(draws, [0.055, 0.945], axis=0)
            ax.fill_between(sc_months[~sc_post], lo, hi, color="#c9d6ee", label="89% predictive band")
            ax.plot(sc_months[~sc_post], sc_y[~sc_post], color="#101828", lw=1.4, label="Observed")
            ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("Month")
        axes[0].set_ylabel("New ARR, $k"); axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    sc_pp = flat_draws(sc_idata, "posterior_predictive", "new_arr")
    sc_pre_coverage = float(((sc_y[~sc_post] >= np.quantile(sc_pp, 0.055, axis=0)) & (sc_y[~sc_post] <= np.quantile(sc_pp, 0.945, axis=0))).mean())
    mo.vstack([
        ck.check.diagnostics(sc_idata),
        sc_fit_figure(),
        mo.md(f"The 89% posterior predictive band covers **{sc_pre_coverage:.0%}** of the pre-launch months."),
    ])
    return


@app.cell
def _(mo, np, plt, sc_counterfactual, sc_did_cumulative, sc_donors, sc_gap_draws, sc_has_truth, sc_idata, sc_months, sc_post, sc_truth, sc_y):
    LAUNCH_COST = 90.0   # $k: assumed one-off cost of launching the plan in a region. Replace with yours.
    sc_cumulative = sc_gap_draws[:, sc_post].sum(axis=1)

    def sc_results_figure():
        fig, (ax_path, ax_cum, ax_w) = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
        lo, hi = np.quantile(sc_counterfactual, [0.055, 0.945], axis=0)
        ax_path.fill_between(sc_months, lo, hi, color="#c9d6ee", label="Synthetic, 89% predictive band")
        ax_path.plot(sc_months, sc_counterfactual.mean(axis=0), color="#2f6fde", lw=1.2, label="Synthetic, posterior mean")
        ax_path.plot(sc_months, sc_y, color="#101828", lw=1.6, label="Observed")
        if sc_has_truth:
            ax_path.plot(sc_months, sc_truth["y0"].values, color="#d9822b", ls="--", lw=1, label="True Y(0)")
        ax_path.axvline(sc_months[sc_post][0] - 0.5, color="#101828", lw=1)
        ax_path.set_xlabel("Month"); ax_path.set_ylabel("New ARR, $k"); ax_path.legend(fontsize=7, frameon=False)
        ax_cum.hist(sc_cumulative, bins=50, color="#c9d6ee")
        if sc_has_truth:
            ax_cum.axvline(sc_truth["cumulative"], color="#101828", lw=1.5, label="Truth")
        ax_cum.axvline(sc_did_cumulative, color="#d9822b", lw=1.5, ls=":", label="DiD")
        ax_cum.set_xlabel("Cumulative effect, $k"); ax_cum.set_yticks([]); ax_cum.legend(fontsize=7, frameon=False)
        w = sc_idata["posterior"]["weights"].values.reshape(-1, len(sc_donors))
        order = np.argsort(w.mean(axis=0))
        ax_w.barh(np.array(sc_donors)[order], w.mean(axis=0)[order], color="#2f6fde",
                  xerr=[w.mean(axis=0)[order] - np.quantile(w, 0.055, axis=0)[order], np.quantile(w, 0.945, axis=0)[order] - w.mean(axis=0)[order]],
                  error_kw={"lw": 0.8})
        if sc_has_truth:
            ax_w.plot(sc_truth["weights"].reindex(sc_donors).values[order], np.arange(len(order)), "D", ms=4, color="#101828", label="True mix")
            ax_w.legend(fontsize=7, frameon=False)
        ax_w.tick_params(axis="y", labelsize=7); ax_w.set_xlabel("Donor weight")
        fig.tight_layout()
        return fig

    mo.vstack([
        sc_results_figure(),
        mo.hstack([
            mo.stat(f"${sc_cumulative.mean():,.0f}k", label="Cumulative new ARR effect, posterior mean",
                    caption=f"89% interval {np.quantile(sc_cumulative, 0.055):,.0f} to {np.quantile(sc_cumulative, 0.945):,.0f}"),
            mo.stat(f"${sc_truth['cumulative']:,.0f}k" if sc_has_truth else "unknown", label="True cumulative effect"),
            mo.stat(f"{(sc_cumulative > LAUNCH_COST).mean():.0%}", label=f"P(effect exceeds the ${LAUNCH_COST:.0f}k launch cost)"),
        ], justify="start", gap=2),
        mo.md("""
    The posterior predictive check **is** the pre-period fit: the synthetic region tracks London
    before launch, then the paths separate. The cumulative effect is a sum over months of observed
    minus counterfactual, computed draw by draw, so its interval carries both weight uncertainty
    and month-to-month noise. The weights concentrate on the right donors without matching the
    true mix exactly. That is normal. Several mixes fit the pre-period almost equally well, and
    the counterfactual path is better identified than any individual weight. Do not interpret
    single weights.

    What the interval leaves out: the chance that no convex mix of donors is right, and any
    drift in the loadings after launch. It is conditional on the identifying assumptions, like
    every interval in this course.
    """),
    ])
    return (sc_cumulative,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Refute: prior sensitivity and placebo-in-space

    Two checks. **Prior sensitivity:** refit with a uniform Dirichlet ($a=1$). If the answer
    moves a lot, the pre-period is not informative enough to choose the weights and the prior is
    doing the work. **Placebo-in-space:** pretend each donor was the treated region, build its
    synthetic control from the remaining donors, and compute its "effect". No donor launched
    anything, so these gaps show how large an effect the method produces from nothing. London
    should stand out. For speed the placebos use the posterior mode under a flat prior, which is
    constrained least squares.
    """)
    return


@app.cell
def _(fit_synthetic_control, nnls, np, sc_X, sc_post, sc_y):
    def simplex_least_squares(y, X):
        """Non-negative weights that sum to one, by NNLS with a heavily weighted sum-to-one row."""
        big = 1e3 * np.abs(X).max()
        weights, _ = nnls(np.vstack([X, big * np.ones(X.shape[1])]), np.append(y, big))
        return weights / weights.sum()

    def placebo_gaps():
        gaps = {}
        for j in range(sc_X.shape[1]):
            others = np.delete(sc_X, j, axis=1)
            w = simplex_least_squares(sc_X[~sc_post, j], others[~sc_post])
            gaps[j] = sc_X[:, j] - others @ w
        treated_gap = sc_y - sc_X @ simplex_least_squares(sc_y[~sc_post], sc_X[~sc_post])
        return treated_gap, np.column_stack([gaps[j] for j in range(sc_X.shape[1])])

    sc_treated_gap, sc_placebo_gaps = placebo_gaps()
    sc_flat_prior, sc_flat_idata, sc_flat_counterfactual = fit_synthetic_control(1.0)
    sc_flat_cumulative = (sc_y[None, :] - sc_flat_counterfactual)[:, sc_post].sum(axis=1)
    return sc_flat_cumulative, sc_flat_idata, sc_placebo_gaps, sc_treated_gap, simplex_least_squares


@app.cell
def _(ck, mo, np, plt, sc_cumulative, sc_flat_cumulative, sc_flat_idata, sc_has_truth, sc_months, sc_placebo_gaps, sc_post, sc_treated_gap, sc_truth):
    def rmspe_ratio(gap):
        return np.sqrt((gap[sc_post] ** 2).mean()) / np.sqrt((gap[~sc_post] ** 2).mean())

    sc_ratio_treated = rmspe_ratio(sc_treated_gap)
    sc_ratio_placebos = np.array([rmspe_ratio(sc_placebo_gaps[:, j]) for j in range(sc_placebo_gaps.shape[1])])
    sc_rank = 1 + int((sc_ratio_placebos >= sc_ratio_treated).sum())

    def refutation_figure():
        fig, (ax_gap, ax_prior) = plt.subplots(1, 2, figsize=(10.5, 3.2))
        ax_gap.plot(sc_months, sc_placebo_gaps, color="#c9d6ee", lw=0.9)
        ax_gap.plot(sc_months, sc_treated_gap, color="#101828", lw=1.8, label="Treated region")
        ax_gap.axhline(0, color="#667085", lw=1); ax_gap.axvline(sc_months[sc_post][0] - 0.5, color="#101828", lw=1)
        ax_gap.set_xlabel("Month"); ax_gap.set_ylabel("Observed minus synthetic, $k")
        ax_gap.set_title("Placebo-in-space: each donor as a fake treated unit", fontsize=10, loc="left")
        ax_gap.legend(fontsize=8, frameon=False)
        ax_prior.hist(sc_cumulative, bins=50, alpha=0.7, color="#2f6fde", label="Dirichlet a = 0.3")
        ax_prior.hist(sc_flat_cumulative, bins=50, alpha=0.6, color="#d9822b", label="Dirichlet a = 1")
        if sc_has_truth:
            ax_prior.axvline(sc_truth["cumulative"], color="#101828", lw=1.5, label="Truth")
        ax_prior.set_xlabel("Cumulative effect, $k"); ax_prior.set_yticks([])
        ax_prior.set_title("Prior sensitivity", fontsize=10, loc="left"); ax_prior.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([
        mo.md("Diagnostics for the $a = 1$ refit:"),
        ck.check.diagnostics(sc_flat_idata),
        refutation_figure(),
        mo.md(f"""
    **Placebo-in-space.** The ratio of post-launch to pre-launch RMSPE is **{sc_ratio_treated:.1f}** for the treated
    region. Its rank among all {len(sc_ratio_placebos) + 1} regions is **{sc_rank}**. With {len(sc_ratio_placebos)} donors
    the smallest achievable permutation p-value is 1/{len(sc_ratio_placebos) + 1} = {1 / (len(sc_ratio_placebos) + 1):.3f}. The
    placebo test answers "is this gap unusual for this method on this data". It says nothing about bias shared by all regions.

    **Prior sensitivity.** With $a = 1$ the posterior mean moves from ${sc_cumulative.mean():,.0f}k to
    ${sc_flat_cumulative.mean():,.0f}k (89% interval {np.quantile(sc_flat_cumulative, 0.055):,.0f} to
    {np.quantile(sc_flat_cumulative, 0.945):,.0f}). The uniform prior spreads weight onto slow-growing
    donors, the synthetic London grows too slowly, and the effect is overstated, in the direction of DiD.
    The shift is larger than the posterior's own standard deviation. Report that. An honest summary is
    "between roughly $120k and $190k, depending on how sparse we believe the donor mix is", and both
    answers are far from the DiD figure.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How much pre-period is enough?

    Synthetic control stands on pre-period fit. Shorten the pre-period or raise the noise and
    watch the estimate wander. (Constrained least squares again, so it redraws instantly.
    Each setting is a fresh simulated history with the same true effect.)
    """)
    return


@app.cell
def _(mo):
    sc_pre_slider = mo.ui.slider(8, 60, 4, value=36, show_value=True, label="Pre-launch months")
    sc_noise_slider = mo.ui.slider(0.5, 8.0, 0.5, value=2.0, show_value=True, label="Month-to-month noise, $k")
    sc_seed_slider = mo.ui.slider(1, 20, 1, value=11, show_value=True, label="Simulated history (seed)")
    mo.hstack([sc_pre_slider, sc_noise_slider, sc_seed_slider], justify="start", gap=2)
    return sc_noise_slider, sc_pre_slider, sc_seed_slider


@app.cell
def _(m7, mo, plt, sc_noise_slider, sc_pre_slider, sc_seed_slider, simplex_least_squares):
    def pre_period_demo(n_pre, noise, seed):
        df, answer = m7.simulate_sc(n_pre=n_pre, noise=noise, seed=seed)
        wide = df.pivot(index="month", columns="region", values="new_arr")
        name = answer["params"]["treated_name"]
        y, X = wide[name].to_numpy(), wide.drop(columns=name).to_numpy()
        pre = wide.index.to_numpy() <= n_pre
        synthetic = X @ simplex_least_squares(y[pre], X[pre])
        estimate = (y - synthetic)[~pre].sum()
        fig, ax = plt.subplots(figsize=(8, 3.0))
        ax.plot(wide.index, y, color="#101828", lw=1.6, label="Observed")
        ax.plot(wide.index, synthetic, color="#2f6fde", lw=1.3, label="Synthetic")
        ax.plot(wide.index, answer["y0"].values, color="#d9822b", ls="--", lw=1, label="True Y(0)")
        ax.axvline(n_pre + 0.5, color="#101828", lw=1)
        ax.set_xlabel("Month"); ax.set_ylabel("New ARR, $k"); ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return mo.vstack([fig, mo.md(
            f"Synthetic control: **${estimate:,.0f}k**. DiD: **${answer['naive_did'] * 12:,.0f}k**. "
            f"Truth: **${answer['cumulative']:,.0f}k**.")])

    pre_period_demo(sc_pre_slider.value, sc_noise_slider.value, sc_seed_slider.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Step through a few seeds at 12 pre-launch months, then at 48. Short pre-periods give a good
    in-sample fit and a poor counterfactual: the weights match noise. Also notice the direction
    of the misses. London is at the edge of the donor pool on growth, so any weight that leaks to
    an average donor makes the synthetic grow too slowly and the effect look too big. Across
    seeds 1 to 20 the estimate is too high by about $28k on average with 12 pre-launch months,
    $18k with 36 and $8k with 48, against a truth of $147k. The default history (seed 11) is one
    of the kinder ones. A treated unit near the edge of the donors' range is the hard case for
    this method, and a treated unit outside it is not a case for this method at all.

    ## 7. Real data: does firing the coach mid-season fix the offense?

    Everything from here to the end of the section is **real** NFL play-by-play (nflverse),
    regular seasons 2022 and 2023. The `coach` column names the head coach for each team in each
    game. Six teams changed head coach mid-season in those two years. The unit is a team-season,
    time is the game, the outcome is the offense's EPA per play in that game, and the "treatment"
    is playing under the replacement coach.

    This is a staggered design (each firing has its own date) with 58 never-treated team-seasons,
    so the machinery of section 5 applies. The identification problem is different, and worse.
    """)
    return


@app.cell
def _(ck, np):
    def build_nfl_games(seasons=(2022, 2023)):
        pbp = ck.nfl.load_pbp(seasons)
        plays = pbp[(pbp["season_type"] == "REG") & pbp["play_type"].isin(["pass", "run"])
                    & pbp["epa"].notna() & pbp["posteam"].notna()]
        games = plays.groupby(["season", "week", "posteam", "defteam", "posteam_type", "coach"], as_index=False).agg(
            epa=("epa", "mean"), plays=("epa", "size"))
        games["unit"] = games["posteam"] + " " + games["season"].astype(str)
        games["opp_unit"] = games["defteam"] + " " + games["season"].astype(str)
        games = games.sort_values(["unit", "week"]).reset_index(drop=True)
        games["new_coach"] = (games["coach"] != games.groupby("unit")["coach"].transform("first")).astype(int)
        games["game_no"] = games.groupby("unit").cumcount()
        first_game = games[games["new_coach"] == 1].groupby("unit")["game_no"].min()
        games["fired"] = games["unit"].isin(first_game.index).astype(int)
        games["rel_game"] = np.where(games["fired"] == 1, games["game_no"] - games["unit"].map(first_game), np.nan)
        return games

    nfl_games = build_nfl_games()
    nfl_cases = (nfl_games[nfl_games.fired == 1].groupby("unit").agg(
        fired_coach=("coach", "first"), replacement=("coach", "last"),
        first_week_new_coach=("week", lambda w: int(w[nfl_games.loc[w.index, "new_coach"] == 1].min())),
        games_before=("new_coach", lambda s: int((s == 0).sum())), games_after=("new_coach", "sum")).reset_index())
    nfl_cases
    return nfl_cases, nfl_games


@app.cell
def _(ck, mo, nfl_games, plt):
    NFL_DAG = [
        ("roster_quality", "recent_epa"), ("roster_quality", "later_epa"),
        ("luck", "recent_epa"), ("recent_epa", "coach_fired"),
        ("coach_fired", "qb_or_playcaller_change"), ("qb_or_playcaller_change", "later_epa"),
        ("coach_fired", "later_epa"),
    ]

    def dip_figure(games):
        fired = games[games.fired == 1]
        by_rel = fired.groupby("rel_game")["epa"].agg(["mean", "size"])
        by_rel = by_rel[by_rel["size"] >= 4]
        league = games.loc[games.fired == 0, "epa"].mean()
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        ax.bar(by_rel.index, by_rel["mean"], color=["#d9822b" if k in (-2, -1) else "#2f6fde" if k >= 0 else "#667085" for k in by_rel.index])
        ax.axhline(league, color="#101828", lw=1, ls=":", label="League average, other teams")
        ax.axvline(-0.5, color="#101828", lw=1)
        ax.set_xlabel("Games since the coaching change"); ax.set_ylabel("Offense EPA/play, fired teams")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    mo.hstack([ck.dags.draw(NFL_DAG, latent=["roster_quality", "luck"], treatment="coach_fired", outcome="later_epa", figsize=(6.4, 3.6)),
               dip_figure(nfl_games)], widths=[1.1, 1])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Query.** For teams that fired their coach mid-season, how much did offensive EPA per play
    change because of the firing (an ATT)?

    **Model.** In the pricing case, selection was on a stable level and differencing removed it.
    Here owners fire coaches **after a bad run**. `recent_epa` is partly `roster_quality`, which
    persists, and partly `luck`, which does not. Selecting on a low `recent_epa` selects on bad
    luck. Luck then reverts whether or not anyone is fired.

    The bar chart is the six teams' average by game relative to the change. The two games before
    the firing (orange) are far below the same teams' earlier form. Labour economists call this
    Ashenfelter's dip. It is the anticipation knob from section 2 in real data, with a different
    cause: the dip does not come from people reacting to the treatment, the treatment comes from the dip.

    **Identify.** Plain DiD uses all pre-firing games as the baseline. The dip drags that baseline
    down, the rebound looks like an effect, and parallel trends fails by construction. Two partial repairs:

    1. Give the two pre-firing games their own coefficients so they stop contaminating the baseline.
       The baseline becomes the team's form up to three games before the change.
    2. Compare with teams that had an equally bad two-game run and kept their coach (below).

    Neither repair separates the coach from what changes with him. In these cases the replacement
    usually came with a new play-caller, a new quarterback, or both. The estimand is the effect of
    "the firing and everything bundled with it", and it is identified only if the owner's decision
    used no information about the team's future beyond what the recent results show. That is not
    testable here.

    **Estimate.** Team-season offense effects, opponent-defense effects, week effects, home field,
    the two dip coefficients, and one post-change effect per case with partial pooling:

    $$\text{EPA}_{ig} \sim \mathcal N\big(\mu + \text{off}_i + \text{def}_{o(i,g)} + \gamma_{w} + \beta\,\text{home} + d_{-2} + d_{-1} + \tau_i\,\text{new coach}_{ig},\ \sigma\big),
    \qquad \tau_i \sim \mathcal N(\mu_\tau, \sigma_\tau)$$

    Game-level EPA per play has a standard deviation near 0.17, and good and bad offenses differ by
    about 0.1, so the priors are on that scale.
    """)
    return


@app.cell
def _(nfl_cases, nfl_games, np, pd, pm):
    nfl_units = sorted(nfl_games["unit"].unique())
    nfl_case_names = nfl_cases["unit"].tolist()
    nfl_week_labels = sorted((nfl_games["season"].astype(str) + "-w" + nfl_games["week"].astype(str).str.zfill(2)).unique())
    nfl_epa = nfl_games["epa"].to_numpy()

    def nfl_design(games):
        week_label = games["season"].astype(str) + "-w" + games["week"].astype(str).str.zfill(2)
        return {
            "unit": pd.Categorical(games["unit"], categories=nfl_units).codes,
            "opp": pd.Categorical(games["opp_unit"], categories=nfl_units).codes,
            "week": pd.Categorical(week_label, categories=nfl_week_labels).codes,
            "case": np.array([nfl_case_names.index(u) if u in nfl_case_names else 0 for u in games["unit"]]),
            "post": games["new_coach"].to_numpy().astype(float),
            "lead2": (games["rel_game"] == -2).to_numpy().astype(float),
            "lead1": (games["rel_game"] == -1).to_numpy().astype(float),
            "home": (games["posteam_type"] == "home").to_numpy().astype(float),
        }

    nfl_x = nfl_design(nfl_games)
    with pm.Model(coords={"unit": nfl_units, "week": nfl_week_labels, "case": nfl_case_names, "lead": ["two games before", "one game before"]}) as nfl_model:
        nfl_base = pm.Normal("base", 0, 0.2)
        nfl_sigma_off = pm.HalfNormal("sigma_offense", 0.15)
        nfl_sigma_def = pm.HalfNormal("sigma_defense", 0.15)
        nfl_sigma_week = pm.HalfNormal("sigma_week", 0.1)
        nfl_offense = pm.ZeroSumNormal("offense", sigma=nfl_sigma_off, dims="unit")
        nfl_defense = pm.ZeroSumNormal("defense", sigma=nfl_sigma_def, dims="unit")
        # Week effects are tiny, so the non-centred form samples better than the centred one.
        nfl_week_fx = nfl_sigma_week * pm.ZeroSumNormal("week_z", sigma=1, dims="week")
        nfl_home = pm.Normal("home", 0, 0.1)
        nfl_dip = pm.Normal("dip", 0, 0.15, dims="lead")
        nfl_mu_tau = pm.Normal("mu_tau", 0, 0.15)
        nfl_sigma_tau = pm.HalfNormal("sigma_tau", 0.1)
        nfl_tau_z = pm.Normal("tau_z", 0, 1, dims="case")
        nfl_tau = pm.Deterministic("tau", nfl_mu_tau + nfl_sigma_tau * nfl_tau_z, dims="case")
        nfl_sigma = pm.HalfNormal("sigma", 0.3)
        pm.Normal("epa",
                  nfl_base + nfl_offense[nfl_x["unit"]] + nfl_defense[nfl_x["opp"]] + nfl_week_fx[nfl_x["week"]]
                  + nfl_home * nfl_x["home"] + nfl_dip[0] * nfl_x["lead2"] + nfl_dip[1] * nfl_x["lead1"]
                  + nfl_tau[nfl_x["case"]] * nfl_x["post"],
                  nfl_sigma, observed=nfl_epa)
        nfl_prior = pm.sample_prior_predictive(draws=300, random_seed=7)
        nfl_idata = pm.sample(draws=1000, chains=4, target_accept=0.95, random_seed=7, progressbar=False)
        nfl_idata.update(pm.sample_posterior_predictive(nfl_idata, random_seed=7, progressbar=False))
    return nfl_case_names, nfl_epa, nfl_idata, nfl_prior


@app.cell
def _(ck, flat_draws, mo, nfl_epa, nfl_idata, nfl_prior, predictive_figure):
    mo.vstack([
        ck.check.diagnostics(nfl_idata),
        predictive_figure(flat_draws(nfl_prior, "prior_predictive", "epa"),
                          flat_draws(nfl_idata, "posterior_predictive", "epa"), nfl_epa, "Offense EPA per play, one game"),
    ])
    return


@app.cell
def _(nfl_games, np, pd):
    def naive_case_did(games, unit, drop_last=0):
        """2x2 DiD for one fired team against that season's teams that kept their coach."""
        team = games[games.unit == unit]
        week = int(team.loc[team.new_coach == 1, "week"].min())
        controls = games[(games.season == team.season.iloc[0]) & (games.fired == 0)]
        team_pre = team[(team.new_coach == 0) & (team.rel_game < -drop_last)]
        return ((team.loc[team.new_coach == 1, "epa"].mean() - team_pre["epa"].mean())
                - (controls.loc[controls.week >= week, "epa"].mean() - controls.loc[controls.week < week, "epa"].mean()))

    def rebound_table(games, min_early=3, min_later=4):
        """For every team-season and every candidate game j: form before the last two games
        (early), form in the last two games (recent) and form from game j on (later)."""
        rows = []
        for unit, team in games.groupby("unit"):
            epa = team["epa"].to_numpy()
            fired_at = int(team["new_coach"].to_numpy().argmax()) if team["fired"].iloc[0] == 1 else None
            candidates = [fired_at] if fired_at is not None else range(2 + min_early, len(epa) - min_later + 1)
            for j in candidates:
                if j >= 2 + min_early:
                    rows.append({"unit": unit, "game": j, "fired": int(fired_at is not None),
                                 "early": epa[:j - 2].mean(), "recent": epa[j - 2:j].mean(), "later": epa[j:].mean()})
        return pd.DataFrame(rows)

    def fit_rebound(table):
        """Among teams that kept their coach: later form predicted from early and recent form."""
        kept = table[table.fired == 0]
        coefs, *_ = np.linalg.lstsq(np.c_[np.ones(len(kept)), kept["early"], kept["recent"]], kept["later"], rcond=None)
        predicted = coefs[0] + coefs[1] * table["early"] + coefs[2] * table["recent"]
        return coefs, table.assign(predicted=predicted, excess=table["later"] - predicted)

    nfl_rebound_coefs, nfl_rebound = fit_rebound(rebound_table(nfl_games))
    return naive_case_did, nfl_rebound, nfl_rebound_coefs


@app.cell
def _(mo, naive_case_did, nfl_case_names, nfl_games, nfl_idata, nfl_rebound, nfl_rebound_coefs, np, pd, plt):
    nfl_tau_draws = nfl_idata["posterior"]["tau"].values.reshape(-1, len(nfl_case_names))
    nfl_mu_tau_draws = nfl_idata["posterior"]["mu_tau"].values.ravel()
    nfl_dip_draws = nfl_idata["posterior"]["dip"].values.reshape(-1, 2)
    nfl_table = pd.DataFrame({
        "naive 2x2 DiD": [naive_case_did(nfl_games, u) for u in nfl_case_names],
        "model: posterior mean": nfl_tau_draws.mean(axis=0),
        "lo89": np.quantile(nfl_tau_draws, 0.055, axis=0),
        "hi89": np.quantile(nfl_tau_draws, 0.945, axis=0),
    }, index=nfl_case_names).round(3)
    nfl_fired_points = nfl_rebound[nfl_rebound.fired == 1]
    nfl_kept_points = nfl_rebound[nfl_rebound.fired == 0]

    def rebound_figure():
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.scatter(nfl_kept_points["predicted"], nfl_kept_points["later"], s=6, color="#c9d6ee",
                   label="Teams that kept their coach (every candidate game)")
        grid = np.array([nfl_rebound["predicted"].min(), nfl_rebound["predicted"].max()])
        ax.plot(grid, grid, color="#667085", lw=1.4, label="Later form = what earlier and recent form predict")
        ax.scatter(nfl_fired_points["predicted"], nfl_fired_points["later"], s=40, color="#d9822b", zorder=3,
                   label="Teams that fired their coach")
        for row in nfl_fired_points.itertuples():
            ax.annotate(row.unit, (row.predicted, row.later), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("Predicted EPA/play for the rest of the season, from form before the change")
        ax.set_ylabel("Actual EPA/play, rest of season")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([
        nfl_table,
        mo.hstack([
            mo.stat(f"{nfl_mu_tau_draws.mean():+.3f}", label="Average effect of a mid-season change, EPA/play",
                    caption=f"89% interval {np.quantile(nfl_mu_tau_draws, 0.055):+.3f} to {np.quantile(nfl_mu_tau_draws, 0.945):+.3f}"),
            mo.stat(f"{nfl_mu_tau_draws.mean() * 62:+.1f} pts/game", label="Same, in expected points per game", caption="at about 62 offensive plays a game"),
            mo.stat(f"{nfl_dip_draws[:, 1].mean():+.3f}", label="Dip in the last game before the firing",
                    caption=f"89% interval {np.quantile(nfl_dip_draws[:, 1], 0.055):+.3f} to {np.quantile(nfl_dip_draws[:, 1], 0.945):+.3f}"),
            mo.stat(f"{(nfl_mu_tau_draws > 0).mean():.0%}", label="P(average effect > 0)"),
        ], justify="start", gap=1.5),
        rebound_figure(),
        mo.md(f"""
    **What the real data says.**

    - The **dip is real**: the two games before a firing are about 0.16 and 0.19 EPA per play below
      the same team's earlier form, and both intervals exclude zero. That is roughly ten to twelve
      expected points a game, on teams that were already below average.
    - The naive 2x2 DiD credits some changes with large gains (Carolina 2022, Denver 2022). Once the
      dip is taken out of the baseline, **no case has an interval that excludes zero**, and the pooled
      average is slightly negative with an interval that comfortably spans zero.
    - The scatter is a second design. For every team that **kept** its coach, and every point in its
      season, regress the rest-of-season EPA on form before the last two games and form in the last two.
      The coefficients are {nfl_rebound_coefs[1]:.2f} on earlier form and {nfl_rebound_coefs[2]:.2f} on the last two games:
      most of a terrible fortnight does not carry forward. The fired teams' later form
      averages {nfl_fired_points['excess'].mean():+.3f} EPA per play relative to that prediction, against a spread of
      {nfl_kept_points['excess'].std():.3f} among teams that kept their coach. This comparison conditions on the recent
      past and does not need parallel trends. It needs no unmeasured reason for the firing that also predicts
      the future. Two designs with different assumptions agree here, which is worth more than either alone.

    **What this licenses.** "Offenses improved after the firing" is true and is rung 1. "The firing
    improved the offense" is not supported: the rebound is what mean reversion alone predicts. The
    data also cannot show the firing did nothing. Six cases and a game-to-game standard deviation of
    0.15 leave an interval for the average effect that runs from about −0.09 to +0.04 EPA per play,
    which is −5 to +2 points a game. The honest summary is an interval centred near zero and too
    wide to rule out effects a front office would care about.

    **What is not identified, however much data arrives.** The coach's effect separately from the
    quarterback or play-caller change that came with him. The effect of firing a coach whose team
    was **not** in a slump (no such cases: no overlap). And anything about the long run, since an
    interim coach's remaining games are the whole post-period.

    One data caveat: in this extract the 2024 `coach` column does not record that season's
    mid-season changes, so 2024 is left out here.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Which design, when

    | | Difference-in-differences | Synthetic control |
    |---|---|---|
    | Treated units | Several to many | One, or a handful |
    | Pre-periods needed | Two is the minimum; more buys a pre-trend check | Many (dozens). The design rests on them |
    | Key assumption | Parallel trends: groups would have **changed** alike | A fixed convex mix of donors reproduces the treated unit's untreated path |
    | Latent confounding it survives | Additive unit effects and common time effects | Also unit-specific responses to common shocks (factor structure) |
    | What breaks it | Selection on trends or on recent shocks; anticipation; staggered timing handled with plain TWFE | Treated unit outside the donors' range; short pre-period; spillover to donors; a shock to the treated unit alone |
    | Uncertainty | Posterior from the unit-time model | Posterior over weights plus noise; placebo-in-space as a design check |
    | Estimand | ATT over treated units and periods | Effect on the one treated unit, period by period |

    Rules of thumb:

    - Many treated and many control units with similar-looking pre-trends: DiD, with cohort-by-time
      effects if adoption is staggered.
    - One treated unit, long history, donors that bracket it: synthetic control.
    - Few treated units with clearly different trends: synthetic control on each, or DiD with
      unit-specific trends, and report both.
    - Treatment triggered by the outcome's own recent path (the fired coach, the account that got a
      discount after a bad quarter, the rep put on a plan after missing quota): neither design is
      clean. Model the dip, compare with untreated units that had the same dip, and say what remains.
    - Both designs give effects **on the treated**. Neither tells you what happens if you roll out to
      units that were not chosen.

    ## 9. Exercises

    ### Exercise 1 · DiD from four means
    Using `panel` (launch at `first_month`), compute the 2x2 difference-in-differences estimate of
    the ATT by hand with `groupby`: (rollout after − rollout before) − (control after − control before).
    """)
    return


@app.cell
def _():
    # TODO: the 2x2 DiD estimate in conversion points, computed from `panel`
    ex1_did = None
    return (ex1_did,)


@app.cell(hide_code=True)
def _(ck, ex1_did, has_truth, mo, truth):
    mo.vstack([
        ck.check.number(ex1_did, truth["att"] if has_truth else None, tol=0.15, label="Exercise 1:"),
        ck.check.hint("`panel.assign(after=panel.month >= first_month).groupby(['treated_region', 'after']).conversion.mean()` "
                      "gives the four means. Subtract within group first, then across groups."),
        ck.check.solution("""
    means = panel.assign(after=panel.month >= first_month).groupby(["treated_region", "after"]).conversion.mean()
    ex1_did = (means[1, True] - means[1, False]) - (means[0, True] - means[0, False])
    """, notes="On a balanced panel with one launch date this equals the TWFE coefficient exactly, and the "
               "posterior mean of `att` up to a little shrinkage."),
    ])
    return


@app.cell
def _(m7, mo):
    antic_panel, antic_truth = m7.simulate(anticipation=-1.0)
    mo.md(r"""
    ### Exercise 2 · Anticipation
    In `antic_panel` the plan was announced two months before the month-13 launch, and prospects
    in rollout regions held off buying: conversion in months 11 and 12 is depressed by a point.
    The plain 2x2 DiD on this panel overstates the effect. Estimate the ATT so that the
    contaminated months do not enter the baseline.
    """)
    return antic_panel, antic_truth


@app.cell
def _():
    # TODO: an ATT estimate from `antic_panel` that is robust to the two announcement months
    ex2_att_no_anticipation = None
    return (ex2_att_no_anticipation,)


@app.cell(hide_code=True)
def _(antic_truth, ck, ex2_att_no_anticipation, mo):
    mo.vstack([
        ck.check.number(ex2_att_no_anticipation, antic_truth["att"], tol=0.10, label="Exercise 2:"),
        ck.check.hint("Drop months 11 and 12 from the panel, then compute the 2x2 DiD with the launch at month 13. "
                      "The helper `did_2x2(df, first)` is available."),
        ck.check.solution("""
    clean = antic_panel[~antic_panel.month.isin([11, 12])]
    ex2_att_no_anticipation = did_2x2(clean, 13)
    # compare: did_2x2(antic_panel, 13) is about 0.2 points too high
    """, notes="Dropping the announcement window redefines the baseline as 'before anyone knew'. The estimand is unchanged: "
               "the effect of the plan being live. If you wanted the total effect of the *announcement*, the dip would be "
               "part of it and the treatment date would move to month 11. Decide which question you are answering first."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · A clean comparison inside a staggered rollout
    Using `stag_panel`, estimate the ATT for the **first cohort** (regions with `adopt_month == 9`)
    over all its post-launch months, using **only never-treated regions** (`adopt_month == 0`) as
    controls. A 2x2 DiD on that subset is enough. Compare it with the TWFE number above.
    """)
    return


@app.cell
def _():
    # TODO: 2x2 DiD for the month-9 cohort against never-treated regions
    ex3_first_cohort_att = None
    return (ex3_first_cohort_att,)


@app.cell(hide_code=True)
def _(DATA_PATH, ck, ex3_first_cohort_att, mo, stag_truth):
    mo.vstack([
        ck.check.number(ex3_first_cohort_att, stag_truth["att_by_cohort"][9] if DATA_PATH is None else None, tol=0.35, label="Exercise 3:"),
        ck.check.hint("Filter to `stag_panel.adopt_month.isin([0, 9])`. In that subset there is one launch date, so `did_2x2(subset, 9)` is valid."),
        ck.check.solution("""
    subset = stag_panel[stag_panel.adopt_month.isin([0, 9])]
    ex3_first_cohort_att = did_2x2(subset, 9)
    """, notes="This is one building block of the Callaway and Sant'Anna estimator: a cohort against clean controls. "
               "It throws away the later cohorts' pre-launch months, which are also valid controls. The cohort-by-time "
               "model uses them, which is why its interval is tighter."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · An interval for the monthly effect
    `sc_gap_draws` has one row per posterior draw and one column per month: observed new ARR minus
    the synthetic counterfactual. `sc_post` marks the post-launch months. Compute the 89% interval
    (5.5th and 94.5th percentiles) for the **average monthly effect** over the post-launch period,
    as a `(low, high)` tuple in $k.
    """)
    return


@app.cell
def _():
    # TODO: (low, high) for the average monthly post-launch effect, in $k
    ex4_monthly_interval = None
    return (ex4_monthly_interval,)


@app.cell(hide_code=True)
def _(ck, ex4_monthly_interval, mo, sc_has_truth, sc_truth):
    ex4_low, ex4_high = ex4_monthly_interval if ex4_monthly_interval is not None else (None, None)
    mo.vstack([
        ck.check.interval(ex4_low, ex4_high, sc_truth["avg_post_effect"] if sc_has_truth else None, label="Exercise 4:", max_width=6, fmt=".1f"),
        ck.check.hint("Average across the post-launch columns **within each draw** first (`sc_gap_draws[:, sc_post].mean(axis=1)`), "
                      "then take quantiles across draws. Quantiles of each month followed by averaging gives the wrong width."),
        ck.check.solution("""
    monthly = sc_gap_draws[:, sc_post].mean(axis=1)
    ex4_monthly_interval = tuple(np.quantile(monthly, [0.055, 0.945]))
    """, notes="Any function of the counterfactual path (a sum, a mean, the month the effect first exceeds a threshold) is "
               "computed per draw and then summarised. That is the practical advantage of the Bayesian version."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · Real data: the Colts in 2022
    Indianapolis fired Frank Reich after week 9 of 2022 and Jeff Saturday took over. Using
    `nfl_games`, compute a 2x2 DiD for `unit == "IND 2022"` against the 2022 teams that kept their
    coach (`fired == 0`), **excluding the Colts' last two games before the firing** from their
    baseline (`rel_game` is −2 and −1 for those). Split the control teams' games at the week of
    Saturday's first game. The helper `naive_case_did` shows the version without the exclusion.
    """)
    return


@app.cell
def _():
    # TODO: the dip-excluded 2x2 DiD for IND 2022, in EPA per play
    ex5_colts_did = None
    return (ex5_colts_did,)


@app.cell(hide_code=True)
def _(EX5_VERIFIED, ck, ex5_colts_did, mo):
    mo.vstack([
        ck.check.number(ex5_colts_did, EX5_VERIFIED, tol=0.005, label="Exercise 5:"),
        ck.check.hint("Team: `nfl_games[nfl_games.unit == 'IND 2022']`. Pre = `new_coach == 0` and `rel_game < -2`. Post = `new_coach == 1`. "
                      "Controls: season 2022, `fired == 0`, split at `week >= 10`."),
        ck.check.solution("""
    colts = nfl_games[nfl_games.unit == "IND 2022"]
    controls = nfl_games[(nfl_games.season == 2022) & (nfl_games.fired == 0)]
    colts_change = colts.loc[colts.new_coach == 1, "epa"].mean() - colts.loc[(colts.new_coach == 0) & (colts.rel_game < -2), "epa"].mean()
    league_change = controls.loc[controls.week >= 10, "epa"].mean() - controls.loc[controls.week < 10, "epa"].mean()
    ex5_colts_did = colts_change - league_change
    # same as naive_case_did(nfl_games, "IND 2022", drop_last=2)
    """, notes="The naive version is slightly positive and this one is negative: the Colts' last two games under Reich were far "
               "below their own earlier form, and leaving them in the baseline manufactures an improvement. There is no answer "
               "key for real data. The checker compares with the value this recipe gives, and neither number is 'the effect "
               "of Jeff Saturday': one team, eight games, a quarterback change in the same weeks."),
    ])
    return


@app.cell
def _():
    EX5_VERIFIED = -0.0269   # computed from the cached 2022 play-by-play with the recipe in the solution
    return (EX5_VERIFIED,)


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The CRO wants to roll the Team plan out everywhere", """
    *"Conversion in the Team-plan regions is up three points since launch and London's new ARR is up 40%
    year on year. I want it live in every region next quarter, and I want the board slide to say the plan
    adds $2M of new ARR a year. Can you confirm the number by Friday?"*

    Write the one-page reply. It should (1) say what each of his two numbers compares and why neither is the
    effect of the plan; (2) give the estimates you would put on the slide, with intervals, and the design
    behind each; (3) state the assumption each estimate needs in words he can repeat to the board, and the
    most plausible way it fails at Northwind; (4) say what the estimates do **not** tell him about the
    regions that have not launched; and (5) propose how to launch the remaining regions so that next
    quarter's answer needs fewer assumptions.

    Work in new cells below. Compare with the reference when you are done.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **What the two numbers are.** "Up three points since launch" is a before/after comparison in the
    rollout regions. Conversion rose in the control regions over the same months (seasonality and a
    general upward drift), so most of the three points would have happened anyway. "London up 40% year on
    year" has the same problem and a second one: London was already growing faster than other regions
    before the launch.

    **What I would put on the slide.** Conversion: the plan raised trial-to-paid conversion in the
    rollout regions by about 1.8 points (89% interval roughly 1.6 to 2.0), from a difference-in-differences
    model with region and month effects. That is around 115 extra paid accounts a month across those
    regions. New ARR in London: about $145k over the first twelve months (roughly $120k to $170k, and up to
    $190k under a less sparse prior), from a synthetic control built from 15 other regions. The simple
    comparison with the average region would have said about $290k, twice the real figure.

    **Assumptions, in board language.** For conversion: "without the plan, the rollout regions would
    have moved in step with the others". We checked the twelve months before launch and they did. That
    check cannot see a drift of a few hundredths of a point a month, and it cannot see anything that
    started at launch, such as the new reseller programme in three of the rollout regions. For London:
    "a fixed blend of other regions tracks London". It did for three years. It fails if something else hit
    London alone at launch, or if deals moved from neighbouring regions into London to get the plan.

    **What this does not tell you.** Both numbers are effects on regions that were chosen. The first wave
    was picked because conversion was weak, and in the staggered rollout the regions that went later
    gained much less (under one point for the last wave against more than five for the first). The
    remaining regions convert well already. Extrapolating the first wave's lift to them is not supported,
    and the pattern we do have points to a smaller effect. $2M is not a number I can confirm.

    **How to launch the rest.** Randomise the order. Split the remaining regions into two waves by coin
    flip, three months apart. The late wave is then a clean control for the early one, parallel trends
    holds by design, and in one quarter we have an estimate for exactly the regions the board is asking
    about. It costs a three-month delay for half the regions.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - DiD removes latent confounders that shift levels, by differencing over time. It needs parallel
      trends, which is a statement about a counterfactual and a functional form, and no pre-period check
      can prove it. A clean event study rules out large pre-existing drifts only.
    - Write DiD as a model with unit and time effects. Leads, lags, cohort effects and their
      uncertainty then come from one posterior.
    - Under staggered adoption with effects that differ or grow, TWFE uses already-treated units as
      controls and its implicit weights are not ones you would choose. Estimate cohort-by-time effects and
      aggregate them yourself.
    - Synthetic control handles a single treated unit whose trend differs from the average, if it sits
      inside the donors' range and the pre-period is long. The Dirichlet concentration is a modelling
      choice: check sensitivity to it, and run placebos in space.
    - When treatment is triggered by a recent bad run, the rebound is mostly mean reversion. Model the dip
      and compare against untreated units with the same dip before crediting the intervention.

    **Make it yours.** Pick one change at work that reached some segments or regions before others (a price
    change, a packaging move, a new onboarding flow). Write down who chose the first wave and on what
    basis. If the basis was a recent trend, you are in the fired-coach case. For the sports side: pick a
    rule or personnel change with a date, and list which teams or players could serve as donors and why
    their untreated path should resemble the treated one.

    **Next:** Module 8 covers three more designs for unmeasured confounding: instruments, regression
    discontinuities and the front door.
    """)
    return


if __name__ == "__main__":
    app.run()

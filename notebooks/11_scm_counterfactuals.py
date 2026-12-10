import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="11 · SCMs and counterfactuals")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm

    import coursekit as ck
    from coursekit.scenarios import m05_fourth_down as m05
    from coursekit.scenarios import m11_scm as m11
    return ck, m05, m11, mo, np, pd, plt, pm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 11 · Structural causal models and counterfactuals

    **Cases:** (a) Northwind account attribution: "Acme was not onboarded and churned. Would it
    have renewed had we onboarded it?" Simulated accounts, so each account's true counterfactual
    is known. (b) Fourth-down regret: "They punted and lost. Would they have won had they gone
    for it?" A real play, with a small SCM around it whose assumptions are labelled.
    **Time:** about 2 hours. **You need:** Modules 1 to 5 (DAGs, backdoor adjustment, Bayesian
    g-computation, `pm.do`).

    By the end you can:

    1. Say why a rung-3 question needs more than a DAG and more than an experiment, and show
       two models that agree on every experiment and disagree on a counterfactual.
    2. Write an SCM: assignment functions plus exogenous noise.
    3. Run abduction, action, prediction in PyMC with `pm.observe`, `pm.sample` and `pm.do`.
    4. Define the probabilities of necessity and sufficiency, bound them from data, and say what
       monotonicity adds.
    5. Rank churned accounts by the probability that onboarding would have saved them, and
       explain why that ranking differs from churn risk and from CATE.
    6. Separate the regret of a decision from the regret of an outcome.

    Everything up to Module 10 was about populations: what happens on average if we intervene.
    This module is about one unit, after the fact.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m11")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The query: one account, after the fact

    | | Question | Notation | Conditions on |
    |---|---|---|---|
    | Rung 2 | "What share of accounts like Acme renew if onboarded?" | $P(R_{O=1}=1 \mid X=x)$ | Acme's pre-treatment covariates |
    | Rung 3 | "Acme was not onboarded and churned. Would it have renewed if onboarded?" | $P(R_{O=1}=1 \mid X=x,\ O=0,\ R=0)$ | the covariates **and what actually happened** |

    The rung-3 query has a hypothetical part ($O=1$) that contradicts a factual part ($O=0$).
    That is what "counterfactual" means. The factual outcome is evidence about Acme in
    particular. It churned, so whatever unmeasured things push an account toward churn, Acme
    had more of them than the typical account with its covariates. The rung-2 answer ignores
    that evidence. The rung-3 answer uses it.

    To use it, you need to know how Acme's unmeasured part would have behaved in the other
    world. A DAG is silent on that. So is an experiment.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Same rung 2, different rung 3

    Take a binary treatment $X$ and outcome $Y$ and run a perfect experiment. You learn two
    numbers: $p_0 = P(Y_0=1)$ and $p_1 = P(Y_1=1)$. Each unit is one of four types:

    | Type | $Y_0$ | $Y_1$ | In the churn case |
    |---|---|---|---|
    | always | 1 | 1 | renews either way |
    | helped | 0 | 1 | renews only if onboarded |
    | hurt | 1 | 0 | renews only if left alone |
    | never | 0 | 0 | churns either way |

    Four shares, three constraints (they sum to one, always + hurt $= p_0$, always + helped
    $= p_1$). One degree of freedom is left over, and no experiment can pin it down, because no
    unit is ever seen in both arms. Move the third slider. It walks through SCMs that produce
    the same data in every observational study and every experiment.
    """)
    return


@app.cell
def _(mo):
    demo_p0 = mo.ui.slider(0.05, 0.9, 0.05, value=0.4, label="P(Y=1 | do(X=0))", show_value=True)
    demo_p1 = mo.ui.slider(0.1, 0.95, 0.05, value=0.7, label="P(Y=1 | do(X=1))", show_value=True)
    demo_hurt = mo.ui.slider(0.0, 1.0, 0.05, value=0.0, show_value=True,
                             label="Share hurt, as a fraction of the largest share the data allows")
    mo.hstack([demo_p0, demo_p1, demo_hurt], justify="start", gap=2)
    return demo_hurt, demo_p0, demo_p1


@app.cell
def _(demo_hurt, demo_p0, demo_p1, m11, mo, plt):
    def response_demo(p0, p1, hurt_fraction):
        limits = m11.response_types(p0, p1, 0.0)
        hurt = limits["hurt_min"] + hurt_fraction * (limits["hurt_max"] - limits["hurt_min"])
        types = m11.response_types(p0, p1, hurt)
        sim, _ = m11.simulate_response_scm(p0, p1, hurt, n=20_000, seed=1)
        obs1, obs0 = sim.loc[sim.x == 1, "y"].mean(), sim.loc[sim.x == 0, "y"].mean()
        fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
        axes[0].bar(["P(Y=1|X=0)", "P(Y=1|X=1)", "ATE"], [obs0, obs1, obs1 - obs0], color="#98a2b3")
        axes[0].set_ylim(-0.2, 1)
        axes[0].set_title("Rungs 1 and 2: simulated data (20,000 units)", fontsize=9, loc="left")
        axes[1].bar(["always", "helped", "hurt", "never"],
                    [types[k] for k in ["always", "helped", "hurt", "never"]],
                    color=["#98a2b3", "#2f6fde", "#d9822b", "#667085"])
        axes[1].set_ylim(0, 1)
        axes[1].set_title("The SCM underneath: response types", fontsize=9, loc="left")
        axes[2].bar(["PN", "PS", "PNS"], [types["pn"], types["ps"], types["pns"]], color="#101828")
        axes[2].set_ylim(0, 1)
        axes[2].set_title("Rung 3: probabilities of causation", fontsize=9, loc="left")
        for ax in axes:
            ax.tick_params(labelsize=8)
        fig.tight_layout()
        return mo.vstack([
            fig,
            mo.md(f"Share hurt = **{types['hurt']:.2f}** (the data allows anything from "
                  f"{limits['hurt_min']:.2f} to {limits['hurt_max']:.2f}). "
                  f"A unit with $X=0, Y=0$ would have had $Y=1$ under treatment with probability "
                  f"**{types['ps']:.2f}**. The left panel moves only by sampling noise."),
        ])

    response_demo(demo_p0.value, demo_p1.value, demo_hurt.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the defaults, the answer to "would this untreated failure have succeeded if treated?"
    runs from 0.50 to 1.00 while the left panel stays put. The middle panel is the part of the
    model that data cannot see and counterfactuals depend on.

    The practical reading: **a rung-3 answer is always data plus an assumption about
    mechanism.** The work is choosing an assumption you can defend, stating it, and showing how
    much the answer moves without it. Sections 6 and 8 do that.

    ## 3. Structural causal models

    An SCM makes the mechanism explicit. Every variable is a **deterministic function** of its
    parents and its own **exogenous noise**:

    $$U_V \sim P(U_V), \qquad V := f_V(\text{pa}(V),\ U_V)$$

    The noise stands for everything about this unit that the model does not name. All
    randomness lives in the $U$s. Given a unit's noise values, its entire row is determined,
    in this world and in any world where you intervene. That last clause is what a causal
    Bayesian network lacks.

    For Northwind renewal, in reduced form:

    $$\text{renewed} := \mathbb{1}\left[\,U_R < p(\text{onboarded},\ \text{segment},\ \text{usage})\,\right], \qquad U_R \sim \text{Uniform}(0,1)$$

    Read $U_R$ as the account's reluctance to renew: weak champion, bad product fit, a budget
    cut. Low $U_R$ renews under almost any conditions. High $U_R$ churns under almost any. The
    simulator in `ck.saas` is written exactly this way: one uniform draw per account, used in
    both potential outcomes.

    Using **one** $U_R$ in both worlds is the rung-3 assumption. It implies onboarding is
    **monotone**: it raises $p$, so it can move an account from churn to renewal and never the
    other way. No one is hurt. The DAG below shows the noise nodes dashed.
    """)
    return


@app.cell
def _(ck, m11):
    ck.dags.draw(m11.RENEWAL_SCM_DAG, latent=m11.RENEWAL_SCM_LATENT, treatment="onboarded",
                 outcome="renewed", figsize=(8.5, 3.8))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The same issue exists for continuous outcomes, where it hides better. Suppose
    $Y_x = \tau x + N_x$. An experiment identifies $\tau$ and the distribution of each $N_x$.
    It says nothing about the **correlation $\rho$ between $N_0$ and $N_1$** for the same unit.
    Writing $Y := \tau X + N$ with a single $N$ asserts $\rho = 1$. It is the most common
    unstated assumption in counterfactual work.

    A unit was untreated and scored `y observed`. Where would it have scored under treatment?
    """)
    return


@app.cell
def _(mo):
    rho = mo.ui.slider(0.0, 1.0, 0.05, value=1.0, label="Correlation of the noise across worlds, ρ", show_value=True)
    y_observed = mo.ui.slider(-2.0, 2.0, 0.25, value=-1.5, label="y observed (untreated), in SDs", show_value=True)
    mo.hstack([rho, y_observed], justify="start", gap=2)
    return rho, y_observed


@app.cell
def _(m11, mo, np, plt, rho, y_observed):
    def gaussian_demo(rho_value, y_value, tau=1.0):
        mean, sd = m11.gaussian_counterfactual(tau, rho_value, y_value)
        grid = np.linspace(-4, 5, 400)
        density = lambda m, s: np.exp(-0.5 * ((grid - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        ax.fill_between(grid, density(tau, 1.0), color="#98a2b3", alpha=0.6, label="Rung 2: P(Y | do(X=1))")
        if sd > 0.02:
            ax.fill_between(grid, density(mean, sd), color="#2f6fde", alpha=0.6,
                            label="Rung 3: this unit's Y under treatment")
        else:
            ax.axvline(mean, color="#2f6fde", lw=3, label="Rung 3: this unit's Y under treatment")
        ax.axvline(y_value, color="#101828", ls=":", lw=1.2, label="what it scored untreated")
        ax.set_ylim(0, 1.6)
        ax.set_yticks([])
        ax.set_xlabel("Y")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        fig.tight_layout()
        return mo.vstack([fig, mo.md(
            f"Counterfactual: mean **{mean:.2f}**, sd **{sd:.2f}**. The true effect is τ = 1 for the "
            "population at every ρ. At ρ = 1 the unit keeps its rank and the answer is a point. At "
            "ρ = 0 the factual outcome is uninformative and rung 3 collapses to rung 2.")])

    gaussian_demo(rho.value, y_observed.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Abduction, action, prediction

    Given an SCM, every counterfactual is computed the same way.

    1. **Abduction.** Condition on what happened. Infer the unit's noise:
       $P(U \mid \text{facts})$. This is ordinary Bayesian updating, with the noise as the latent.
    2. **Action.** Intervene on the model: replace the treatment's assignment with the
       hypothetical value. Noise is untouched.
    3. **Prediction.** Push the abducted noise through the modified model.

    In PyMC: `pm.observe` + `pm.sample` for step 1, `pm.do` for step 2,
    `pm.sample_posterior_predictive` for step 3.

    First the SCM needs numbers. Its assignment function $p(\cdot)$ is a rung-2 object, so it is
    estimated the way Module 4 did it: a Bayesian outcome model with the backdoor set
    (`segment`, `usage_pre`).
    """)
    return


@app.cell
def _(mo):
    # Bring your own data: set DATA_PATH to a CSV or Parquet file with the columns in
    # ck.saas.ACCOUNT_SCHEMA. Leave it as None to use the simulated accounts, where every
    # account's true counterfactual is known.
    DATA_PATH = None
    mo.md("`DATA_PATH = None` → simulated Northwind accounts. Each account's renewal under both "
          "treatments is stored in the answer key.") if DATA_PATH is None else mo.md(f"Using your data: `{DATA_PATH}`. "
          "There is no answer key, so the truth comparisons below are skipped.")
    return (DATA_PATH,)


@app.cell
def _(DATA_PATH, m11):
    accounts, truth = m11.load(DATA_PATH)
    has_truth = truth is not None
    accounts.head(6)
    return accounts, has_truth, truth


@app.cell
def _(accounts, np, pm):
    SEGMENT_LABELS = [str(s) for s in accounts["segment"].cat.categories]
    segment_idx = accounts["segment"].cat.codes.to_numpy()
    usage = accounts["usage_pre"].to_numpy(float)
    onboarded_obs = accounts["onboarded"].to_numpy(int)
    renewed_obs = accounts["renewed"].to_numpy(int)

    with pm.Model(coords={"segment": SEGMENT_LABELS}) as renewal_model:
        onboarded_data = pm.Data("onboarded", onboarded_obs)
        intercept = pm.Normal("intercept", 0, 1.5, dims="segment")
        usage_slope = pm.Normal("usage_slope", 0, 1.5)
        lift = pm.Normal("lift", 0, 1, dims="segment")
        lift_usage = pm.Normal("lift_usage", 0, 1)
        p_renew = pm.Deterministic("p_renew", pm.math.sigmoid(
            intercept[segment_idx] + usage_slope * usage
            + onboarded_data * (lift[segment_idx] + lift_usage * usage)))
        pm.Bernoulli("renewed", p=p_renew, observed=renewed_obs)

    RENEWAL_PARAMS = ["intercept", "usage_slope", "lift", "lift_usage"]
    with renewal_model:
        renewal_prior = pm.sample_prior_predictive(500, random_seed=11)
        pm.set_data({"onboarded": np.ones_like(onboarded_obs)})
        renewal_prior_p1 = pm.sample_prior_predictive(500, var_names=["p_renew"], random_seed=11)
        pm.set_data({"onboarded": np.zeros_like(onboarded_obs)})
        renewal_prior_p0 = pm.sample_prior_predictive(500, var_names=["p_renew"], random_seed=11)
        pm.set_data({"onboarded": onboarded_obs})
    return (
        RENEWAL_PARAMS,
        SEGMENT_LABELS,
        onboarded_obs,
        renewal_model,
        renewal_prior,
        renewal_prior_p0,
        renewal_prior_p1,
        renewed_obs,
        segment_idx,
    )


@app.cell
def _(mo, plt, renewal_prior, renewal_prior_p0, renewal_prior_p1, renewed_obs):
    def renewal_prior_figure():
        prior_rate = renewal_prior["prior_predictive"]["renewed"].to_numpy().reshape(500, -1).mean(axis=1)
        prior_ate = (renewal_prior_p1["prior"]["p_renew"].to_numpy().reshape(500, -1).mean(axis=1)
                     - renewal_prior_p0["prior"]["p_renew"].to_numpy().reshape(500, -1).mean(axis=1))
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.5))
        axes[0].hist(prior_rate, bins=30, color="#98a2b3")
        axes[0].axvline(renewed_obs.mean(), color="#101828", lw=1.5)
        axes[0].set_xlabel("Renewal rate implied by the prior (line: data)")
        axes[1].hist(prior_ate, bins=30, color="#98a2b3")
        axes[1].set_xlabel("Average effect of onboarding implied by the prior")
        for ax in axes:
            ax.set_yticks([])
        fig.tight_layout()
        return fig

    mo.vstack([
        mo.md(r"""
    **The outcome model.** Logistic regression for renewal, with a segment-specific intercept, a
    usage slope, and a lift from onboarding that varies by segment and with usage.

    **Prior predictive check.** The priors allow any renewal rate and effects of either sign up to
    about ±20 points, centred on zero. Nothing is ruled out that should not be.
    """),
        renewal_prior_figure(),
    ])
    return


@app.cell
def _(RENEWAL_PARAMS, np, onboarded_obs, pm, renewal_model):
    with renewal_model:
        renewal_idata = pm.sample(random_seed=11, progressbar=False, var_names=RENEWAL_PARAMS)
        renewal_thin = renewal_idata.isel(draw=slice(None, None, 2))
        renewal_ppc = pm.sample_posterior_predictive(renewal_thin, var_names=["renewed"], random_seed=11,
                                                     progressbar=False)
        # g-computation: every account under onboarding, then every account without it.
        pm.set_data({"onboarded": np.ones_like(onboarded_obs)})
        pred_p1 = pm.sample_posterior_predictive(renewal_thin, var_names=["p_renew"], predictions=True,
                                                 random_seed=11, progressbar=False)
        pm.set_data({"onboarded": np.zeros_like(onboarded_obs)})
        pred_p0 = pm.sample_posterior_predictive(renewal_thin, var_names=["p_renew"], predictions=True,
                                                 random_seed=11, progressbar=False)
        pm.set_data({"onboarded": onboarded_obs})
    # One row per posterior draw, one column per account.
    p1_draws = pred_p1["predictions"]["p_renew"].to_numpy().reshape(-1, len(onboarded_obs))
    p0_draws = pred_p0["predictions"]["p_renew"].to_numpy().reshape(-1, len(onboarded_obs))
    p1_mean, p0_mean = p1_draws.mean(axis=0), p0_draws.mean(axis=0)
    return p0_draws, p0_mean, p1_draws, p1_mean, renewal_idata, renewal_ppc


@app.cell
def _(SEGMENT_LABELS, ck, has_truth, mo, np, onboarded_obs, p0_draws, p1_draws, plt, renewal_idata, renewal_ppc, renewed_obs, segment_idx, truth):
    def renewal_ppc_figure():
        rep = renewal_ppc["posterior_predictive"]["renewed"].to_numpy().reshape(-1, len(renewed_obs))
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        pos = 0
        ticks = []
        for s, label in enumerate(SEGMENT_LABELS):
            for arm, arm_label in [(0, "not onb."), (1, "onboarded")]:
                mask = (segment_idx == s) & (onboarded_obs == arm)
                if mask.sum() == 0:
                    continue
                lo, hi = np.quantile(rep[:, mask].mean(axis=1), [0.055, 0.945])
                ax.plot([pos, pos], [lo, hi], color="#98a2b3", lw=6)
                ax.plot(pos, renewed_obs[mask].mean(), "o", color="#101828")
                ticks.append(f"{label}\n{arm_label}")
                pos += 1
        ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
        ax.set_ylabel("Renewal rate")
        ax.set_title("Posterior predictive 89% band and observed rate (dot)", fontsize=9, loc="left")
        fig.tight_layout()
        return fig

    ate_draws = (p1_draws - p0_draws).mean(axis=1)
    ate_lo, ate_hi = np.quantile(ate_draws, [0.055, 0.945])
    mo.vstack([
        mo.md("**Diagnostics, then the posterior predictive check.**"),
        ck.check.diagnostics(renewal_idata),
        renewal_ppc_figure(),
        mo.md(f"Rung-2 result: onboarding everyone raises renewal by **{ate_draws.mean():.3f}** "
              f"(89% interval [{ate_lo:.3f}, {ate_hi:.3f}])."
              + (f" The simulator's true average effect is {truth['ate_renewed']:.3f}." if has_truth else "")
              + " This is where Module 4 stopped. It is the input to the SCM, not the answer to the question about Acme."),
    ])
    return


@app.cell
def _(accounts, mo, np, onboarded_obs, p0_mean, p1_mean, renewed_obs):
    churned_untreated = np.flatnonzero((onboarded_obs == 0) & (renewed_obs == 0))
    acme = int(churned_untreated[0])
    acme_p0, acme_p1 = float(p0_mean[acme]), float(p1_mean[acme])
    acme_p_treat = float(accounts.loc[accounts["segment"] == accounts["segment"].iloc[acme], "onboarded"].mean())
    mo.vstack([
        mo.md(f"""
    ### Acme
    Call the first not-onboarded, churned account in the table Acme (`{accounts['account_id'].iloc[acme]}`).
    Its facts:
    """),
        accounts.iloc[[acme]][["account_id", "segment", "seats", "usage_pre", "onboarded", "renewed"]],
        mo.md(f"""
    The fitted model gives accounts with Acme's segment and usage a renewal probability of
    **{acme_p0:.2f}** without onboarding and **{acme_p1:.2f}** with it (posterior means). Those two
    numbers are Acme's assignment function. Now build its SCM in PyMC.

    `pm.observe` needs a random variable to condition on, and an SCM's outcome is a deterministic
    function of noise. The standard device: make the outcome a Bernoulli whose probability is a
    very steep sigmoid of ($p - U$), so it equals $\\mathbb{{1}}[U < p]$ except within a hair of the
    threshold. The steepness `SHARPNESS` trades exactness against sampler comfort.
    """),
    ])
    return acme, acme_p0, acme_p1, acme_p_treat, churned_untreated


@app.cell
def _(acme_p0, acme_p1, acme_p_treat, pm):
    SHARPNESS = 0.02

    def build_unit_scm(p_treat, p_without, p_with):
        """One account's SCM. All randomness is in the two uniform noise variables."""
        with pm.Model() as scm:
            u_onboarded = pm.Uniform("u_onboarded", 0, 1)
            u_renewed = pm.Uniform("u_renewed", 0, 1)
            onboarded = pm.Bernoulli("onboarded", p=pm.math.sigmoid((p_treat - u_onboarded) / SHARPNESS))
            p_renew_unit = p_without + (p_with - p_without) * onboarded
            pm.Bernoulli("renewed", p=pm.math.sigmoid((p_renew_unit - u_renewed) / SHARPNESS))
        return scm

    acme_scm = build_unit_scm(acme_p_treat, acme_p0, acme_p1)

    # Rung 2, for contrast: intervene with no abduction. Noise comes from its prior.
    with pm.do(acme_scm, {"onboarded": 1}):
        acme_rung2 = pm.sample_prior_predictive(4000, var_names=["renewed", "u_renewed"], random_seed=3)

    # 1. ABDUCTION: condition the SCM on the facts and sample the noise.
    with pm.observe(acme_scm, {"onboarded": 0, "renewed": 0}):
        acme_abduction = pm.sample(draws=2000, random_seed=3, progressbar=False, target_accept=0.9)

    # 2. ACTION: the same SCM with the assignment for `onboarded` replaced by the constant 1.
    acme_world = pm.do(acme_scm, {"onboarded": 1})

    # 3. PREDICTION: push Acme's abducted noise through the modified model.
    with acme_world:
        acme_prediction = pm.sample_posterior_predictive(acme_abduction, var_names=["renewed"],
                                                         random_seed=3, progressbar=False)
    return SHARPNESS, acme_abduction, acme_prediction, acme_rung2, build_unit_scm


@app.cell
def _(acme_abduction, acme_p0, acme_p1, acme_prediction, acme_rung2, ck, mo, np, plt):
    acme_u = acme_abduction["posterior"]["u_renewed"].to_numpy().ravel()
    acme_cf = float(acme_prediction["posterior_predictive"]["renewed"].mean())
    acme_rung2_answer = float(acme_rung2["prior"]["renewed"].mean())
    acme_analytic = (acme_p1 - acme_p0) / (1 - acme_p0)

    def abduction_figure():
        fig, ax = plt.subplots(figsize=(7.5, 2.5))
        bins = np.linspace(0, 1, 51)
        ax.hist(np.random.default_rng(0).uniform(size=len(acme_u)), bins=bins, density=True, color="#98a2b3",
                alpha=0.6, label="prior: any account like Acme")
        ax.hist(acme_u, bins=bins, density=True, color="#2f6fde", alpha=0.7, label="after abduction: Acme")
        ax.axvline(acme_p0, color="#101828", ls=":", lw=1.2)
        ax.axvline(acme_p1, color="#101828", ls="--", lw=1.2)
        ax.text(acme_p0, 4.4, " p without", fontsize=8, ha="right")
        ax.text(acme_p1, 4.4, " p with", fontsize=8, ha="left")
        ax.set_ylim(0, 5)
        ax.set_xlabel("Renewal noise U_R (reluctance to renew)")
        ax.set_yticks([])
        ax.legend(frameon=False, fontsize=8, loc="center left")
        fig.tight_layout()
        return fig

    mo.vstack([
        mo.md("**Diagnostics for the abduction step** (a two-parameter posterior, so this is quick):"),
        ck.check.diagnostics(acme_abduction),
        abduction_figure(),
        mo.hstack([
            mo.stat(f"{acme_rung2_answer:.2f}", label="Rung 2: P(renew | do(onboard))",
                    caption="pm.do alone. An account like Acme"),
            mo.stat(f"{acme_cf:.2f}", label="Rung 3: P(Acme would have renewed)",
                    caption="observe → sample → do → predict"),
            mo.stat(f"{acme_analytic:.2f}", label="Closed form",
                    caption="(p with − p without) / (1 − p without)"),
        ], justify="start", gap=2),
        mo.md(f"""
    Read the picture. Before the facts, $U_R$ is uniform. Acme churned without onboarding, so its
    $U_R$ must lie above `p without`: the left part of the prior is cut away. Acme would have
    renewed with onboarding only if $U_R$ is also below `p with`. That is the sliver between the
    two lines, as a share of everything to the right of the first:

    $$P(R_{{O=1}}=1 \\mid O=0, R=0, x) = \\frac{{p_1(x) - p_0(x)}}{{1 - p_0(x)}}$$

    The rung-3 answer ({acme_cf:.2f}) is far below the rung-2 answer ({acme_rung2_answer:.2f}).
    Most accounts like Acme renew when onboarded, and most of those would have renewed anyway.
    Acme is known not to be one of them. The MCMC answer matches the closed form up to Monte Carlo
    error and the soft threshold.

    Two honest caveats. First, this used posterior means for `p without` and `p with`. The closed
    form can be applied to every posterior draw, which carries the parameter uncertainty through;
    section 7 does that for every account. Second, the whole calculation leans on the single
    shared $U_R$. Section 6 takes that away.
    """),
    ])
    return acme_analytic, acme_cf


@app.cell
def _(churned_untreated, has_truth, mo, np, p0_draws, p1_draws, pd, plt, truth):
    # Probability that onboarding would have saved the account, for every account, per posterior draw.
    ps_draws = np.clip(p1_draws - p0_draws, 0, None) / (1 - p0_draws)
    ps_mean = ps_draws.mean(axis=0)

    def calibration_view():
        if not has_truth:
            return mo.md("No answer key for your data, so individual counterfactuals cannot be checked. "
                         "That is the normal condition for rung 3.")
        saved = truth["latent"]["renewed_1"].to_numpy()[churned_untreated]
        score = ps_mean[churned_untreated]
        table = (pd.DataFrame({"score": score, "saved": saved})
                 .assign(group=lambda d: pd.qcut(d["score"], 5, labels=False, duplicates="drop"))
                 .groupby("group").agg(predicted=("score", "mean"), actual=("saved", "mean"), accounts=("saved", "size")))
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.plot([0, 0.5], [0, 0.5], color="#98a2b3", ls=":")
        ax.plot(table["predicted"], table["actual"], "o-", color="#2f6fde")
        ax.set_xlabel("Predicted P(would have renewed)")
        ax.set_ylabel("Share that truly would have")
        fig.tight_layout()
        return mo.vstack([
            mo.md(f"""
    ### Check against the simulator's potential outcomes
    A single account's counterfactual cannot be verified even here: Acme either would have renewed or
    not. A probability can be checked in aggregate. Among the **{len(churned_untreated)}** not-onboarded
    churned accounts, the mean predicted probability is **{score.mean():.3f}** and the share whose
    stored `renewed_1` is 1 is **{saved.mean():.3f}**. By fifths of the prediction:
    """),
            mo.hstack([fig, table.round(3)], justify="start", gap=2),
            mo.md("The predictions rise with the truth over the first four groups and run a few points low, because the fitted "
                  "average effect is a little under the true one. Being this close is possible only "
                  "because the model's rung-3 assumption (one shared noise, monotone effect) is exactly "
                  "how the simulator was written."),
        ])

    calibration_view()
    return ps_draws, ps_mean


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Individual effects and population effects

    For a binary outcome an individual effect $Y_1 - Y_0$ is $-1$, $0$ or $+1$. Population
    quantities are averages of those:

    $$\text{ATE} = P(\text{helped}) - P(\text{hurt}), \qquad \text{CATE}(x) = P(\text{helped}\mid x) - P(\text{hurt}\mid x)$$

    A CATE of 0.10 for a segment does not mean each account's renewal probability goes up by
    10 points. It is compatible with 10% helped and nobody hurt, and with 30% helped and 20%
    hurt. Those two worlds call for different actions: the second has a group you should stop
    onboarding. Rung 2 cannot tell them apart. This is the same degree of freedom as the slider
    in section 2.
    """)
    return


@app.cell
def _(accounts, has_truth, mo, pd, truth):
    def type_table():
        if not has_truth:
            return mo.md("Response types are not observable in real data. Skipped.")
        y0, y1 = truth["latent"]["renewed_0"].to_numpy(), truth["latent"]["renewed_1"].to_numpy()
        kinds = pd.Series("never", index=accounts.index)
        kinds[(y0 == 1) & (y1 == 1)] = "always"
        kinds[(y0 == 0) & (y1 == 1)] = "helped"
        kinds[(y0 == 1) & (y1 == 0)] = "hurt"
        table = pd.crosstab(accounts["segment"], kinds, normalize="index").reindex(
            columns=["always", "helped", "hurt", "never"], fill_value=0.0)
        table["CATE = helped − hurt"] = table["helped"] - table["hurt"]
        return mo.vstack([
            mo.md("The simulator's answer key, which no real dataset has: the share of each response type "
                  "by segment. Nobody is hurt, by construction."),
            table.round(3),
        ])

    type_table()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Probabilities of causation, and what data can say about them

    Three named rung-3 quantities, for a binary cause $X$ and effect $Y$:

    | | Definition | Churn reading |
    |---|---|---|
    | **PN** necessity | $P(Y_0=0 \mid X=1, Y=1)$ | Onboarded and renewed. Would it have churned without onboarding? |
    | **PS** sufficiency | $P(Y_1=1 \mid X=0, Y=0)$ | Not onboarded and churned. Would onboarding have saved it? |
    | **PNS** both | $P(Y_1=1, Y_0=0)$ | Share of all accounts that renew if and only if onboarded |

    PN is what a CSM is claiming when they take credit for a renewal. PS is the Acme question
    averaged over all the Acmes. PNS is the share of "helped".

    **Without a mechanism assumption** you get bounds. With experimental quantities
    $P(y_1), P(y_0)$ and the observational joint $P(x, y)$ (Tian and Pearl):

    $$\max\!\left\{0,\ \frac{P(y_1) - P(y)}{P(x', y')}\right\} \ \le\ \text{PS}\ \le\ \min\!\left\{1,\ \frac{P(y_1) - P(x, y)}{P(x', y')}\right\}$$

    $$\max\!\left\{0,\ \frac{P(y) - P(y_0)}{P(x, y)}\right\} \ \le\ \text{PN}\ \le\ \min\!\left\{1,\ \frac{P(y'_0) - P(x', y')}{P(x, y)}\right\}$$

    Here $x'$ means not treated and $y'$ means the outcome did not happen. Combining the two
    data sources is what makes the bounds informative: the observational data shows who chose
    treatment, and the experiment shows what treatment does.

    **With monotonicity** (nobody is hurt) the lower bounds become the answer:

    $$\text{PS} = \frac{P(y_1) - P(y)}{P(x', y')}, \qquad \text{PN} = \frac{P(y) - P(y_0)}{P(x, y)}, \qquad \text{PNS} = P(y_1) - P(y_0)$$

    Monotonicity is not testable from the two data sources alone. It is the assumption from
    section 3, earning its keep.

    The slider below reruns the Northwind simulator with a share of accounts given **fresh**
    renewal noise in the onboarded world. Renewal probabilities are untouched, so the
    observational data and the experiment look the same. Some accounts are now hurt.
    """)
    return


@app.cell
def _(mo):
    coupling = mo.ui.slider(0.0, 1.0, 0.1, value=1.0, show_value=True,
                            label="Share of accounts whose renewal noise is shared across worlds")
    coupling
    return (coupling,)


@app.cell
def _(coupling, m11, mo, plt):
    def coupling_view(share):
        sim, sim_truth = m11.simulate(coupling=share)
        trial = m11.experiment(sim, sim_truth)
        inputs = m11.pc_inputs(sim, trial.loc[trial.onboarded == 1, "renewed"].mean(),
                               trial.loc[trial.onboarded == 0, "renewed"].mean())
        bounds = m11.pc_bounds(**inputs)
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        for pos, key in enumerate(["pn", "ps", "pns"]):
            ax.plot(bounds[key], [pos, pos], color="#98a2b3", lw=8, solid_capstyle="butt",
                    label="bounds, no mechanism assumption" if pos == 0 else None)
            ax.plot(bounds[f"{key}_monotone"], pos, "D", color="#2f6fde", ms=8,
                    label="point value if monotone" if pos == 0 else None)
            ax.plot(sim_truth[key], pos, "|", color="#d9822b", ms=24, mew=3,
                    label="truth (simulator)" if pos == 0 else None)
        ax.set_yticks(range(3), ["PN", "PS", "PNS"])
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 2.6)
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        return mo.vstack([
            mo.hstack([
                mo.stat(f"{sim['renewed'].mean():.3f}", label="Observed renewal rate"),
                mo.stat(f"{inputs['p_y1'] - inputs['p_y0']:+.3f}", label="Effect in the experiment"),
                mo.stat(f"{sim_truth['share_hurt']:.3f}", label="True share hurt", caption="Invisible in both datasets"),
            ], justify="start", gap=2),
            fig,
        ])

    coupling_view(coupling.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Slide to the left. The three stats on top barely move. The bounds barely move. The blue
    diamonds stay where they are. The orange truth walks away from the diamonds and stays
    inside the bounds. With fully independent noise the true PS is more than double the
    monotone value.

    That is the entire epistemic situation on rung 3:

    - **bounds** are what the data supports;
    - the **point value** is the bounds plus an assumption about mechanism;
    - nothing in either dataset tells you whether the assumption holds.

    Is monotonicity defensible for onboarding? Mostly. It is hard to tell a story where a
    guided onboarding makes a satisfied account leave. It is less safe for a discount (which can
    signal desperation) or for a fourth-down attempt (which can plainly cost you a game you
    would have won).

    Now the bounds for the data loaded above. $P(y_1)$ and $P(y_0)$ come from the g-computation
    in section 4, which stands in for an experiment because the backdoor set is valid.
    """)
    return


@app.cell
def _(accounts, has_truth, m11, mo, np, p0_draws, p1_draws, pd, truth):
    pc_numbers = m11.pc_inputs(accounts, p1_draws.mean(), p0_draws.mean())
    pc_result = m11.pc_bounds(**pc_numbers)

    def pc_table():
        # Carry the posterior uncertainty in P(y_1), P(y_0) through to the monotone point values.
        per_draw = [m11.pc_bounds(**m11.pc_inputs(accounts, a, b))
                    for a, b in zip(p1_draws.mean(axis=1)[::20], p0_draws.mean(axis=1)[::20])]
        rows = []
        for key, name in [("pn", "PN: onboarded renewals that needed it"),
                          ("ps", "PS: churned accounts onboarding would have saved"),
                          ("pns", "PNS: accounts that renew only if onboarded")]:
            mono = np.array([d[f"{key}_monotone"] for d in per_draw])
            rows.append({"quantity": name, "lower bound": pc_result[key][0], "upper bound": pc_result[key][1],
                         "if monotone": pc_result[f"{key}_monotone"],
                         "89% interval (monotone)": f"[{np.quantile(mono, 0.055):.3f}, {np.quantile(mono, 0.945):.3f}]",
                         "truth": truth[key] if has_truth else np.nan})
        return pd.DataFrame(rows).round(3)

    mo.vstack([
        pc_table(),
        mo.md("""
    Reading the first row for the VP of Customer Success: of the onboarded accounts that renewed,
    somewhere between about one in six and two in three needed the program. If you accept that
    onboarding never causes churn, it is the low end: most onboarded renewals would have happened
    anyway. A CSM who claims every one of their onboarded renewals is claiming a PN of 1, which the
    data rules out.
    """),
    ])
    return pc_numbers, pc_result


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Application: which churned accounts would onboarding have saved?

    The CS team wants a post-mortem list: of last year's churned accounts that got no
    onboarding, which were the real misses? Three scores are on offer.

    | Score | Formula | Question it answers | Rung |
    |---|---|---|---|
    | Churn risk | $1 - p_0(x)$ | How likely was an account like this to churn? | 1 |
    | CATE | $p_1(x) - p_0(x)$ | How much does onboarding raise renewal for accounts like this? | 2 |
    | PS | $\dfrac{p_1(x) - p_0(x)}{1 - p_0(x)}$ | Given that it churned, would onboarding have saved it? | 3 |

    PS is the CATE divided by the churn risk. The division is the abduction step: it conditions
    on the fact that the account churned.
    """)
    return


@app.cell
def _(accounts, churned_untreated, has_truth, mo, np, p0_mean, p1_mean, pd, plt, ps_draws, ps_mean, truth):
    attribution = pd.DataFrame({
        "account_id": accounts["account_id"].to_numpy()[churned_untreated],
        "segment": accounts["segment"].astype(str).to_numpy()[churned_untreated],
        "usage_pre": accounts["usage_pre"].to_numpy()[churned_untreated],
        "churn_risk": 1 - p0_mean[churned_untreated],
        "cate": (p1_mean - p0_mean)[churned_untreated],
        "ps": ps_mean[churned_untreated],
        "ps_lo": np.quantile(ps_draws[:, churned_untreated], 0.055, axis=0),
        "ps_hi": np.quantile(ps_draws[:, churned_untreated], 0.945, axis=0),
    })
    if has_truth:
        attribution["truly_saved"] = truth["latent"]["renewed_1"].to_numpy()[churned_untreated]

    def ranking_figure():
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
        sc = axes[0].scatter(attribution["churn_risk"], attribution["cate"], c=attribution["ps"], s=9, cmap="viridis")
        fig.colorbar(sc, ax=axes[0], label="PS")
        axes[0].set_xlabel("Churn risk without onboarding")
        axes[0].set_ylabel("CATE")
        axes[0].set_title("Churned, not-onboarded accounts", fontsize=9, loc="left")
        if has_truth:
            top_k = np.arange(20, len(attribution) + 1, 20)
            for score, color in [("ps", "#2f6fde"), ("cate", "#d9822b"), ("churn_risk", "#667085")]:
                ordered = attribution.sort_values(score, ascending=False)["truly_saved"].to_numpy()
                axes[1].plot(top_k, [ordered[:k].mean() for k in top_k], color=color, label=f"ranked by {score}")
            axes[1].axhline(attribution["truly_saved"].mean(), color="#101828", ls=":", lw=1)
            axes[1].set_xlabel("Top k accounts on the list")
            axes[1].set_ylabel("Share that truly would have renewed")
            axes[1].legend(frameon=False, fontsize=8)
        else:
            axes[1].axis("off")
        fig.tight_layout()
        return fig

    rank_corr = attribution[["ps", "cate", "churn_risk"]].corr(method="spearman")
    top100 = {s: attribution.sort_values(s, ascending=False).head(100) for s in ["ps", "cate", "churn_risk"]}
    top100_text = (" In the top 100 of each list, the share that truly would have renewed with onboarding is "
                   f"**{top100['ps']['truly_saved'].mean():.0%}** by PS, {top100['cate']['truly_saved'].mean():.0%} by CATE and "
                   f"{top100['churn_risk']['truly_saved'].mean():.0%} by churn risk, against "
                   f"{attribution['truly_saved'].mean():.0%} for a random churned account.") if has_truth else ""
    mo.vstack([
        ranking_figure(),
        mo.md(f"""
    The three scores do not agree. Rank correlation of PS with CATE is
    **{rank_corr.loc['ps', 'cate']:+.2f}** and with churn risk **{rank_corr.loc['ps', 'churn_risk']:+.2f}**,
    while CATE and churn risk correlate at {rank_corr.loc['cate', 'churn_risk']:+.2f}.{top100_text}

    Why they differ:

    - **Churn risk** finds accounts that were always going to churn. Mean usage in its top 100 is
      {top100['churn_risk']['usage_pre'].mean():+.2f} SD. These are lost causes. A high-risk account that
      churned is no surprise and little evidence of a miss.
    - **CATE** finds accounts where onboarding moves the probability most. On the probability scale
      that is the middle of the range, where churn risk is also high. It is the right score for
      deciding whom to onboard **next year**, before outcomes are known.
    - **PS** finds accounts that were close to renewing and tipped the wrong way. Mean usage in its
      top 100 is {top100['ps']['usage_pre'].mean():+.2f} SD. Their churn was a surprise, a small push
      would have been enough, and onboarding is a push.

    So the lists serve different meetings. CATE is for the targeting plan. PS is for the post-mortem
    and for attribution. Using churn risk for either is the common mistake. Note also how compressed
    PS is here (it tops out near {attribution['ps'].max():.2f}): with two covariates the model cannot
    single out an account that certainly would have been saved, and it should not pretend to.
    """),
        attribution.sort_values("ps", ascending=False).head(8).round(3),
    ])
    return (attribution,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One more difference from rung 2. An adjustment set must be pre-treatment: conditioning on
    `tickets`, which onboarding affects, biases an effect estimate (Module 1). **Abduction has no
    such rule.** Every fact about the unit is admissible evidence about its noise, including
    post-treatment facts. Acme's ticket count says something about its product pain, which is
    part of $U_R$. A richer SCM with a `tickets` equation would use it and sharpen the answer.
    The price is another mechanism to specify and defend.

    ## 8. Counterfactual regret: they punted and lost

    A real play. The situation comes from the nflverse play-by-play. The SCM around it is ours.
    """)
    return


@app.cell
def _(m05, mo):
    fourth = m05.prepare(range(2018, 2025))
    regret_play = fourth[(fourth.game_id == "2019_01_BUF_NYJ") & (fourth.decision == "punt")
                         & (fourth.qtr == 4) & (fourth.ydstogo == 2)].iloc[0]
    comparable = fourth[(fourth.ydstogo <= 2) & fourth.yardline_100.between(40, 60) & (fourth.qtr == 4)
                        & fourth.wp.between(0.5, 0.9) & fourth.minutes_left.between(3, 15) & (fourth.went == 1)]
    regret_inputs = {
        "p_convert": float(fourth.loc[(fourth.went == 1) & (fourth.ydstogo == 2), "converted"].mean()),
        "wp_punt": float(regret_play.wp + regret_play.wpa),
        "wp_convert": float(regret_play.wp + comparable.loc[comparable.converted == 1, "wpa"].mean()),
        "wp_fail": float(regret_play.wp + comparable.loc[comparable.converted == 0, "wpa"].mean()),
    }
    mo.md(f"""
    **Week 1, 2019. Jets against Bills.** The Jets lead by {regret_play.score_differential:.0f} with
    {regret_play.minutes_left:.0f} minutes left and face 4th and {regret_play.ydstogo:.0f} at
    their own {100 - regret_play.yardline_100:.0f}. Pre-snap win probability: {regret_play.wp:.2f}. They punt. They
    lose 17-16.

    Inputs, and where each comes from:

    | Quantity | Value | Source |
    |---|---|---|
    | Win probability after the punt | {regret_inputs['wp_punt']:.3f} | real: nflfastR, this play |
    | P(convert) on 4th and 2 | {regret_inputs['p_convert']:.3f} | real: league rate, 2018 to 2024 |
    | Win probability if they go and convert | {regret_inputs['wp_convert']:.3f} | real but rough: this play's WP plus mean WPA of {int((comparable.converted == 1).sum())} comparable conversions |
    | Win probability if they go and fail | {regret_inputs['wp_fail']:.3f} | real but rough: same, from {int((comparable.converted == 0).sum())} comparable failures |
    | How luck carries across the two worlds | slider | **assumption** |

    The SCM, with two noise terms:

    $$\\text{{converted}} := \\mathbb{{1}}[U_{{\\text{{play}}}} < p_{{\\text{{convert}}}}], \\qquad
    \\text{{won}} := \\mathbb{{1}}[U_{{\\text{{game}}}} < \\text{{wp after the decision}}]$$

    $U_{{\\text{{game}}}}$ is everything that happened in the last six minutes: the Bills' drive, a missed
    kick, the bounces. Abduction on "punted and lost" says $U_{{\\text{{game}}}}$ was above
    {regret_inputs['wp_punt']:.2f}: the Jets needed bad luck to lose from there, and got it. It says
    nothing about $U_{{\\text{{play}}}}$, because no fourth-down play was run. The question is how
    much of that bad luck would have followed them into the world where they went for it.
    """)
    return regret_inputs, regret_play


@app.cell
def _(mo):
    luck_shared = mo.ui.slider(0.0, 1.0, 0.1, value=1.0, show_value=True,
                               label="Share of rest-of-game luck that is the same in both worlds")
    luck_shared
    return (luck_shared,)


@app.cell
def _(luck_shared, m11, mo, plt, regret_inputs):
    def regret_view(shared):
        out = m11.regret_scm(**regret_inputs, coupling=shared, seed=4)
        fig, ax = plt.subplots(figsize=(7.5, 2.3))
        labels = ["P(win | punt), before the snap", "P(win | go), before the snap",
                  "P(would have won had they gone | punted, lost)"]
        values = [regret_inputs["wp_punt"], out["p_win_go_ex_ante"], out["p_win_counterfactual"]]
        ax.barh(labels, values, color=["#98a2b3", "#98a2b3", "#2f6fde"])
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        return mo.vstack([
            mo.hstack([
                mo.stat(f"{100 * out['ex_ante_regret']:+.1f} pts", label="Decision regret (rung 2)",
                        caption="P(win | go) − P(win | punt). No luck involved"),
                mo.stat(f"{out['p_win_counterfactual']:.2f}", label="Outcome counterfactual (rung 3)",
                        caption=f"Monte Carlo. Closed form: {out['analytic']:.2f}"),
            ], justify="start", gap=2),
            fig,
        ])

    regret_view(luck_shared.value)
    return


@app.cell
def _(m11, mo, regret_inputs):
    regret_shared = m11.regret_scm(**regret_inputs, coupling=1.0, seed=4)
    regret_fresh = m11.regret_scm(**regret_inputs, coupling=0.0, seed=4)
    mo.md(f"""
    Two different regrets, and they should not be confused.

    **Decision regret** is a rung-2 quantity: expected win probability of the better action minus the
    one chosen, evaluated with what was knowable before the snap. Here going was worth about
    {100 * regret_shared['ex_ante_regret']:+.1f} points (with rough inputs, and subject to everything
    Module 5 said about hidden confounding). It does not depend on the final score or on the slider.
    It is the right basis for judging the coach.

    **The outcome counterfactual** is rung 3, and it swings from **{regret_shared['p_win_counterfactual']:.2f}**
    (all of the bad luck follows them) to **{regret_fresh['p_win_counterfactual']:.2f}** (none of it
    does). Under fully shared luck, the Jets win the counterfactual game only if they convert and the
    conversion lifts them past the bad luck they were due. A failed attempt cannot help a team that
    lost anyway from a better position. Under fresh luck, the loss tells you nothing and the answer is
    the pre-snap number.

    Which end is right? Neither assumption is defensible as stated. A first down changes the clock, the
    play calls and the Bills' possessions, so the rest of the game would not have replayed
    identically. Some things would carry over: injuries, the matchup, the kicker's day. The honest
    answer to "would they have won?" is a range this wide, and the play-by-play cannot narrow it.

    Monotonicity fails here too: going for it can lose a game the punt would have won. So the
    Northwind shortcut is not available, and that is a property of football, not of the method.

    The lesson generalises to any decision review. Grade decisions with rung 2. Reserve rung 3 for
    questions that are truly about one case (attribution, liability, a post-mortem), and when you
    answer one, show the assumption and the range.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Exercises

    ### Exercise 1 · From two experimental numbers to a counterfactual
    An experiment gives $P(Y=1 \mid do(X=0)) = 0.30$ and $P(Y=1 \mid do(X=1)) = 0.60$. Assume the
    treatment is monotone. A unit was untreated and had $Y=0$. What is the probability it would
    have had $Y=1$ if treated?
    """)
    return


@app.cell
def _():
    # TODO: a probability
    ex1_ps = None
    return (ex1_ps,)


@app.cell(hide_code=True)
def _(ck, ex1_ps, m11, mo):
    mo.vstack([
        ck.check.number(ex1_ps, m11.response_types(0.30, 0.60, 0.0)["ps"], tol=0.005, label="Exercise 1:"),
        ck.check.hint("Under monotonicity nobody is hurt, so the share helped is $p_1 - p_0$. The unit is "
                      "known to have $Y_0 = 0$. What share of those units are helped?"),
        ck.check.solution("""
    ex1_ps = (0.60 - 0.30) / (1 - 0.30)        # 0.4286
    m11.response_types(0.30, 0.60, hurt=0.0)["ps"]
    """, notes="The rung-2 answer would be 0.60. Knowing the unit failed untreated removes the 30% of units "
               "that succeed without treatment, all of whom also succeed with it. Check the other extreme with "
               "`m11.response_types(0.30, 0.60, hurt=0.30)`: the same experiment, and the answer is 0.86."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Bound it without the assumption
    `pc_numbers` holds the six inputs for the loaded accounts: `p_y1`, `p_y0` (from the
    g-computation) and the four joint shares `p_x1_y1`, `p_x1_y0`, `p_x0_y1`, `p_x0_y0`.
    Compute the Tian-Pearl **upper** bound on PN, the probability that an onboarded, renewed
    account needed onboarding. Use the formula in section 6, not `m11.pc_bounds`.
    """)
    return


@app.cell
def _():
    # TODO: the upper bound on PN, from the entries of pc_numbers
    ex2_pn_upper = None
    return (ex2_pn_upper,)


@app.cell(hide_code=True)
def _(ck, ex2_pn_upper, has_truth, mo, pc_result, truth):
    mo.vstack([
        ck.check.number(ex2_pn_upper, pc_result["pn"][1], tol=0.005, label="Exercise 2:"),
        ck.check.hint("$P(y'_0) = 1 - $ `p_y0`. $P(x', y')$ is `p_x0_y0`. $P(x, y)$ is `p_x1_y1`. "
                      "Take the minimum with 1."),
        ck.check.solution("""
    n = pc_numbers
    ex2_pn_upper = min(1.0, ((1 - n["p_y0"]) - n["p_x0_y0"]) / n["p_x1_y1"])
    """, notes="The numerator is the share of accounts that would churn without onboarding, minus the ones "
               "observed doing exactly that. What is left is the largest possible share of 'would churn "
               "without it' accounts hiding among the onboarded. Dividing by the onboarded-and-renewed share "
               "gives the cap."
               + (f" The true PN in the simulator is {truth['pn']:.3f}, at the bottom of the interval, because "
                  "the simulator is monotone." if has_truth else "")),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Abduction in the other direction
    Take the first account that **was** onboarded and **did** renew (index `ex3_account`). Under
    the shared-noise SCM, what is the probability it would have churned without onboarding?
    Its fitted probabilities are `p0_mean[ex3_account]` and `p1_mean[ex3_account]`.

    Work out which values of $U_R$ are consistent with the facts, then which of those give churn
    when not onboarded. If you want to confirm with MCMC, `build_unit_scm` is available.
    """)
    return


@app.cell
def _(np, onboarded_obs, renewed_obs):
    ex3_account = int(np.flatnonzero((onboarded_obs == 1) & (renewed_obs == 1))[0])
    # TODO: P(would have churned without onboarding | onboarded, renewed) for this account
    ex3_pn = None
    return ex3_account, ex3_pn


@app.cell(hide_code=True)
def _(ck, ex3_account, ex3_pn, mo, p0_mean, p1_mean):
    mo.vstack([
        ck.check.number(ex3_pn, float((p1_mean[ex3_account] - p0_mean[ex3_account]) / p1_mean[ex3_account]),
                        tol=0.01, label="Exercise 3:"),
        ck.check.hint("Onboarded and renewed means $U_R < p_1$. It would have churned without onboarding if "
                      "$U_R \\ge p_0$. So the answer is the share of $[0, p_1]$ that lies above $p_0$."),
        ck.check.solution("""
    p0, p1 = p0_mean[ex3_account], p1_mean[ex3_account]
    ex3_pn = (p1 - p0) / p1

    # The same thing by abduction, action, prediction:
    scm = build_unit_scm(0.5, p0, p1)
    with pm.observe(scm, {"onboarded": 1, "renewed": 1}):
        post = pm.sample(draws=2000, random_seed=1, progressbar=False)
    with pm.do(scm, {"onboarded": 0}):
        cf = pm.sample_posterior_predictive(post, var_names=["renewed"], random_seed=1, progressbar=False)
    1 - cf["posterior_predictive"]["renewed"].mean().item()
    """, notes="This is the individual-level PN. It is small: this account's renewal was probably not "
               "caused by the program. Note the denominator changed from $1 - p_0$ to $p_1$ because the "
               "evidence changed. The counterfactual formula always depends on which facts you condition on."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · Score the post-mortem list
    `attribution` has one row per churned, not-onboarded account with the three scores and, for
    simulated data, `truly_saved` (the account's stored `renewed_1`). Take the 100 accounts
    with the highest **churn risk** and compute the share that onboarding would truly have
    saved. Compare it with the PS list in section 7.
    """)
    return


@app.cell
def _():
    # TODO: share of truly_saved among the top 100 by churn_risk
    ex4_saved_share = None
    return (ex4_saved_share,)


@app.cell(hide_code=True)
def _(attribution, ck, ex4_saved_share, has_truth, mo):
    ex4_reference = (float(attribution.sort_values("churn_risk", ascending=False).head(100)["truly_saved"].mean())
                     if has_truth else None)
    mo.vstack([
        ck.check.number(ex4_saved_share, ex4_reference, tol=0.005, label="Exercise 4:"),
        ck.check.hint("`attribution.sort_values('churn_risk', ascending=False).head(100)['truly_saved'].mean()`"),
        ck.check.solution("""
    ex4_saved_share = attribution.sort_values("churn_risk", ascending=False).head(100)["truly_saved"].mean()
    attribution["truly_saved"].mean()     # a random churned account, for comparison
    """, notes="The churn-risk list does worse than picking churned accounts at random. It is a list of the "
               "accounts least likely to have been saved by anything. If CS reviews its 'top churn risks that "
               "churned' to learn what onboarding could have done, it is studying the wrong accounts."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · Regret on 4th and 1
    Change the Jets play to 4th and **1**, with a conversion probability of 0.70. Keep the three
    win probabilities in `regret_inputs`. Under **fully shared** rest-of-game luck, what is the
    probability they would have won had they gone for it, given that they punted and lost?
    """)
    return


@app.cell
def _():
    # TODO: a probability
    ex5_counterfactual_win = None
    return (ex5_counterfactual_win,)


@app.cell(hide_code=True)
def _(ck, ex5_counterfactual_win, m11, mo, regret_inputs):
    ex5_reference = m11.regret_scm(**{**regret_inputs, "p_convert": 0.70}, coupling=1.0, n=1000)["analytic"]
    mo.vstack([
        ck.check.number(ex5_counterfactual_win, ex5_reference, tol=0.01, label="Exercise 5:"),
        ck.check.hint("Abduction: they lost after punting, so $U_{game}$ is uniform on [`wp_punt`, 1]. They win "
                      "in the go world if $U_{game}$ is below the new win probability. A failed attempt leaves "
                      "them below `wp_punt`, so only the converted branch can win."),
        ck.check.solution("""
    r = regret_inputs
    ex5_counterfactual_win = 0.70 * (r["wp_convert"] - r["wp_punt"]) / (1 - r["wp_punt"])
    m11.regret_scm(**{**r, "p_convert": 0.70}, coupling=1.0)   # Monte Carlo and closed form
    """, notes="Raising the conversion chance from about 0.58 to 0.70 moves the answer in proportion. It still "
               "sits far below the pre-snap P(win | go), because the abducted bad luck is carried over. Set "
               "`coupling=0.0` and the same inputs give the pre-snap number."),
    ])
    return


@app.cell(hide_code=True)
def _(acme_analytic, acme_cf, ck, mo, pc_result):
    mo.vstack([
        ck.check.brief("The VP of Customer Success wants names", f"""
    Renewal season is over. She writes:

    *"Two asks. First, send me the list of churned accounts where skipping onboarding cost us the
    renewal. I want the CSMs who made those calls in the room. Second, the team says every onboarded
    account that renewed is a save they should get credit for. Is that fair? I need one number for
    each."*

    Write the reply. It should (1) restate each ask as a counterfactual query with its factual
    conditions, and name it (PN or PS), (2) say what the data alone supports for each and what the
    extra assumption is, (3) explain in two sentences why the list is not "top churn-risk accounts
    that churned", (4) say what you can and cannot claim about any single account, such as Acme, and
    (5) recommend how CSM decisions should be reviewed instead.

    Numbers you may need are in sections 4, 6 and 7 (for Acme: {acme_cf:.2f} by MCMC,
    {acme_analytic:.2f} in closed form).
    """),
        mo.accordion({"Reference answer": mo.md(f"""
    **The two asks.** "Skipping onboarding cost us the renewal" is, for an account that was not onboarded
    and churned, the probability it would have renewed if onboarded: the probability of sufficiency,
    $P(R_1 = 1 \\mid O=0, R=0)$. "Every onboarded renewal is a save" is, for an account that was onboarded
    and renewed, the probability it would have churned otherwise: the probability of necessity,
    $P(R_0 = 0 \\mid O=1, R=1)$.

    **What the data supports.** From the outcome model plus the observed shares, with no assumption about
    mechanism: PS is at least {pc_result['ps'][0]:.2f} and PN is between {pc_result['pn'][0]:.2f} and
    {pc_result['pn'][1]:.2f}. If onboarding never causes an account to churn, which I think is reasonable
    for this program and cannot prove, both sit at the low end: about {pc_result['ps_monotone']:.0%} of the
    not-onboarded churns would have been saved, and about {pc_result['pn_monotone']:.0%} of onboarded
    renewals needed the program. So "every onboarded renewal is a save" overstates credit by a factor of
    about six. Most of those accounts would have renewed anyway.

    **Why not the churn-risk list.** High-risk accounts that churned were mostly going to churn with or
    without us. The accounts onboarding would have saved are the ones that were close to renewing and
    tipped the wrong way, and they sit at the low-risk end of the churned group.

    **Single accounts.** For Acme the estimate is about {acme_analytic:.2f}. That is a probability for
    accounts with Acme's profile that churned, and nobody can verify it for Acme itself. No account on the
    list reaches even one half. I can give you a ranked list with those probabilities. I cannot give you a
    list of accounts where the call was the cause.

    **Reviewing CSMs.** Do not review decisions by outcomes. A CSM who skipped onboarding for an account
    with a small expected lift made a sound call even if it churned. Review against what was knowable at
    the time: was the expected lift for that account (the CATE) high, and did they skip it? That is a
    rung-2 standard, it is estimable, and it does not punish bad luck.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - A counterfactual conditions on what happened and asks about what did not. Experiments identify
      distributions of outcomes under each action. They never show one unit under both, so they
      cannot settle it.
    - An SCM adds the missing piece as an assumption: deterministic assignments and noise that is
      shared across worlds. Different noise structures fit the same data and give different answers.
    - Abduction, action, prediction is ordinary Bayesian inference on the noise, then `pm.do`, then
      a forward pass.
    - Without a mechanism assumption you get bounds on PN and PS. Monotonicity turns the lower bound
      into the answer. Say which one you are reporting.
    - Risk, CATE and PS rank accounts differently because they answer rung-1, rung-2 and rung-3
      questions. Grade decisions with rung 2. Use rung 3 for attribution, with its range.

    **Make it yours.** Take one attribution claim made at work last quarter ("the executive sponsor
    saved that deal", "the outage lost us that renewal"). Write it as PN or PS with its factual
    conditions, then ask whether monotonicity is believable for that cause. For golf: "he laid up
    and missed the cut by one; would he have made it going for the green?" has the same structure as
    the Jets punt, with the rest of the round as the shared luck.

    **Next:** Module 12 takes the untestable assumptions collected across the course, including the
    one in this module, and turns them into sensitivity analyses and a decision the CFO can sign.
    """)
    return


if __name__ == "__main__":
    app.run()

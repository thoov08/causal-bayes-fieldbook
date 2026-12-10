import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="04 · Bayesian estimation of causal effects")


@app.cell
def _():
    import logging
    import warnings

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import statsmodels.formula.api as smf

    import coursekit as ck

    warnings.filterwarnings("ignore")
    logging.getLogger("pymc").setLevel(logging.ERROR)
    logging.getLogger("dowhy").setLevel(logging.ERROR)
    return ck, mo, np, pd, plt, pm, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 4 · Bayesian estimation of causal effects

    **Case:** what did guided onboarding do to renewal and net revenue retention at Northwind, and
    what would extending it be worth? The accounts are simulated, so the true effects are known.
    **Time:** about 2 hours. **You need:** Modules 1 to 3 (the DAG, the backdoor set, the Bayesian workflow).

    By the end you can:

    1. Say why a regression coefficient is not the average treatment effect in general, and predict
       when the two differ.
    2. Estimate ATE, ATT and CATE by g-computation with a Bayesian outcome model, using
       `pm.Data` + `pm.set_data` + `pm.sample_posterior_predictive`, and `pm.do` on a generative model.
    3. Partially pool effects across segments and put past experiments into the prior.
    4. Diagnose overlap, compute inverse-propensity and doubly robust estimates, and explain
       why extreme weights hurt.
    5. Run the same estimand through DoWhy's estimators and refuters, and read a refuter failure
       correctly.
    6. Turn a posterior into a decision: renewals and ARR from extending the program, with uncertainty.

    The habit this module builds: **fix the estimand first, then treat everything after it as
    statistics.** Estimators can be swapped, compared and criticised. The estimand cannot.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m04")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The estimand is fixed. Now it is statistics.

    Modules 1 and 3 did the causal work. Under the accounts DAG, `segment` and `usage_pre` satisfy
    the backdoor criterion for `onboarded → renewed`, so with $X$ = (segment, usage_pre):

    $$E[Y_{t}] \;=\; E_X\big[\,E[Y \mid T=t, X]\,\big]$$

    Everything on the right is observable. What remains is to estimate the inner regression
    $E[Y \mid T, X]$ well and to average it over the right population. The population you average
    over defines **which** effect you get:

    | Estimand | Average $E[Y \mid T=1, X] - E[Y \mid T=0, X]$ over | The business question |
    |---|---|---|
    | ATE | all accounts | "What if onboarding were the default for everyone?" |
    | ATT | accounts that were onboarded | "What did the program deliver for the accounts it served?" |
    | ATU | accounts that were not onboarded | "What would extending it to the rest deliver?" |
    | CATE | accounts in one segment | "Where does it work best?" |

    These are four different numbers whenever effects vary and treated accounts differ from
    untreated ones. Both are true here.
    """)
    return


@app.cell
def _(mo):
    # Bring your own data: set DATA_PATH to a CSV or Parquet file with the columns in
    # ck.saas.ACCOUNT_SCHEMA. Leave it as None to use the simulated accounts and the answer key.
    DATA_PATH = None
    mo.md("`DATA_PATH = None` → using simulated accounts with a known answer key.") if DATA_PATH is None else mo.md(f"Using your data: `{DATA_PATH}`")
    return (DATA_PATH,)


@app.cell
def _(DATA_PATH, ck, np):
    accounts, truth = ck.saas.load_accounts(DATA_PATH)
    has_truth = truth is not None
    n_accounts = len(accounts)
    treated = accounts["onboarded"].to_numpy() == 1
    segment_index = accounts["segment"].cat.codes.to_numpy()
    PRICE_PER_SEAT = 1_200  # assumed list price per seat-year, used only for the ARR translation
    arr = accounts["seats"].to_numpy(float) * PRICE_PER_SEAT

    def true_effects():
        """The answer key as one dict (None for your own data)."""
        if not has_truth:
            return None
        latent = truth["latent"]
        unit = (latent["renewed_1"] - latent["renewed_0"]).to_numpy(float)
        out = {"ATE": truth["ate_renewed"], "ATT": truth["att_renewed"], "ATU": float(unit[~treated].mean())}
        out.update({f"CATE {s}": v for s, v in truth["cate_renewed"].items()})
        return out, unit

    truth_table, unit_effect_true = true_effects() if has_truth else (None, None)
    truth_or_none = lambda key: truth_table[key] if has_truth else None
    accounts.head(6)
    return (
        PRICE_PER_SEAT,
        accounts,
        arr,
        has_truth,
        n_accounts,
        segment_index,
        treated,
        truth,
        truth_or_none,
        truth_table,
        unit_effect_true,
    )


@app.cell
def _(accounts, has_truth, mo, treated, truth_table):
    raw_gap = accounts.loc[treated, "renewed"].mean() - accounts.loc[~treated, "renewed"].mean()
    mo.hstack(
        [mo.stat(f"{raw_gap:+.1%}", label="Raw renewal gap", caption="Rung 1")]
        + ([mo.stat(f"{truth_table[k]:+.1%}", label=f"True {k}", caption="Simulated answer key")
            for k in ("ATE", "ATT", "ATU", "CATE SMB", "CATE Enterprise")] if has_truth else []),
        justify="start", gap=1.5)
    return (raw_gap,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Why a regression coefficient is not the ATE

    Module 1 fitted `nrr ~ onboarded + C(segment) + usage_pre` and read the `onboarded`
    coefficient as the effect, with a warning attached. Here is the warning in full.

    Suppose the effect differs by stratum, $\tau_s$, and you fit a regression with one treatment
    coefficient and stratum dummies. OLS returns a weighted average of the $\tau_s$ with weights

    $$w_s \;\propto\; n_s \, p_s (1 - p_s), \qquad p_s = P(T=1 \mid \text{stratum } s)$$

    The ATE uses $w_s \propto n_s$. The ATT uses $w_s \propto n_s p_s$. OLS gives the most say to
    strata where treatment is closest to a coin flip, because that is where it has the most
    information. That is a sensible thing for a variance-minimising estimator to do. It is
    usually not the question anyone asked.

    ### Try it
    Two equal-sized strata. Set each stratum's effect and its share treated.
    """)
    return


@app.cell
def _(mo):
    toy_effect_a = mo.ui.slider(0, 20, 1, value=14, show_value=True, label="Effect in stratum A")
    toy_effect_b = mo.ui.slider(0, 20, 1, value=2, show_value=True, label="Effect in stratum B")
    toy_share_a = mo.ui.slider(0.05, 0.95, 0.05, value=0.1, show_value=True, label="Share treated in A")
    toy_share_b = mo.ui.slider(0.05, 0.95, 0.05, value=0.5, show_value=True, label="Share treated in B")
    mo.vstack([mo.hstack([toy_effect_a, toy_effect_b], justify="start", gap=2),
               mo.hstack([toy_share_a, toy_share_b], justify="start", gap=2)])
    return toy_effect_a, toy_effect_b, toy_share_a, toy_share_b


@app.cell
def _(mo, np, plt, toy_effect_a, toy_effect_b, toy_share_a, toy_share_b):
    def ols_weight_toy(tau_a, tau_b, p_a, p_b, n=40_000, seed=0):
        rng = np.random.default_rng(seed)
        stratum_b = np.repeat([0.0, 1.0], n // 2)
        t = rng.binomial(1, np.where(stratum_b == 1, p_b, p_a)).astype(float)
        tau = np.where(stratum_b == 1, tau_b, tau_a)
        y = 90 + 5 * stratum_b + tau * t + rng.normal(0, 6, size=n)
        coef = np.linalg.lstsq(np.column_stack([np.ones(n), t, stratum_b]), y, rcond=None)[0][1]
        ate, att, atu = tau.mean(), tau[t == 1].mean(), tau[t == 0].mean()
        w_a = p_a * (1 - p_a) / (p_a * (1 - p_a) + p_b * (1 - p_b))
        return coef, ate, att, atu, w_a

    def ols_weight_view():
        coef, ate, att, atu, w_a = ols_weight_toy(toy_effect_a.value, toy_effect_b.value, toy_share_a.value, toy_share_b.value)
        fig, ax = plt.subplots(figsize=(6.5, 2.5))
        ax.barh(["ATE", "ATT", "ATU", "OLS coefficient"], [ate, att, atu, coef],
                color=["#101828", "#667085", "#98a2b3", "#d9822b"])
        ax.axvline(ate, color="#101828", ls=":", lw=1)
        ax.invert_yaxis()
        ax.set_xlabel("Effect (points)")
        fig.tight_layout()
        return mo.vstack([fig, mo.md(
            f"OLS puts weight **{w_a:.0%}** on stratum A and {1 - w_a:.0%} on B. The ATE puts 50% on each. "
            f"The model is correctly adjusted for the confounder, and its coefficient ({coef:.1f}) still misses the ATE ({ate:.1f}) "
            "whenever the two effects differ and the treated shares are unequally far from one half.")])

    ols_weight_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the default sliders, the program is rare where it works best. OLS mostly reports the
    stratum where it works worst. Set the two effects equal, or the two shares to 0.3 and 0.7
    (equally far from one half), and the gap closes.

    ### How much does it matter in the accounts?

    With a continuous covariate the weights are the squared residuals of treatment after
    regressing it on the controls, summed by segment.
    """)
    return


@app.cell
def _(accounts, has_truth, mo, pd, smf, truth):
    def ols_weight_table():
        resid_sq = smf.ols("onboarded ~ C(segment) + usage_pre", data=accounts).fit().resid ** 2
        by_segment = accounts.assign(resid_sq=resid_sq).groupby("segment", observed=True)
        table = pd.DataFrame({
            "share of accounts (ATE weight)": by_segment.size() / len(accounts),
            "share treated": by_segment["onboarded"].mean(),
            "OLS weight": by_segment["resid_sq"].sum() / resid_sq.sum(),
        })
        if has_truth:
            table["true effect on NRR"] = pd.Series(truth["cate_nrr"])
        return table.round(3)

    ols_weights = ols_weight_table()
    nrr_coefficient = smf.ols("nrr ~ onboarded + C(segment) + usage_pre", data=accounts).fit().params["onboarded"]
    mo.vstack([
        ols_weights,
        mo.md(f"OLS coefficient on NRR: **{nrr_coefficient:.2f}** points."
              + (f" True ATE: **{truth['ate_nrr']:.2f}**. Weighting the true segment effects by the OLS weights gives "
                 f"{(ols_weights['OLS weight'] * ols_weights['true effect on NRR']).sum():.2f}." if has_truth else "")),
    ])
    return nrr_coefficient, ols_weights


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In these accounts the OLS weights sit close to the segment shares, because the treated shares
    (30% to 51%) are all near the middle. The coefficient lands close to the ATE. That is a
    property of this dataset, and you could not have known it without computing the weights. It
    also gives you one number, when the CS team needs the ATT and Finance needs the ATU.

    The fix is to stop asking a coefficient to be an estimand. Model the outcome as flexibly as
    you like, then **compute** the estimand from the model's predictions.

    ## 3. G-computation with a Bayesian outcome model

    G-computation (also called standardisation) follows the identification formula literally:

    1. Fit a model for $E[Y \mid T, X]$.
    2. Predict every account twice: once with $T$ set to 1, once with $T$ set to 0. Keep each
       account's own $X$.
    3. Average the difference over the population the estimand names.

    Doing it with a Bayesian model gives a full posterior for every estimand from one fit, since
    each posterior draw produces its own pair of predictions.

    ### The model

    $$\text{logit}\, P(\text{renewed}_i) = \alpha_{s[i]} + \beta\, u_i + T_i \,(\tau_{s[i]} + \gamma\, u_i)$$

    with $s[i]$ the segment and $u_i$ the pre-treatment usage. The effect of onboarding on the
    logit scale is $\tau_s + \gamma u$: it differs by segment and by usage. Treatment is a
    `pm.Data` container so that it can be overwritten after fitting.
    """)
    return


@app.cell
def _(ck, np, pm):
    def build_outcome_model(data, pooling="none", effect_prior=(0.0, 1.0)):
        """Logistic outcome model for renewal.

        pooling="none": independent priors on the three segment effects.
        pooling="partial": segment effects drawn from a shared distribution (non-centred).
        effect_prior: (mean, sd) of the prior on the onboarding effect, logit scale.
        """
        seg = data["segment"].cat.codes.to_numpy()
        usage = data["usage_pre"].to_numpy(float)
        coords = {"segment": ck.saas.SEGMENTS, "account": np.arange(len(data))}
        with pm.Model(coords=coords) as model:
            onboarded = pm.Data("onboarded", data["onboarded"].to_numpy(float), dims="account")
            alpha = pm.Normal("alpha", 1.0, 1.5, dims="segment")
            b_usage = pm.Normal("b_usage", 0.0, 1.0)
            g_usage = pm.Normal("g_usage", 0.0, 0.5)
            if pooling == "none":
                tau = pm.Normal("tau", effect_prior[0], effect_prior[1], dims="segment")
            else:
                mu_tau = pm.Normal("mu_tau", effect_prior[0], effect_prior[1])
                sd_tau = pm.Gamma("sd_tau", alpha=2, beta=8)
                z_tau = pm.Normal("z_tau", 0.0, 1.0, dims="segment")
                tau = pm.Deterministic("tau", mu_tau + sd_tau * z_tau, dims="segment")
            p = pm.Deterministic(
                "p", pm.math.sigmoid(alpha[seg] + b_usage * usage + onboarded * (tau[seg] + g_usage * usage)),
                dims="account")
            pm.Bernoulli("renewed", p=p, observed=data["renewed"].to_numpy(), dims="account")
        return model

    def stacked(group, name):
        """(chain, draw, ...) DataArray -> numpy array with one row per posterior draw."""
        return group[name].stack(sample=("chain", "draw")).transpose("sample", ...).values

    def fit_outcome_model(data, pooling="none", effect_prior=(0.0, 1.0), seed=4):
        """Prior predictive, fit, posterior predictive and counterfactual predictions for one model."""
        model = build_outcome_model(data, pooling, effect_prior)
        observed_treatment = data["onboarded"].to_numpy(float)
        keep = [v.name for v in model.free_RVs + model.deterministics if v.name != "p"]
        with model:
            prior = pm.sample_prior_predictive(draws=300, random_seed=seed)
            idata = pm.sample(random_seed=seed, progressbar=False, var_names=keep,
                              target_accept=0.95 if pooling == "partial" else 0.8)
            thinned = idata.isel(draw=slice(None, None, 4))  # 1,000 draws are plenty for predictions
            y_rep = stacked(pm.sample_posterior_predictive(thinned, var_names=["renewed"], progressbar=False,
                                                           random_seed=seed)["posterior_predictive"], "renewed")
            counterfactual = {}
            for value in (1.0, 0.0):
                pm.set_data({"onboarded": np.full(len(data), value)})
                predictions = pm.sample_posterior_predictive(thinned, var_names=["p"], predictions=True,
                                                             progressbar=False, random_seed=seed)
                counterfactual[value] = stacked(predictions["predictions"], "p")
            pm.set_data({"onboarded": observed_treatment})  # put the factual treatment back
        return {"model": model, "prior": prior, "idata": idata, "y_rep": y_rep,
                "p1": counterfactual[1.0], "p0": counterfactual[0.0]}

    return build_outcome_model, fit_outcome_model, stacked


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Prior predictive check

    Priors on a logit scale are hard to judge by eye. Push them through the model and look at
    what they imply for two things you have intuitions about: the renewal rate, and the lift
    from onboarding for a typical account.
    """)
    return


@app.cell
def _(accounts, fit_outcome_model):
    fit_main = fit_outcome_model(accounts, pooling="none", seed=4)
    return (fit_main,)


@app.cell
def _(fit_main, mo, np, plt, stacked):
    def prior_predictive_plot(fit):
        prior = fit["prior"]["prior"]
        rate = stacked(fit["prior"]["prior_predictive"], "renewed").mean(axis=1)
        alpha, tau = stacked(prior, "alpha"), stacked(prior, "tau")
        expit = lambda v: 1 / (1 + np.exp(-v))
        lift = (expit(alpha + tau) - expit(alpha)).ravel()
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
        axes[0].hist(rate, bins=30, color="#98a2b3")
        axes[0].set_xlabel("Prior predictive renewal rate (whole book)")
        axes[1].hist(lift, bins=40, color="#98a2b3")
        axes[1].set_xlabel("Prior lift from onboarding, account with average usage")
        fig.tight_layout()
        lo, hi = np.percentile(lift, [2.5, 97.5])
        return fig, lo, hi

    prior_fig, prior_lift_lo, prior_lift_hi = prior_predictive_plot(fit_main)
    mo.vstack([prior_fig, mo.md(
        f"The priors allow renewal rates from roughly 20% to 95% and lifts between **{prior_lift_lo:+.0%}** and "
        f"**{prior_lift_hi:+.0%}** (95% range), centred on zero. That is weak: it rules out nothing a CS leader would "
        "consider possible, and it does not favour a positive effect. Section 7 replaces it with something informed.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Fit and diagnostics
    """)
    return


@app.cell
def _(ck, fit_main):
    ck.check.diagnostics(fit_main["idata"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Posterior predictive check

    The estimand is an average of predicted probabilities within covariate cells, so check the
    model where that matters: does it reproduce the observed renewal rate in each segment, by
    treatment status, for low- and high-usage accounts?
    """)
    return


@app.cell
def _(accounts, fit_main, mo, np, pd, plt):
    def ppc_cells(data, y_rep):
        """Observed renewal rate vs 95% posterior predictive interval in segment x treatment x usage cells."""
        usage_band = np.where(data["usage_pre"] > data["usage_pre"].median(), "high usage", "low usage")
        rows = []
        for seg in data["segment"].cat.categories:
            for t, t_name in ((0, "not onboarded"), (1, "onboarded")):
                for band in ("low usage", "high usage"):
                    mask = ((data["segment"] == seg) & (data["onboarded"] == t)).to_numpy() & (usage_band == band)
                    if mask.sum() < 5:
                        continue
                    lo, hi = np.percentile(y_rep[:, mask].mean(axis=1), [2.5, 97.5])
                    obs = data["renewed"].to_numpy()[mask].mean()
                    rows.append({"cell": f"{seg} · {t_name} · {band}", "n": int(mask.sum()), "observed": obs,
                                 "pred_lo": lo, "pred_hi": hi, "inside": lo <= obs <= hi})
        return pd.DataFrame(rows)

    def ppc_plot(cells):
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ypos = np.arange(len(cells))
        ax.hlines(ypos, cells.pred_lo, cells.pred_hi, color="#98a2b3", lw=5, label="95% posterior predictive")
        ax.plot(cells.observed, ypos, "o", color="#101828", label="observed")
        ax.set_yticks(ypos, cells.cell, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Renewal rate")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    ppc_main = ppc_cells(accounts, fit_main["y_rep"])
    mo.vstack([ppc_plot(ppc_main),
               mo.md(f"**{int(ppc_main.inside.sum())} of {len(ppc_main)}** cells have the observed rate inside the 95% predictive interval.")])
    return ppc_cells, ppc_main


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The model reproduces the renewal rate in the cells it will be averaged over. Diagnostics and
    the predictive check pass, so the parameters can be read.

    ### From parameters to estimands

    `fit_outcome_model` already ran step 2 of g-computation. The core of it is six lines:

    ```python
    with model:
        pm.set_data({"onboarded": np.ones(n)})          # do(onboarded = 1) for every account
        p1 = pm.sample_posterior_predictive(idata, var_names=["p"], predictions=True)
        pm.set_data({"onboarded": np.zeros(n)})         # do(onboarded = 0)
        p0 = pm.sample_posterior_predictive(idata, var_names=["p"], predictions=True)
    effect = p1["predictions"]["p"] - p0["predictions"]["p"]     # dims: chain, draw, account
    ```

    `effect` has one row per posterior draw and one column per account. Every estimand in the
    table of section 1 is an average over a subset of columns, computed draw by draw.
    Predicting the probability `p` instead of simulated 0/1 outcomes removes Bernoulli noise
    that would average out anyway.
    """)
    return


@app.cell
def _(accounts, fit_main, np, pd, treated, truth_table):
    effect_draws = fit_main["p1"] - fit_main["p0"]   # shape: (posterior draws, accounts)

    def summarise_effects(draws, data, is_treated, truth_values=None):
        """Posterior mean and 95% interval for each estimand, from a (draws x accounts) effect matrix."""
        masks = {"ATE": np.ones(len(data), bool), "ATT": is_treated, "ATU": ~is_treated}
        masks.update({f"CATE {s}": (data["segment"] == s).to_numpy() for s in data["segment"].cat.categories})
        rows = []
        for name, mask in masks.items():
            avg = draws[:, mask].mean(axis=1)
            row = {"estimand": name, "accounts": int(mask.sum()), "posterior mean": avg.mean(),
                   "2.5%": np.percentile(avg, 2.5), "97.5%": np.percentile(avg, 97.5)}
            if truth_values is not None:
                row["truth"] = truth_values[name]
                row["covered"] = row["2.5%"] <= row["truth"] <= row["97.5%"]
            rows.append(row)
        return pd.DataFrame(rows)

    effects_main = summarise_effects(effect_draws, accounts, treated, truth_table)
    effects_main.round(3)
    return effect_draws, effects_main, summarise_effects


@app.cell
def _(effect_draws, has_truth, mo, plt, raw_gap, treated, truth_table):
    def estimand_plot():
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        for name, mask, color in (("ATE", slice(None), "#2f6fde"), ("ATT", treated, "#d9822b"), ("ATU", ~treated, "#7a5af8")):
            ax.hist(effect_draws[:, mask].mean(axis=1), bins=40, alpha=0.55, color=color, label=name, density=True)
            if has_truth:
                ax.axvline(truth_table[name], color=color, ls=":", lw=1.5)
        ax.axvline(raw_gap, color="#98a2b3", lw=1.5)
        ax.text(raw_gap, ax.get_ylim()[1] * 0.9, " raw gap", color="#667085", fontsize=8)
        ax.set_xlabel("Effect of onboarding on renewal probability (dotted: truth)")
        ax.set_yticks([])
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([estimand_plot()])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table and the picture together.

    - **One fit, every estimand.** ATT is larger than ATU, because CSMs targeted low-usage
      accounts and the program helps those most. The model recovers that ordering.
    - **The intervals cover the truth, and the posterior means sit about 1.5 points below it.**
      That is the size of the posterior standard deviation, so it is ordinary sampling error.
      The next cell checks that claim instead of asserting it.
    - **The parameters are not the answer.** $\tau_{\text{SMB}}$ is a log-odds shift for an SMB
      account with usage 0. The CATE for SMB averages a probability difference over the actual
      usage distribution of SMB accounts. Only the second is on the scale of the decision.

    ### Is the estimator right on average?

    One simulated dataset cannot separate bias from bad luck. Because the data is simulated, we
    can redraw it. The cell below re-simulates the accounts 30 times and applies the same
    g-computation with a maximum-likelihood fit of the same model (MCMC 30 times would be slow).
    """)
    return


@app.cell
def _(DATA_PATH, ck, mo, np, plt, smf):
    def gcomp_plugin(data, formula="renewed ~ C(segment) + usage_pre + onboarded:C(segment) + onboarded:usage_pre"):
        """G-computation with a maximum-likelihood logistic fit. Returns per-account effect estimates."""
        fit = smf.logit(formula, data=data).fit(disp=0)
        return (fit.predict(data.assign(onboarded=1)) - fit.predict(data.assign(onboarded=0))).to_numpy()

    def recovery_check(reps=30):
        errors = []
        for seed in range(reps):
            sim, sim_truth = ck.saas.simulate_accounts(seed=100 + seed)
            unit = gcomp_plugin(sim)
            errors.append({"ATE": unit.mean() - sim_truth["ate_renewed"],
                           "CATE SMB": unit[(sim.segment == "SMB").to_numpy()].mean() - sim_truth["cate_renewed"]["SMB"]})
        return errors

    def recovery_view():
        if DATA_PATH is not None:
            return None, mo.md("Skipped: this check needs the simulator. With your own data, build a simulator that "
                               "resembles it and run the same check there first.")
        errors = recovery_check()
        fig, ax = plt.subplots(figsize=(6.5, 2.2))
        for i, key in enumerate(("ATE", "CATE SMB")):
            vals = np.array([e[key] for e in errors])
            ax.plot(vals, np.full(len(vals), i), "|", ms=14, color="#2f6fde")
            ax.plot(vals.mean(), i, "o", color="#101828")
        ax.axvline(0, color="#101828", ls=":", lw=1)
        ax.set_yticks([0, 1], ["ATE", "CATE SMB"])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel("Estimate minus truth, 30 re-simulated datasets (dot: mean)")
        fig.tight_layout()
        ate_err = np.array([e["ATE"] for e in errors])
        return errors, mo.vstack([fig, mo.md(
            f"Mean error for the ATE: **{ate_err.mean():+.4f}**, standard deviation {ate_err.std():.4f}. The estimator is "
            "centred on the truth. The dataset used in this notebook is an ordinary draw on the low side.")])

    recovery_errors, recovery_panel = recovery_view()
    recovery_panel
    return gcomp_plugin, recovery_errors


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Build this habit before trusting any estimator on real data: simulate data shaped like
    yours with a known effect, and confirm the estimator recovers it across many draws.

    ### Explore: effects for any subpopulation

    The effect matrix answers questions nobody planned for. Pick a population.
    """)
    return


@app.cell
def _(accounts, mo):
    explore_segment = mo.ui.dropdown(["All segments"] + list(accounts["segment"].cat.categories), value="All segments", label="Segment")
    explore_status = mo.ui.dropdown(["All", "Onboarded", "Not onboarded"], value="Not onboarded", label="Status")
    explore_usage = mo.ui.range_slider(-3, 3, 0.25, value=[-3, 0], show_value=True, label="usage_pre between")
    mo.hstack([explore_segment, explore_status, explore_usage], justify="start", gap=2)
    return explore_segment, explore_status, explore_usage


@app.cell
def _(accounts, effect_draws, explore_segment, explore_status, explore_usage, has_truth, mo, np, plt, treated, unit_effect_true):
    def explore_view():
        mask = accounts["usage_pre"].between(*explore_usage.value).to_numpy()
        if explore_segment.value != "All segments":
            mask = mask & (accounts["segment"] == explore_segment.value).to_numpy()
        if explore_status.value != "All":
            mask = mask & (treated if explore_status.value == "Onboarded" else ~treated)
        if mask.sum() < 20:
            return mo.callout(mo.md(f"Only {int(mask.sum())} accounts match. Widen the selection."), kind="warn")
        avg = effect_draws[:, mask].mean(axis=1)
        lo, hi = np.percentile(avg, [2.5, 97.5])
        fig, ax = plt.subplots(figsize=(6.5, 2.2))
        ax.hist(avg, bins=40, color="#2f6fde", alpha=0.8)
        if has_truth:
            ax.axvline(unit_effect_true[mask].mean(), color="#101828", ls=":")
        ax.set_xlabel("Average effect on renewal probability in this population")
        ax.set_yticks([])
        fig.tight_layout()
        truth_text = f" True value: {unit_effect_true[mask].mean():+.3f}." if has_truth else ""
        return mo.vstack([fig, mo.md(f"**{int(mask.sum())}** accounts. Posterior mean **{avg.mean():+.3f}**, 95% interval "
                                     f"{lo:+.3f} to {hi:+.3f}.{truth_text}")])

    explore_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Narrow the population and the interval widens: fewer accounts carry the estimate, and the
    model leans harder on its functional form. A CATE for 40 accounts is mostly model.

    ### The same idea as an intervention on a generative model: `pm.do`

    `pm.set_data` works because treatment was an input. If the model also describes **how
    treatment was assigned**, treatment is a random variable inside the model, and the
    intervention is graph surgery: `pm.do` replaces that variable with a constant and cuts its
    dependence on its parents. The model below has two parts, mirroring the DAG: who gets
    onboarded, and who renews.
    """)
    return


@app.cell
def _(accounts, ck, n_accounts, np, pm, segment_index, stacked):
    def fit_generative(seed=5):
        usage = accounts["usage_pre"].to_numpy(float)
        coords = {"segment": ck.saas.SEGMENTS, "account": np.arange(n_accounts)}
        with pm.Model(coords=coords) as model:
            # Treatment mechanism: segment and usage_pre cause onboarding.
            a_seg = pm.Normal("a_seg", 0.0, 1.5, dims="segment")
            a_usage = pm.Normal("a_usage", 0.0, 1.0)
            p_onboard = pm.Deterministic("p_onboard", pm.math.sigmoid(a_seg[segment_index] + a_usage * usage), dims="account")
            onboarded = pm.Bernoulli("onboarded", p=p_onboard, observed=accounts["onboarded"].to_numpy(), dims="account")
            # Outcome mechanism: the same structure as before, with onboarded now a model variable.
            alpha = pm.Normal("alpha", 1.0, 1.5, dims="segment")
            b_usage = pm.Normal("b_usage", 0.0, 1.0)
            g_usage = pm.Normal("g_usage", 0.0, 0.5)
            tau = pm.Normal("tau", 0.0, 1.0, dims="segment")
            p_renew = pm.Deterministic(
                "p_renew", pm.math.sigmoid(alpha[segment_index] + b_usage * usage + onboarded * (tau[segment_index] + g_usage * usage)),
                dims="account")
            pm.Bernoulli("renewed", p=p_renew, observed=accounts["renewed"].to_numpy(), dims="account")

            prior = pm.sample_prior_predictive(draws=300, random_seed=seed)
            idata = pm.sample(random_seed=seed, progressbar=False,
                              var_names=["a_seg", "a_usage", "alpha", "b_usage", "g_usage", "tau"])
            thinned = idata.isel(draw=slice(None, None, 4))
            propensity = stacked(pm.sample_posterior_predictive(thinned, var_names=["p_onboard"], predictions=True,
                                                                progressbar=False, random_seed=seed)["predictions"], "p_onboard")
        renew_under = {}
        for value in (1, 0):
            with pm.do(model, {"onboarded": np.full(n_accounts, value)}) as intervened:
                predictions = pm.sample_posterior_predictive(thinned, var_names=["p_renew"], predictions=True,
                                                             progressbar=False, random_seed=seed)
            renew_under[value] = stacked(predictions["predictions"], "p_renew")
        return {"model": model, "prior": prior, "idata": idata, "propensity": propensity,
                "p1": renew_under[1], "p0": renew_under[0]}

    fit_gen = fit_generative()
    return (fit_gen,)


@app.cell
def _(accounts, ck, effect_draws, fit_gen, mo, np, pd, stacked):
    def generative_report():
        prior_pp = fit_gen["prior"]["prior_predictive"]
        prior_treated = stacked(prior_pp, "onboarded").mean(axis=1)
        prior_renewed = stacked(prior_pp, "renewed").mean(axis=1)
        # Posterior predictive check on the treatment mechanism: calibration by propensity decile.
        score = fit_gen["propensity"].mean(axis=0)
        decile = pd.qcut(score, 10, labels=False)
        calib = pd.DataFrame({"decile": decile, "predicted": score, "observed": accounts["onboarded"].to_numpy()}).groupby("decile").mean()
        max_gap = float((calib.predicted - calib.observed).abs().max())
        do_ate = (fit_gen["p1"] - fit_gen["p0"]).mean(axis=1)
        set_ate = effect_draws.mean(axis=1)
        return mo.vstack([
            mo.md(f"**Prior predictive.** Share onboarded ranges {np.percentile(prior_treated, 2.5):.0%} to {np.percentile(prior_treated, 97.5):.0%}, "
                  f"renewal rate {np.percentile(prior_renewed, 2.5):.0%} to {np.percentile(prior_renewed, 97.5):.0%}: wide and plausible."),
            ck.check.diagnostics(fit_gen["idata"]),
            mo.md(f"**Posterior predictive, treatment mechanism.** Within deciles of the predicted onboarding probability, predicted "
                  f"and observed onboarding rates differ by at most **{max_gap:.3f}**. The outcome mechanism is the model already "
                  "checked above."),
            mo.md(f"**ATE by `pm.do`:** {do_ate.mean():+.4f} (95% interval {np.percentile(do_ate, 2.5):+.4f} to {np.percentile(do_ate, 97.5):+.4f}). "
                  f"**ATE by `pm.set_data`:** {set_ate.mean():+.4f} ({np.percentile(set_ate, 2.5):+.4f} to {np.percentile(set_ate, 97.5):+.4f})."),
        ])

    generative_report()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two routes agree up to Monte Carlo error, as they must: they are the same computation.
    `pm.do` earns its keep when the model has more structure than one regression: a mediator
    with its own equation, several outcomes, or latent variables. Then "set the input column"
    has no meaning and graph surgery does. Module 11 comes back to it for counterfactuals.

    The treatment half of the generative model was not wasted. It is a **propensity model**,
    and section 5 uses its output.

    ## 4. Partial pooling of segment effects

    The model above gave each segment its own effect with an independent prior. A hierarchical
    prior says the three effects are draws from a common distribution:

    $$\tau_s = \mu_\tau + \sigma_\tau z_s, \qquad z_s \sim N(0, 1)$$

    Segments with little data borrow strength from the others. How much is decided by
    $\sigma_\tau$, which the data informs.

    Three groups carry very little information about a between-group standard deviation, so
    the likelihood cannot rule out $\sigma_\tau = 0$. With a half-normal prior that produces a
    funnel and divergent transitions, even with the non-centred form above (about 20 divergences
    at the default settings on this data). Two changes fix it and both are modelling statements, not
    tricks: a prior on $\sigma_\tau$ that keeps it off zero, `Gamma(2, 8)` with mean 0.25, which
    says "segments differ somewhat"; and a higher `target_accept`. With only three segments the
    result is sensitive to this prior. That is a property of the problem, and you should say so
    when you report it.

    Pooling matters most when data is scarce. So the comparison runs twice: on all accounts,
    and on an **early snapshot**, a random 600 accounts, as if you had been asked the question when
    the program was young.
    """)
    return


@app.cell
def _(accounts, fit_outcome_model):
    early = accounts.sample(600, random_state=2).reset_index(drop=True)
    early_treated = early["onboarded"].to_numpy() == 1
    fit_full_pooled = fit_outcome_model(accounts, pooling="partial", seed=6)
    fit_early = fit_outcome_model(early, pooling="none", seed=7)
    fit_early_pooled = fit_outcome_model(early, pooling="partial", seed=8)
    return early, early_treated, fit_early, fit_early_pooled, fit_full_pooled


@app.cell
def _(ck, mo, np, ppc_cells, stacked):
    def workflow_report(fit, data, label):
        """Compact prior-predictive, diagnostics and posterior-predictive summary for one fit."""
        prior = fit["prior"]["prior"]
        expit = lambda v: 1 / (1 + np.exp(-v))
        lift = (expit(stacked(prior, "alpha") + stacked(prior, "tau")) - expit(stacked(prior, "alpha"))).ravel()
        cells = ppc_cells(data, fit["y_rep"])
        return mo.vstack([
            mo.md(f"**{label}.** Prior lift, 95% range: {np.percentile(lift, 2.5):+.0%} to {np.percentile(lift, 97.5):+.0%}. "
                  f"Posterior predictive: {int(cells.inside.sum())} of {len(cells)} cells inside the 95% interval."),
            ck.check.diagnostics(fit["idata"]),
        ])

    return (workflow_report,)


@app.cell
def _(accounts, early, fit_early, fit_early_pooled, fit_full_pooled, mo, workflow_report):
    mo.accordion({
        "Workflow checks for the three new fits (open to verify)": mo.vstack([
            workflow_report(fit_full_pooled, accounts, "All accounts, partial pooling"),
            workflow_report(fit_early, early, "Early snapshot, no pooling"),
            workflow_report(fit_early_pooled, early, "Early snapshot, partial pooling"),
        ])
    })
    return


@app.cell
def _(accounts, ck, early, fit_early, fit_early_pooled, fit_full_pooled, fit_main, has_truth, mo, np, pd, plt, truth_table):
    def cate_summary(fit, data, label):
        draws = fit["p1"] - fit["p0"]
        rows = []
        for seg in ck.saas.SEGMENTS:
            avg = draws[:, (data["segment"] == seg).to_numpy()].mean(axis=1)
            rows.append({"fit": label, "segment": seg, "mean": avg.mean(), "lo": np.percentile(avg, 2.5),
                         "hi": np.percentile(avg, 97.5), "sd": avg.std()})
        return rows

    pooling_table = pd.DataFrame(
        cate_summary(fit_main, accounts, "all 4,000 · no pooling") + cate_summary(fit_full_pooled, accounts, "all 4,000 · partial")
        + cate_summary(fit_early, early, "snapshot of 600 · no pooling") + cate_summary(fit_early_pooled, early, "snapshot of 600 · partial"))

    def pooling_plot():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), sharex=True)
        for ax, prefix in zip(axes, ("all 4,000", "snapshot of 600")):
            for offset, (kind, color) in enumerate((("no pooling", "#2f6fde"), ("partial", "#d9822b"))):
                part = pooling_table[pooling_table.fit == f"{prefix} · {kind}"]
                ypos = np.arange(3) + 0.18 * (offset * 2 - 1)
                ax.hlines(ypos, part.lo, part.hi, color=color, lw=2.5, label=kind)
                ax.plot(part["mean"], ypos, "o", color=color)
            if has_truth:
                ax.plot([truth_table[f"CATE {s}"] for s in ck.saas.SEGMENTS], np.arange(3), "|", color="#101828", ms=22, mew=2,
                        label="truth (all accounts)")
            ax.set_yticks(np.arange(3), ck.saas.SEGMENTS)
            ax.invert_yaxis()
            ax.set_title(prefix + " accounts", fontsize=10, loc="left")
            ax.set_xlabel("CATE on renewal probability")
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    def pooling_text():
        width = lambda label: (pooling_table[pooling_table.fit == label].hi - pooling_table[pooling_table.fit == label].lo).mean()
        text = (f"Average interval width, snapshot of 600: **{width('snapshot of 600 · no pooling'):.3f}** without pooling, "
                f"**{width('snapshot of 600 · partial'):.3f}** with. All 4,000: {width('all 4,000 · no pooling'):.3f} and {width('all 4,000 · partial'):.3f}.")
        if has_truth:
            target = np.array([truth_table[f"CATE {s}"] for s in ck.saas.SEGMENTS])
            rmse = lambda label: float(np.sqrt(((pooling_table[pooling_table.fit == label]["mean"].to_numpy() - target) ** 2).mean()))
            text += (f" Root-mean-square error of the three posterior means against the truth, snapshot of 600: "
                     f"**{rmse('snapshot of 600 · no pooling'):.3f}** without pooling, **{rmse('snapshot of 600 · partial'):.3f}** with. "
                     f"All 4,000: {rmse('all 4,000 · no pooling'):.3f} and {rmse('all 4,000 · partial'):.3f}.")
        return mo.md(text)

    mo.vstack([pooling_plot(), pooling_text()])
    return (pooling_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With all 4,000 accounts the two fits nearly coincide. Each segment has enough data to speak
    for itself, the intervals tighten a little, and Enterprise is pulled slightly toward the others.
    On the simulated data the error against the truth is about the same either way.

    With 600 accounts the picture changes. Unpooled, Mid-Market looks like the best segment by a
    wide margin and SMB like one of the worst, which is the reverse of the truth. That ordering is
    noise: each estimate rests on 110 to 320 accounts. Partial pooling pulls the three toward
    their common mean, the intervals shrink by about a fifth, and the error against the truth
    falls by roughly 40%. Pooling did not find the true ordering either. It declined to believe
    a ranking the data could not support, which is the right call when someone is about to
    reallocate CSMs on the strength of a segment chart.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Propensity scores: the other half of the problem

    G-computation models the outcome. The alternative is to model the **treatment**: the
    propensity score $e(x) = P(T=1 \mid X=x)$. If $X$ is a valid backdoor set, then so is the
    single number $e(X)$. Reweighting each account by the inverse of the probability of the
    treatment it actually received builds a pseudo-population in which treatment is unrelated
    to $X$:

    $$\widehat{\text{ATE}}_{\text{IPW}} = \frac{\sum_i T_i Y_i / e_i}{\sum_i T_i / e_i} - \frac{\sum_i (1-T_i) Y_i / (1-e_i)}{\sum_i (1-T_i) / (1-e_i)}$$

    This needs no outcome model. It needs two other things: a correct propensity model, and
    **positivity**, meaning every kind of account has a real chance of both treatments,
    $0 < e(x) < 1$. Positivity is the one identification assumption you can look at directly.

    ### Overlap diagnostics

    The propensity scores below are the posterior means of `p_onboard` from the generative model.
    """)
    return


@app.cell
def _(fit_gen, mo, np, plt, treated):
    propensity = fit_gen["propensity"].mean(axis=0)
    ipw_weights = np.where(treated, 1 / propensity, 1 / (1 - propensity))

    def effective_n(w):
        return float(w.sum() ** 2 / (w ** 2).sum())

    def overlap_plot():
        fig, ax = plt.subplots(figsize=(7, 2.6))
        bins = np.linspace(0, 1, 41)
        ax.hist(propensity[treated], bins=bins, alpha=0.6, color="#d9822b", label="onboarded", density=True)
        ax.hist(propensity[~treated], bins=bins, alpha=0.6, color="#2f6fde", label="not onboarded", density=True)
        ax.set_xlabel("Estimated propensity to be onboarded")
        ax.set_yticks([])
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([
        overlap_plot(),
        mo.hstack([
            mo.stat(f"{propensity.min():.2f} to {propensity.max():.2f}", label="Range of propensity scores"),
            mo.stat(f"{((propensity < 0.05) | (propensity > 0.95)).mean():.1%}", label="Accounts outside [0.05, 0.95]"),
            mo.stat(f"{ipw_weights.max():.1f}", label="Largest weight"),
            mo.stat(f"{effective_n(ipw_weights[treated]):.0f} of {int(treated.sum())}", label="Effective n, onboarded"),
            mo.stat(f"{effective_n(ipw_weights[~treated]):.0f} of {int((~treated).sum())}", label="Effective n, not onboarded"),
        ], justify="start", gap=1.5),
    ])
    return effective_n, ipw_weights, propensity


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Overlap here is good. The two histograms share their whole range, almost no account has a
    propensity near 0 or 1, and the weights cost only a modest share of the sample. That will
    not be true of every dataset you meet, so the next cell breaks it on purpose.

    ### Why extreme weights hurt

    A toy with one confounder $x$, true effect 0.5, and $e(x) = \text{logistic}(k\,x)$. Raise $k$
    and treatment becomes nearly deterministic in $x$. The weights use the **true** propensity,
    so nothing is misspecified. Compare IPW with outcome regression over 300 datasets of 1,000 rows.
    """)
    return


@app.cell
def _(mo):
    weight_k = mo.ui.slider(0.5, 4, 0.25, value=2.5, show_value=True, label="Selection strength k")
    weight_clip = mo.ui.slider(0, 0.2, 0.01, value=0.0, show_value=True, label="Clip propensities to [c, 1 − c]")
    mo.hstack([weight_k, weight_clip], justify="start", gap=2)
    return weight_clip, weight_k


@app.cell
def _(mo, np, plt, weight_clip, weight_k):
    def weight_toy(k, clip, reps=300, n=1000, seed=3):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(reps, n))
        e = 1 / (1 + np.exp(-k * x))
        t = (rng.uniform(size=(reps, n)) < e).astype(float)
        y = 1 + 0.5 * t + x + rng.normal(size=(reps, n))
        e_used = np.clip(e, clip, 1 - clip) if clip > 0 else e
        w1, w0 = t / e_used, (1 - t) / (1 - e_used)
        ipw = (w1 * y).sum(1) / w1.sum(1) - (w0 * y).sum(1) / w0.sum(1)
        reg = np.array([np.linalg.lstsq(np.column_stack([np.ones(n), t[r], x[r]]), y[r], rcond=None)[0][1] for r in range(reps)])
        ess = ((w1 + w0).sum(1) ** 2 / ((w1 + w0) ** 2).sum(1)).mean()
        return ipw, reg, float((w1 + w0).max(1).mean()), float(ess)

    def weight_view():
        ipw, reg, max_w, ess = weight_toy(weight_k.value, weight_clip.value)
        fig, ax = plt.subplots(figsize=(7, 2.6))
        bins = np.linspace(-0.5, 1.5, 61)
        ax.hist(np.clip(ipw, -0.5, 1.5), bins=bins, alpha=0.6, color="#d9822b", label="IPW")
        ax.hist(np.clip(reg, -0.5, 1.5), bins=bins, alpha=0.6, color="#2f6fde", label="outcome regression")
        ax.axvline(0.5, color="#101828", ls=":")
        ax.set_xlabel("Estimate across 300 datasets (truth 0.5)")
        ax.set_yticks([])
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return mo.vstack([fig, mo.md(
            f"IPW: mean **{ipw.mean():.3f}**, sd **{ipw.std():.3f}**. Outcome regression: mean {reg.mean():.3f}, sd {reg.std():.3f}. "
            f"Typical largest weight: **{max_w:.0f}**. Effective sample size: **{ess:.0f}** of 1,000.")])

    weight_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At $k = 2.5$ a handful of accounts carry most of the estimate: one unlikely-treated account
    with a weight near 100 can decide the answer, and the effective sample size is about a quarter
    of the rows. IPW's spread is about four times that of the regression, and in samples this
    size it also drifts off centre. Clipping the propensities buys the variance back and pays
    heavily in bias, because it changes the pseudo-population. There is no setting of the clip
    slider that is free.

    The outcome regression looks immune. It is not: it gets its stability by extrapolating a
    line into regions where one treatment arm has almost no data. Here the line is the true
    model, so extrapolation is free. On real data, poor overlap means **your functional form is
    doing the work**, whichever estimator you choose. The weights make that visible. The
    regression hides it.

    ### IPW and doubly robust estimates for the accounts

    The **augmented IPW** (AIPW) estimator combines both models:

    $$\widehat{\text{ATE}}_{\text{AIPW}} = \frac{1}{n} \sum_i \Big[ \hat\mu_1(x_i) - \hat\mu_0(x_i) + \frac{T_i\,(Y_i - \hat\mu_1(x_i))}{\hat e_i} - \frac{(1-T_i)\,(Y_i - \hat\mu_0(x_i))}{1-\hat e_i} \Big]$$

    It starts from g-computation and adds a weighted correction built from the outcome model's
    residuals. It is consistent if **either** the outcome model or the propensity model is right.
    The table tests that claim by deliberately breaking each model: the "wrong" versions leave
    out `usage_pre`.
    """)
    return


@app.cell
def _(accounts, has_truth, mo, np, pd, smf, truth_table):
    def hajek_ipw(y, t, e):
        return float((t * y / e).sum() / (t / e).sum() - ((1 - t) * y / (1 - e)).sum() / ((1 - t) / (1 - e)).sum())

    def aipw(y, t, e, mu1, mu0):
        return float((mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)).mean())

    def nuisance_models(data):
        """Right and wrong versions of the propensity and outcome models (maximum likelihood, for speed)."""
        e = {"right": smf.logit("onboarded ~ C(segment) + usage_pre", data).fit(disp=0).predict(data).to_numpy(),
             "wrong": smf.logit("onboarded ~ C(segment)", data).fit(disp=0).predict(data).to_numpy()}
        formulas = {"right": "renewed ~ C(segment) + usage_pre + onboarded:C(segment) + onboarded:usage_pre",
                    "wrong": "renewed ~ C(segment) + onboarded:C(segment)"}
        mu = {}
        for key, formula in formulas.items():
            fit = smf.logit(formula, data).fit(disp=0)
            mu[key] = (fit.predict(data.assign(onboarded=1)).to_numpy(), fit.predict(data.assign(onboarded=0)).to_numpy())
        return e, mu

    def robustness_table(data):
        y, t = data["renewed"].to_numpy(float), data["onboarded"].to_numpy(float)
        e, mu = nuisance_models(data)
        rows = []
        for out_key in ("right", "wrong"):
            for ps_key in ("right", "wrong"):
                rows.append({"outcome model": out_key, "propensity model": ps_key,
                             "g-computation": float((mu[out_key][0] - mu[out_key][1]).mean()),
                             "IPW": hajek_ipw(y, t, e[ps_key]),
                             "AIPW": aipw(y, t, e[ps_key], *mu[out_key])})
        return pd.DataFrame(rows)

    robustness = robustness_table(accounts)
    mo.vstack([
        mo.md(f"True ATE: **{truth_table['ATE']:.3f}**" if has_truth else "No answer key for your data."),
        robustness.round(3),
    ])
    return aipw, hajek_ipw, nuisance_models, robustness


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read it row by row.

    - **Both right:** the three estimators agree to the third decimal. Agreement between an
      outcome-model estimator and a weighting estimator is reassuring, because they fail in different ways.
    - **One wrong:** the estimator that depends on the broken model collapses to the raw gap.
      AIPW holds in both rows.
    - **Both wrong:** nothing saves you. "Doubly robust" means two chances, and both models here
      omit the same confounder. Double robustness protects against a bad functional form. It does
      not protect against a bad adjustment set, which is an identification failure and no
      estimator's business.

    A Bayesian version of AIPW exists (plug posterior draws of both models into the formula),
    and Module 9 returns to heterogeneous effects with machine-learning estimators. For a well-specified parametric
    model with good overlap, as here, g-computation alone is as good and simpler to explain.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The same estimand through DoWhy, and the refuter battery

    DoWhy wraps the five steps. Identification returns the backdoor estimand from Module 3, and
    `estimate_effect` runs any of several estimators against it. The value of the library at this
    step is the **refuters**: automated attempts to break the estimate.

    | Refuter | What it does | A healthy result |
    |---|---|---|
    | Placebo treatment | Replaces treatment with a permuted copy | New effect near 0 |
    | Random common cause | Adds an independent random covariate | Effect unchanged |
    | Data subset | Re-estimates on random 80% subsets | Effect roughly unchanged |
    | Unobserved common cause | Simulates a confounder you did not measure | Shows how fast the effect erodes |

    The first three test the **statistics**. Passing them says the estimator is stable and is
    not manufacturing effects. They say nothing about whether the DAG is right. Only the fourth
    speaks to the causal assumption, and it answers "how bad would it have to be?", not "is it there?".
    """)
    return


@app.cell
def _(accounts, ck, np, pd):
    from dowhy import CausalModel

    def dowhy_battery(simulations=30):
        model = CausalModel(data=accounts.drop(columns="account_id"), treatment="onboarded", outcome="renewed",
                            graph=ck.dags.to_dot(ck.saas.ACCOUNT_DAG))
        estimand = model.identify_effect()
        methods = {
            "linear regression": ("backdoor.linear_regression", {}),
            "propensity stratification": ("backdoor.propensity_score_stratification", {"num_strata": 10}),
            "propensity weighting": ("backdoor.propensity_score_weighting", {}),
        }
        rows, estimates = [], {}
        for label, (method, params) in methods.items():
            est = model.estimate_effect(estimand, method_name=method, method_params=params)
            estimates[label] = est
            placebo = model.refute_estimate(estimand, est, method_name="placebo_treatment_refuter",
                                            placebo_type="permute", num_simulations=simulations, random_seed=1)
            common = model.refute_estimate(estimand, est, method_name="random_common_cause",
                                           num_simulations=simulations, random_seed=1)
            subset = model.refute_estimate(estimand, est, method_name="data_subset_refuter", subset_fraction=0.8,
                                           num_simulations=simulations, random_seed=1)
            rows.append({"estimator": label, "estimate": est.value, "placebo treatment": float(placebo.new_effect),
                         "random common cause": float(common.new_effect), "80% subsets": float(subset.new_effect)})
        strengths = np.array([0.01, 0.03, 0.05, 0.10])
        # One call per cell. Passing arrays to DoWhy 0.14 lets the simulated flips accumulate across the grid.
        hidden = lambda on_t, on_y: float(model.refute_estimate(
            estimand, estimates["linear regression"], method_name="add_unobserved_common_cause",
            confounders_effect_on_treatment="binary_flip", confounders_effect_on_outcome="binary_flip",
            effect_strength_on_treatment=on_t, effect_strength_on_outcome=on_y, random_seed=1).new_effect)
        grid = np.array([[hidden(on_t, on_y) for on_y in strengths] for on_t in strengths])
        return str(estimand), pd.DataFrame(rows), strengths, grid

    dowhy_estimand_text, dowhy_table, sens_strengths, sens_grid = dowhy_battery()
    dowhy_table.round(3)
    return dowhy_estimand_text, dowhy_table, sens_grid, sens_strengths


@app.cell
def _(accounts, dowhy_table, hajek_ipw, mo, np, smf):
    def placebo_by_hand(reps=30, seed=0):
        """Permute treatment, refit the propensity model, re-weight. Returns the placebo effects."""
        rng = np.random.default_rng(seed)
        y = accounts["renewed"].to_numpy(float)
        out = []
        for rep in range(reps):
            fake = accounts.assign(onboarded=rng.permutation(accounts["onboarded"].to_numpy()))
            e = smf.logit("onboarded ~ C(segment) + usage_pre", fake).fit(disp=0).predict(fake).to_numpy()
            out.append(hajek_ipw(y, fake["onboarded"].to_numpy(float), e))
        return np.array(out)

    placebo_effects = placebo_by_hand()
    dowhy_placebo_ipw = float(dowhy_table.loc[dowhy_table.estimator == "propensity weighting", "placebo treatment"].iloc[0])
    mo.callout(mo.md(
        f"**One refuter fails: investigate before you conclude.** For the weighting estimator, DoWhy's placebo effect is "
        f"**{dowhy_placebo_ipw:+.3f}**, nowhere near zero, while the other two estimators pass. A failure confined to one "
        "estimator points at that estimator, not at the DAG. Here the cause is in the tool: DoWhy (0.14) stores the propensity "
        "scores fitted on the real treatment in its data frame and reuses them for the permuted treatment instead of refitting. "
        f"A placebo test written by hand, which permutes treatment, refits the propensity model and re-weights, gives "
        f"**{placebo_effects.mean():+.3f}** (sd {placebo_effects.std():.3f} over {len(placebo_effects)} permutations). "
        "The estimator is fine. Know what your refuter actually computes."), kind="warn")
    return (placebo_effects,)


@app.cell
def _(dowhy_table, mo, plt, sens_grid, sens_strengths):
    def sensitivity_plot():
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        image = ax.imshow(sens_grid, cmap="RdBu", vmin=-0.12, vmax=0.12, origin="lower")
        ticks = range(len(sens_strengths))
        ax.set_xticks(ticks, [f"{s:.0%}" for s in sens_strengths])
        ax.set_yticks(ticks, [f"{s:.0%}" for s in sens_strengths])
        ax.set_xlabel("Share of accounts whose outcome it flips")
        ax.set_ylabel("Share whose treatment it flips")
        for i in ticks:
            for j in ticks:
                ax.text(j, i, f"{sens_grid[i, j]:+.3f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.8, label="Estimate after adding it")
        fig.tight_layout()
        return fig

    original = float(dowhy_table.loc[dowhy_table.estimator == "linear regression", "estimate"].iloc[0])
    mo.vstack([
        sensitivity_plot(),
        mo.md(f"**Unobserved common cause.** The linear-regression estimate is {original:+.3f}. Each cell re-estimates it after "
              "simulating a hidden confounder that flips treatment for the stated share of accounts and the outcome for the stated "
              "share, in the same accounts. One simulation per cell, so read the trend and not the third decimal."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The estimate erodes steadily and does not vanish anywhere on this grid: a hidden factor
    that flipped treatment and outcome for 10% of accounts would cut the effect roughly in half.
    Whether such a factor is plausible is a question for people who know how CSMs choose
    accounts. In this simulation one exists by construction (`champion` affects renewal and is
    partly blocked by `usage_pre`), and the estimate survives it. Module 12 replaces this
    crude simulation with sensitivity analysis calibrated to observed covariates.

    Across estimators the picture is consistent: three methods with different statistical
    assumptions give 0.099 to 0.106 on the simulated accounts, next to a Bayesian g-computation
    estimate of 0.099. When estimators that share an estimand disagree by more than their
    uncertainty, one of them has a broken statistical assumption. Find it before averaging anything.

    ## 7. Priors on effects: where past experiments go

    The weak prior in section 3 pretended you knew nothing about onboarding programs. You rarely
    know nothing. Suppose Northwind ran two small randomised pilots in earlier years, and together
    they suggest a lift of about 8 points with a standard error of about 4. (This backstory is
    invented for the exercise. The simulator has no pilots.)

    A prior on the effect is where that evidence belongs. Three cautions:

    - Encode the pilots **with a discount**. Different cohort, different playbook, different year:
      widen the prior beyond the pilots' own standard error.
    - Put the prior on the model's scale. The model's effect is a log-odds shift. Near a baseline
      renewal rate $p$, a lift of $\delta$ points is about $\delta / (p(1-p))$ on the logit scale.
    - An informative prior matters when data is thin and fades as data accumulates. If it still
      dominates with 4,000 accounts, it is too tight.

    ### Try it

    Set the prior. The picture combines it with the evidence in the **early snapshot** (600
    accounts, weak prior) and in all accounts, using a normal approximation so that it updates instantly.
    """)
    return


@app.cell
def _(mo):
    prior_mean_pts = mo.ui.slider(-5, 20, 1, value=8, show_value=True, label="Prior mean lift (points)")
    prior_sd_pts = mo.ui.slider(1, 20, 1, value=6, show_value=True, label="Prior sd (points)")
    mo.hstack([prior_mean_pts, prior_sd_pts], justify="start", gap=2)
    return prior_mean_pts, prior_sd_pts


@app.cell
def _(effect_draws, fit_early, mo, np, plt, prior_mean_pts, prior_sd_pts):
    def conjugate_view(m0, s0):
        grid = np.linspace(-15, 30, 400)
        normal = lambda m, s: np.exp(-0.5 * ((grid - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.8), sharex=True)
        notes = []
        for ax, (label, draws) in zip(axes, (("snapshot of 600", (fit_early["p1"] - fit_early["p0"]).mean(axis=1) * 100),
                                              ("all accounts", effect_draws.mean(axis=1) * 100))):
            m, s = draws.mean(), draws.std()
            precision = 1 / s0 ** 2 + 1 / s ** 2
            post_m, post_s = (m0 / s0 ** 2 + m / s ** 2) / precision, precision ** -0.5
            ax.plot(grid, normal(m0, s0), color="#98a2b3", label="prior")
            ax.plot(grid, normal(m, s), color="#2f6fde", label="data (weak-prior posterior)")
            ax.plot(grid, normal(post_m, post_s), color="#d9822b", lw=2, label="posterior")
            ax.set_title(label, fontsize=10, loc="left")
            ax.set_xlabel("ATE on renewal (points)")
            ax.set_yticks([])
            notes.append(f"**{label}:** data {m:.1f} ± {s:.1f}, posterior **{post_m:.1f} ± {post_s:.1f}**, "
                         f"weight on the prior {1 / s0 ** 2 / precision:.0%}")
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return mo.vstack([fig, mo.md(". ".join(notes) + ". Normal approximation.")])

    conjugate_view(prior_mean_pts.value, prior_sd_pts.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With 600 accounts the prior carries real weight and pulls a noisy estimate toward the pilots.
    With 4,000 it barely registers. Try a confident wrong prior (mean 20, sd 2): the early
    posterior follows it, and the full data fights back only partly. A tight prior is a strong
    claim, and the picture shows what you are betting.

    ### The real fit

    The approximation treats the ATE as one normal quantity. The model has three segment effects
    on a logit scale. The cell below refits the hierarchical model on the early snapshot with the
    pilots' prior on the average effect $\mu_\tau$: 8 points with sd 6, converted to the logit scale.
    """)
    return


@app.cell
def _(early, fit_outcome_model):
    def pilot_prior_logit(lift_pts=8.0, sd_pts=6.0):
        base = early.loc[early.onboarded == 0, "renewed"].mean()
        scale = base * (1 - base)
        return lift_pts / 100 / scale, sd_pts / 100 / scale

    pilot_prior = pilot_prior_logit()
    fit_early_informed = fit_outcome_model(early, pooling="partial", effect_prior=pilot_prior, seed=9)
    return fit_early_informed, pilot_prior


@app.cell
def _(early, early_treated, effects_main, fit_early, fit_early_informed, fit_early_pooled, has_truth, mo, pd, pilot_prior,
      summarise_effects, truth_table, workflow_report):
    def prior_comparison():
        frames = []
        for label, fit in (("weak prior, no pooling", fit_early), ("weak prior, partial pooling", fit_early_pooled),
                           ("pilot prior, partial pooling", fit_early_informed)):
            table = summarise_effects(fit["p1"] - fit["p0"], early, early_treated)
            frames.append(table[table.estimand.isin(["ATE", "CATE SMB", "CATE Enterprise"])].assign(fit=label))
        out = pd.concat(frames)[["fit", "estimand", "posterior mean", "2.5%", "97.5%"]]
        out["later, all accounts"] = out["estimand"].map(effects_main.set_index("estimand")["posterior mean"])
        if has_truth:
            out["truth"] = out["estimand"].map(truth_table)
        return out.sort_values(["estimand", "fit"]).reset_index(drop=True)

    prior_table = prior_comparison()
    mo.vstack([
        mo.md(f"Pilot prior on the logit scale: mean **{pilot_prior[0]:.2f}**, sd **{pilot_prior[1]:.2f}**."),
        mo.accordion({"Workflow checks for the pilot-prior fit": workflow_report(fit_early_informed, early, "Early snapshot, pilot prior")}),
        prior_table.round(3),
    ])
    return (prior_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On the simulated snapshot the pilot prior agrees with the data, so it moves the ATE very
    little and narrows its interval. Its visible work is on the segments: the Enterprise interval
    without pooling or prior information runs from clearly negative to nearly 20 points, and with
    both it is about 0 to 15. The prior and the pooling do the same kind of job, which is to stop a
    small sample from telling a dramatic story.

    Two honest limits. If the pilots had been wrong, the prior would have pulled the estimate
    the wrong way with the same confidence, and only more data would have corrected it. And a
    prior is evidence about the **effect**. It does nothing about confounding: no prior on
    $\tau$ repairs a missing confounder.

    ## 8. From posterior to decision

    The CFO does not want a posterior for the ATE. She wants to know what extending the program
    buys. That is a question about the **untreated** accounts, so the relevant draws are the
    columns of the effect matrix for accounts that were not onboarded.

    For any set of accounts $S$, each posterior draw gives the expected extra renewals
    $\sum_{i \in S} (p_{1i} - p_{0i})$ and the expected extra renewed ARR
    $\sum_{i \in S} (p_{1i} - p_{0i}) \cdot \text{ARR}_i$. ARR here is seats times an assumed
    list price of $1,200 per seat-year.

    Choose how many accounts to add, how to pick them, and what one onboarding costs.
    """)
    return


@app.cell
def _(mo, treated):
    decide_n = mo.ui.slider(100, int((~treated).sum()), 100, value=800, show_value=True, label="Accounts to add")
    decide_rule = mo.ui.dropdown(["At random", "Highest expected lift in renewal", "Highest expected ARR gain"],
                                 value="At random", label="Chosen")
    decide_cost = mo.ui.slider(0, 5000, 250, value=1500, show_value=True, label="Cost per onboarding ($)")
    mo.hstack([decide_n, decide_rule, decide_cost], justify="start", gap=2)
    return decide_cost, decide_n, decide_rule


@app.cell
def _(arr, effect_draws, np, treated, unit_effect_true):
    def extension_value(n_add, rule, cost, draws=effect_draws, seed=0):
        """Posterior for extra renewals, extra renewed ARR and net value of onboarding n_add more accounts."""
        candidates = np.flatnonzero(~treated)
        lift = draws[:, candidates].mean(axis=0)
        if rule == "At random":
            chosen = np.random.default_rng(seed).choice(candidates, size=min(n_add, len(candidates)), replace=False)
        else:
            score = lift if rule == "Highest expected lift in renewal" else lift * arr[candidates]
            chosen = candidates[np.argsort(-score)[:n_add]]
        renewals = draws[:, chosen].sum(axis=1)
        arr_gain = (draws[:, chosen] * arr[chosen]).sum(axis=1)
        out = {"chosen": chosen, "renewals": renewals, "arr_gain": arr_gain, "net": arr_gain - cost * len(chosen)}
        if unit_effect_true is not None:
            out["true_renewals"] = float(unit_effect_true[chosen].sum())
            out["true_arr_gain"] = float((unit_effect_true[chosen] * arr[chosen]).sum())
        return out

    return (extension_value,)


@app.cell
def _(accounts, decide_cost, decide_n, decide_rule, extension_value, mo, np, plt):
    def decision_view():
        res = extension_value(decide_n.value, decide_rule.value, decide_cost.value)
        interval = lambda v: np.percentile(v, [5, 95])
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.6))
        axes[0].hist(res["renewals"], bins=40, color="#2f6fde", alpha=0.8)
        axes[0].set_xlabel("Extra renewals")
        axes[1].hist(res["net"] / 1e6, bins=40, color="#d9822b", alpha=0.8)
        axes[1].axvline(0, color="#101828", lw=1)
        axes[1].set_xlabel("Extra renewed ARR minus program cost ($M)")
        if "true_renewals" in res:
            axes[0].axvline(res["true_renewals"], color="#101828", ls=":")
            axes[1].axvline((res["true_arr_gain"] - decide_cost.value * len(res["chosen"])) / 1e6, color="#101828", ls=":")
        for ax in axes:
            ax.set_yticks([])
        fig.tight_layout()
        mix = accounts.iloc[res["chosen"]]["segment"].value_counts(normalize=True).reindex(accounts["segment"].cat.categories).fillna(0)
        r_lo, r_hi = interval(res["renewals"])
        a_lo, a_hi = interval(res["arr_gain"])
        stats = mo.hstack([
            mo.stat(f"{res['renewals'].mean():.0f}", label="Extra renewals", caption=f"90% interval {r_lo:.0f} to {r_hi:.0f}"),
            mo.stat(f"${res['arr_gain'].mean() / 1e6:.2f}M", label="Extra renewed ARR", caption=f"90% interval ${a_lo / 1e6:.2f}M to ${a_hi / 1e6:.2f}M"),
            mo.stat(f"{(res['net'] > 0).mean():.0%}", label="P(ARR gain exceeds cost)"),
            mo.stat(" / ".join(f"{v:.0%}" for v in mix), label="Mix: SMB / Mid-Market / Enterprise"),
        ], justify="start", gap=1.5)
        truth_note = (mo.md(f"Dotted lines: what would actually happen to these accounts in the simulation "
                            f"({res['true_renewals']:.0f} extra renewals, ${res['true_arr_gain'] / 1e6:.2f}M)." )
                      if "true_renewals" in res else mo.md(""))
        return mo.vstack([stats, fig, truth_note])

    decision_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What the controls show on the simulated accounts, at 800 accounts and $1,500 each:

    - **At random:** about 73 extra renewals and $3.0M of renewed ARR against a $1.2M cost. The
      probability that ARR gained exceeds cost is about 99%.
    - **Highest expected lift:** about 130 extra renewals from the same 800 slots. The rule picks
      mostly low-usage SMB accounts, where the program works best and contracts are small.
    - **Highest expected ARR gain:** about 90 extra renewals and more than twice the ARR, because
      it moves toward Mid-Market and Enterprise. A small lift on a 180-seat contract is worth more
      than a large lift on an 11-seat one.

    "Which accounts?" depends on whether the goal is logos or dollars, and the posterior answers
    both from the same matrix.

    Three cautions before this goes in a deck. The simulated truth for the random 800 (95
    renewals) sits just above the 90% interval: this dataset's estimates run about 1.5 points low,
    as section 3 showed, and intervals miss sometimes. Second, ranking accounts by their posterior
    mean and then reporting the mean of the top group is optimistic by construction, since
    some accounts rank high because of estimation error. Shrinkage helps and a holdout is better.
    Third, the ARR figure counts renewed ARR for one year and takes the $1,200 seat price as
    given. Those are accounting choices, and they move the answer more than the statistics do.

    ## 9. Exercises

    The effect matrix `effect_draws` (posterior draws × accounts) and the helpers above are all
    you need. `treated` is a boolean array marking onboarded accounts.

    ### Exercise 1 · The ATT from the effect matrix
    Compute the posterior mean of the ATT for renewal.
    """)
    return


@app.cell
def _():
    # TODO: posterior mean of the average effect among onboarded accounts
    ex1_att = None
    return (ex1_att,)


@app.cell(hide_code=True)
def _(ck, ex1_att, mo, truth_or_none):
    mo.vstack([
        ck.check.number(ex1_att, truth_or_none("ATT"), tol=0.03, label="Exercise 1:"),
        ck.check.hint("Select the columns of `effect_draws` for treated accounts, average across accounts within each draw, "
                      "then average the draws."),
        ck.check.solution("""
    att_draws = effect_draws[:, treated].mean(axis=1)   # one ATT per posterior draw
    ex1_att = att_draws.mean()
    """, notes="Keep `att_draws`: its percentiles are the credible interval. Averaging over accounts first and draws second "
               "is what makes this a posterior for the estimand instead of a pile of account-level numbers."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · A credible interval for Enterprise
    Give the 95% credible interval for the CATE in the Enterprise segment. Then answer for
    yourself: does it exclude zero, and would you stop onboarding Enterprise accounts on this evidence?
    """)
    return


@app.cell
def _():
    # TODO: lower and upper end of the 95% interval
    ex2_lower = None
    ex2_upper = None
    return ex2_lower, ex2_upper


@app.cell(hide_code=True)
def _(ck, ex2_lower, ex2_upper, mo, truth_or_none):
    mo.vstack([
        ck.check.interval(ex2_lower, ex2_upper, truth_or_none("CATE Enterprise"), label="Exercise 2:", max_width=0.15),
        ck.check.hint("`np.percentile(draws, [2.5, 97.5])` on the per-draw average over Enterprise accounts."),
        ck.check.solution("""
    enterprise = (accounts["segment"] == "Enterprise").to_numpy()
    ex2_lower, ex2_upper = np.percentile(effect_draws[:, enterprise].mean(axis=1), [2.5, 97.5])
    """, notes="The effect in Enterprise is small and the interval is wide relative to it. Whether to keep onboarding "
               "Enterprise accounts depends on the ARR at stake per account, which is large. A small lift on a large "
               "contract can beat a large lift on a small one. Section 8 does that arithmetic."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · G-computation for NRR
    Estimate the ATE of onboarding on `nrr` (in points) by standardisation. Fit an OLS outcome
    model that lets the effect vary by segment and usage, predict every account under both
    treatments, and average the difference. A maximum-likelihood fit is fine here.
    """)
    return


@app.cell
def _():
    # TODO: the ATE on NRR, in points
    ex3_ate_nrr = None
    return (ex3_ate_nrr,)


@app.cell(hide_code=True)
def _(ck, ex3_ate_nrr, has_truth, mo, truth):
    mo.vstack([
        ck.check.number(ex3_ate_nrr, truth["ate_nrr"] if has_truth else None, tol=1.0, label="Exercise 3:", fmt=".2f"),
        ck.check.hint("`smf.ols('nrr ~ C(segment) + usage_pre + onboarded:C(segment) + onboarded:usage_pre', accounts)`, then "
                      "`fit.predict(accounts.assign(onboarded=1))` minus the same with `onboarded=0`."),
        ck.check.solution("""
    ex3_fit = smf.ols("nrr ~ C(segment) + usage_pre + onboarded:C(segment) + onboarded:usage_pre", data=accounts).fit()
    ex3_unit = ex3_fit.predict(accounts.assign(onboarded=1)) - ex3_fit.predict(accounts.assign(onboarded=0))
    ex3_ate_nrr = ex3_unit.mean()
    """, notes="`ex3_unit[treated].mean()` is the ATT and a group-by on segment gives the CATEs, from the same fit. "
               "To get a posterior, put the same linear predictor in a PyMC model with a Normal likelihood and reuse the "
               "`pm.set_data` pattern."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · IPW by hand
    Estimate the ATE on renewal by inverse-propensity weighting, using the `propensity` array from
    section 5 and the normalised (Hájek) form of the estimator.
    """)
    return


@app.cell
def _():
    # TODO: the IPW estimate of the ATE on renewal
    ex4_ipw = None
    return (ex4_ipw,)


@app.cell(hide_code=True)
def _(ck, ex4_ipw, mo, truth_or_none):
    mo.vstack([
        ck.check.number(ex4_ipw, truth_or_none("ATE"), tol=0.03, label="Exercise 4:"),
        ck.check.hint("Weighted mean of `renewed` among the onboarded with weights `1 / propensity`, minus the weighted mean "
                      "among the rest with weights `1 / (1 - propensity)`. `np.average(values, weights=...)` does it."),
        ck.check.solution("""
    y = accounts["renewed"].to_numpy(float)
    ex4_ipw = (np.average(y[treated], weights=1 / propensity[treated])
               - np.average(y[~treated], weights=1 / (1 - propensity[~treated])))
    """, notes="For the ATT, leave the treated unweighted and weight the untreated by `propensity / (1 - propensity)`: "
               "that reshapes the untreated group to look like the treated one."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · What would extending to everyone deliver?
    Compute the 90% credible interval for the number of **extra renewals** if every account that
    was not onboarded had been. (`extension_value` can do it, or use the effect matrix directly.)
    """)
    return


@app.cell
def _():
    # TODO: 5th and 95th percentile of extra renewals among the un-onboarded accounts
    ex5_lower = None
    ex5_upper = None
    return ex5_lower, ex5_upper


@app.cell(hide_code=True)
def _(ck, ex5_lower, ex5_upper, has_truth, mo, treated, unit_effect_true):
    mo.vstack([
        ck.check.interval(ex5_lower, ex5_upper, float(unit_effect_true[~treated].sum()) if has_truth else None,
                          label="Exercise 5:", max_width=200, fmt=".0f"),
        ck.check.hint("Sum (not average) the columns of `effect_draws` for `~treated` within each draw, then take percentiles."),
        ck.check.solution("""
    extra = effect_draws[:, ~treated].sum(axis=1)
    ex5_lower, ex5_upper = np.percentile(extra, [5, 95])
    """, notes="This is the ATU multiplied by the number of untreated accounts. It is the posterior for the *expected* count. "
               "The realised count adds binomial noise on top, which matters for small N and is minor at this scale."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 6 · A placebo test for the g-computation estimator
    Permute the `onboarded` column, re-run `gcomp_plugin` on the permuted data, and take the mean
    of the per-account effects. Repeat 20 times and store the **average** placebo effect.
    A sound estimator returns something near zero.
    """)
    return


@app.cell
def _():
    # TODO: mean placebo effect over 20 permutations
    ex6_placebo = None
    return (ex6_placebo,)


@app.cell(hide_code=True)
def _(ck, ex6_placebo, mo):
    mo.vstack([
        ck.check.passed(None if ex6_placebo is None else abs(float(ex6_placebo)) < 0.01, label="Exercise 6:",
                        ok="The placebo effect is within a point of zero. The estimator does not manufacture effects.",
                        fail="Expected a placebo effect within 0.01 of zero. Did you permute the treatment column and average over 20 runs?"),
        ck.check.hint("`accounts.assign(onboarded=rng.permutation(accounts['onboarded'].to_numpy()))` inside a loop."),
        ck.check.solution("""
    rng = np.random.default_rng(0)
    placebo_runs = [gcomp_plugin(accounts.assign(onboarded=rng.permutation(accounts["onboarded"].to_numpy()))).mean()
                    for i in range(20)]
    ex6_placebo = np.mean(placebo_runs)
    """, notes="Passing tells you the machinery is sound. It cannot tell you the adjustment set is right: a permuted "
               "treatment is unrelated to every confounder, measured or not."),
    ])
    return


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The CFO has budget for 800 more onboardings", """
    *"CS wants $1.2M to onboard 800 more accounts next year, at about $1,500 each. They say onboarding lifts renewal by
    11 points. I have three questions. Is 11 the right number for the accounts we would add? Which 800? And how sure are
    you that we get our money back in renewed ARR?"*

    Write the one-page reply. It should (1) name the estimand her decision needs and say why it is not the ATE,
    (2) give the expected extra renewals and renewed ARR for 800 accounts under at least two selection rules, with
    intervals, (3) state the probability that renewed ARR exceeds the program cost, (4) say which assumptions the
    numbers rest on, separating the causal one from the statistical ones, and (5) say what would change your mind.

    Use the controls in section 8, or call `extension_value(800, rule, 1500)` in new cells.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **The number you need is not 11.** Eleven points is roughly the average effect over all accounts.
    Your decision concerns accounts we have **not** onboarded, and CS has already taken the ones it expected to
    benefit most. For the remaining accounts I estimate a lift of about 9 points (95% interval roughly 7 to 12).

    **What 800 onboardings buy.** Chosen at random from the un-onboarded book: about 73 extra renewals (90% interval
    56 to 90) and about $3.0M in renewed ARR ($1.7M to $4.4M). Chosen for the largest expected ARR gain: about 90
    extra renewals and about $7.3M ($4.0M to $10.8M), with the mix shifting from SMB toward Mid-Market and Enterprise.
    Chosen for the largest lift in renewal rate: about 130 extra renewals and $3.8M, mostly SMB.

    **Do we get the money back?** At $1,500 per account the program costs $1.2M. The probability that renewed ARR
    exceeds that is about 99% even with random selection. The decision is not close. The choice that matters is the
    selection rule, and that depends on whether you are managing logo retention or dollars.

    **What this rests on.** The causal assumption: once we account for segment and pre-program usage, CSMs did not
    select accounts on anything else that also drives renewal. I cannot verify that from data. A hidden factor
    would need to shift treatment and outcome for about one account in ten to halve the estimate. The statistical
    assumptions: a logistic model with segment-specific effects that vary with usage. It reproduces observed renewal
    rates in every segment-by-usage cell, and a weighting estimator that uses no outcome model gives the same answer.
    The accounting assumptions: $1,200 per seat-year and one year of renewed ARR.

    **What would change my mind.** Evidence that CSMs chose accounts on a signal we do not record. The cheapest
    protection is to randomise which 800 of the eligible accounts get the program in the first two quarters. That
    costs nothing extra and converts the main assumption into a fact.

    (In this simulation the random 800 would in fact yield about 95 extra renewals and $3.2M: the estimate is
    somewhat conservative here.)
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - After identification the estimand is fixed and estimation is statistics. Estimators are
      interchangeable tools, and their disagreement is a diagnostic.
    - A regression coefficient is a variance-weighted average of stratum effects. Compute the
      estimand from predictions instead: fit, set treatment to 1 and to 0, average over the
      population the question names.
    - A Bayesian outcome model gives posteriors for ATE, ATT, ATU and any CATE from one fit.
      Partial pooling and informative priors matter when data is thin and fade as it grows.
    - Propensity scores make overlap visible. Extreme weights mean the data has little to say and
      the model is filling in. Doubly robust estimators give you two chances to get a model right.
    - Refuters test the statistics. Only sensitivity analysis speaks to hidden confounding, and
      a failing refuter can be the tool's fault.

    **Make it yours.** Take one program at work with a targeting rule (a discount, a CSM tier, an
    enablement session). Write its estimand as ATT or ATU, whichever the next budget decision
    needs. For a sports version: estimate the effect of going for it on fourth down on win
    probability by g-computation, with `ck.nfl.fourth_downs`, and ask where overlap fails
    (fourth and long in your own territory).

    **Next:** Module 5 takes the same workflow to real data with no answer key: NFL fourth-down
    decisions.
    """)
    return


if __name__ == "__main__":
    app.run()

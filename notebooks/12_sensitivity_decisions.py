import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="12 · Sensitivity analysis and Bayesian decisions")


@app.cell
def _():
    import logging
    import warnings

    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import statsmodels.formula.api as smf
    from dowhy import CausalModel

    import coursekit as ck
    from coursekit.scenarios import m12_sensitivity as m12

    warnings.filterwarnings("ignore")
    logging.getLogger("dowhy").setLevel(logging.ERROR)
    return CausalModel, az, ck, m12, mo, np, pd, plt, pm, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 12 · Sensitivity analysis and Bayesian decisions

    **Case:** the guided onboarding program again, with the question the CFO asks:
    *"Should we fund it for everyone, and how sure are you?"*
    **Time:** about 2 hours. **You need:** Modules 3 and 4 (identification, Bayesian estimation),
    Module 9 (CATE) helps.

    By the end you can:

    1. Say how strong a hidden confounder would have to be to overturn an estimate, by hand
       (omitted variable bias, robustness value, benchmarks) and with DoWhy.
    2. Put the hidden confounder in a Bayesian model, and explain why its posterior is its prior.
    3. Run the cheap routine checks: negative controls, placebos, measurement error, missing outcomes.
    4. Turn a posterior into a decision in dollars: expected utility, asymmetric loss, the value
       of perfect information and of a randomised pilot, and a targeting policy.
    5. Write the one-page report an executive can act on.

    Every estimate in Modules 4 to 11 rested on an assumption that the data cannot check. This
    module is about what to do with that fact. The answer has two halves. First, measure how
    much the conclusion depends on the assumption. Second, notice that the CFO did not ask for
    an effect. She asked for a decision, and a decision can be robust when the estimate is not.

    Everything below is simulated, so each claim can be checked against a known truth.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m12")
    return


@app.cell
def _(mo):
    # Bring your own data: set DATA_PATH to a CSV or Parquet file with the columns in
    # m12.SCHEMA (ck.saas.ACCOUNT_SCHEMA plus arr, nrr_prior, webinar_invited, usage_proxy,
    # nrr_recorded). Leave it as None to use the simulated accounts and the answer key.
    DATA_PATH = None
    mo.md("`DATA_PATH = None` → using simulated accounts with a known answer key.") if DATA_PATH is None else mo.md(f"Using your data: `{DATA_PATH}`")
    return (DATA_PATH,)


@app.cell
def _(DATA_PATH, ck, m12):
    accounts, truth = m12.load(DATA_PATH)
    has_truth = truth is not None
    SEGMENTS = ck.saas.SEGMENTS
    seg_idx = accounts["segment"].cat.codes.to_numpy()
    seg_n = accounts.groupby("segment", observed=False).size().to_numpy()
    seg_arr_total = accounts.groupby("segment", observed=False)["arr"].sum().to_numpy()
    accounts[["account_id", "segment", "arr", "usage_pre", "onboarded", "nrr", "nrr_prior",
              "webinar_invited", "usage_proxy", "nrr_recorded"]].head(6)
    return SEGMENTS, accounts, has_truth, seg_arr_total, seg_idx, seg_n, truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The estimate we are about to stress

    **Query (rung 2).** $\text{ATE} = E[\text{NRR}_{O=1} - \text{NRR}_{O=0}]$: the change in net
    revenue retention, in points, if every account were onboarded versus none. The outcome is
    `nrr` so that effects convert to dollars: one NRR point on an account is 1% of its `arr`.

    **Model.** The DAG from Module 1 with `nrr` as the outcome, plus this module's extra columns.
    Dashed nodes are latent.
    """)
    return


@app.cell
def _(ck, m12):
    ck.dags.draw(m12.DAG, latent=m12.LATENT, treatment="onboarded", outcome="nrr",
                 adjusted=("segment", "usage_pre"), figsize=(10, 5.4))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Identify.** `{segment, usage_pre}` satisfies the backdoor criterion. `champion` is latent,
    but its only route into `onboarded` runs through `usage_pre`. The assumption doing the work:
    *CSMs choose accounts using nothing that also drives NRR, beyond segment and early usage.*
    No test on this table can confirm that. It is a claim about how CSMs behave.

    **Estimate.** OLS for now, because the sensitivity algebra in the next section is exact for
    OLS. The Bayesian version follows in section 4.
    """)
    return


@app.cell
def _(accounts, smf):
    ADJUST_FULL = ["C(segment)", "usage_pre"]
    ADJUST_SHORT = ["C(segment)"]

    def make_formula(lhs, terms):
        return f"{lhs} ~ " + (" + ".join(terms) if terms else "1")

    full_fit = smf.ols(make_formula("nrr", ["onboarded"] + ADJUST_FULL), data=accounts).fit()
    short_fit = smf.ols(make_formula("nrr", ["onboarded"] + ADJUST_SHORT), data=accounts).fit()
    naive_fit = smf.ols("nrr ~ onboarded", data=accounts).fit()
    return ADJUST_FULL, ADJUST_SHORT, full_fit, make_formula, naive_fit, short_fit


@app.cell
def _(full_fit, has_truth, mo, naive_fit, truth):
    mo.hstack([
        mo.stat(f"{naive_fit.params['onboarded']:+.2f} pts", label="Naive gap", caption="nrr ~ onboarded"),
        mo.stat(f"{full_fit.params['onboarded']:+.2f} pts", label="Backdoor-adjusted",
                caption=f"segment + usage_pre, s.e. {full_fit.bse['onboarded']:.2f}"),
        mo.stat(f"{truth['ate_nrr']:+.2f} pts" if has_truth else "unknown", label="True ATE",
                caption="Known only because the data is simulated"),
    ], justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The adjusted estimate is right because the simulator was written so that the adjustment set
    is right. With real data you would not get the third tile. Everything from here on is about
    working without it.

    ## 2. How strong would a hidden confounder have to be?

    Suppose an unmeasured variable $U$ belongs in the regression. The classic omitted variable
    bias result says the coefficient you estimated without it is off by

    $$\widehat{\text{bias}} \;=\; \underbrace{\hat\delta}_{\text{effect of } U \text{ on } Y}\times\underbrace{\hat\lambda}_{\text{imbalance of } U \text{ across treatment}}$$

    where both terms are conditional on the covariates you did adjust for. A confounder needs
    **both** links. Nobody has intuitions about $\delta$ and $\lambda$ for a variable they have never
    seen, so Cinelli and Hazlett rewrote the same identity on a scale people can argue about, the
    share of leftover variance $U$ explains:

    $$|\widehat{\text{bias}}| \;=\; \text{se}(\hat\tau)\,\sqrt{\text{df}\;\frac{R^2_{Y\sim U\mid T,X}\;R^2_{T\sim U\mid X}}{1-R^2_{T\sim U\mid X}}}$$

    | Symbol | Plain reading |
    |---|---|
    | $R^2_{T\sim U\mid X}$ | Of the variation in who got onboarded that segment and usage do not explain, the share $U$ explains |
    | $R^2_{Y\sim U\mid T,X}$ | Of the variation in NRR left after treatment and covariates, the share $U$ explains |
    | Robustness value $RV$ | The value both $R^2$ would need to reach, together, to move the estimate to zero |

    This is an algebraic identity for OLS. It assumes nothing about the distribution of $U$, and
    $U$ can stand for several hidden variables at once. The three functions below are the
    whole method.
    """)
    return


@app.cell
def _(make_formula, np, smf):
    def partial_r2(data, lhs, terms, drop):
        """Share of the residual variance of `lhs` (given the other terms) explained by `drop`."""
        with_fit = smf.ols(make_formula(lhs, terms), data=data).fit()
        without_fit = smf.ols(make_formula(lhs, [t for t in terms if t != drop]), data=data).fit()
        return 1 - with_fit.ssr / without_fit.ssr

    def robustness_value(fit, term="onboarded", q=1.0):
        """R2 that a confounder needs with BOTH treatment and outcome to cut the estimate by q*100%."""
        f = q * abs(fit.tvalues[term]) / np.sqrt(fit.df_resid)
        return 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)

    def ovb_bias(fit, r2_y, r2_t, term="onboarded"):
        """Absolute bias in the coefficient of `term` from a confounder with these partial R2."""
        return fit.bse[term] * np.sqrt(fit.df_resid * r2_y * r2_t / (1 - r2_t))

    def benchmark_bound(data, covariates, bench, k=1.0, outcome="nrr", treatment="onboarded"):
        """Partial R2 (with treatment, with outcome) of a hidden confounder that is k times as
        strong as the observed covariate `bench` (Cinelli and Hazlett 2020, section 4.4)."""
        r2_t_bench = partial_r2(data, treatment, covariates, bench)
        r2_y_bench = partial_r2(data, outcome, [treatment] + covariates, bench)
        r2_t = k * r2_t_bench / (1 - r2_t_bench)
        if r2_t >= 1:
            return 1.0, 1.0
        r2_ux = k * r2_t_bench**2 / ((1 - k * r2_t_bench) * (1 - r2_t_bench))
        r2_y = ((np.sqrt(k) + np.sqrt(r2_ux)) / np.sqrt(1 - r2_ux)) ** 2 * r2_y_bench / (1 - r2_y_bench)
        return float(r2_t), float(min(r2_y, 1.0))

    return benchmark_bound, ovb_bias, partial_r2, robustness_value


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Move the confounder yourself

    Drag the two strengths. The bars show the adjusted estimate if the confounder pushes the
    estimate down, and if it pushes it up. The formula gives the size of the bias. The **sign is
    yours to argue** from how treatment is assigned.
    """)
    return


@app.cell
def _(mo):
    r2_t_slider = mo.ui.slider(0, 0.5, 0.01, value=0.06, show_value=True,
                               label="R² of U with treatment, given covariates")
    r2_y_slider = mo.ui.slider(0, 0.95, 0.01, value=0.20, show_value=True,
                               label="R² of U with outcome, given treatment and covariates")
    mo.hstack([r2_t_slider, r2_y_slider], justify="start", gap=2)
    return r2_t_slider, r2_y_slider


@app.cell
def _(ADJUST_FULL, accounts, benchmark_bound, full_fit, mo, np, ovb_bias, plt, r2_t_slider,
      r2_y_slider, robustness_value):
    def sensitivity_contour(fit, data, covariates, benchmarks, point):
        est = fit.params["onboarded"]
        grid_t, grid_y = np.meshgrid(np.linspace(0, 0.5, 120), np.linspace(0, 1, 120))
        adjusted = est - ovb_bias(fit, grid_y, grid_t)
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        levels = np.round(np.linspace(est * -0.5, est, 7), 1)
        lines = ax.contour(grid_t, grid_y, adjusted, levels=sorted(set(levels) - {0.0}), colors="#98a2b3", linewidths=0.8)
        ax.clabel(lines, fmt="%.1f", fontsize=8)
        ax.contour(grid_t, grid_y, adjusted, levels=[0], colors="#d92d20", linewidths=1.8)
        rv = robustness_value(fit)
        ax.plot(rv, rv, "o", color="#d92d20")
        ax.annotate(f"RV = {rv:.0%}", (rv, rv), textcoords="offset points", xytext=(6, 4), fontsize=9, color="#d92d20")
        rows = []
        for bench, k in benchmarks:
            bt, by = benchmark_bound(data, covariates, bench, k)
            label = f"{k:g}× {bench.replace('C(', '').replace(')', '')}"
            ax.plot(bt, by, "D", color="#101828", ms=5)
            ax.annotate(label, (bt, by), textcoords="offset points", xytext=(6, -10), fontsize=8)
            rows.append((label, bt, by, ovb_bias(fit, by, bt)))
        ax.plot(*point, "*", color="#2f6fde", ms=14)
        ax.set_xlabel("R² of U with treatment, given covariates")
        ax.set_ylabel("R² of U with outcome, given T and covariates")
        ax.set_title("Estimate after removing a confounder that biased it upward\n(red line: effect is zero)", fontsize=10, loc="left")
        fig.tight_layout()
        return fig, rows

    full_contour_fig, full_benchmark_rows = sensitivity_contour(
        full_fit, accounts, ADJUST_FULL, [("usage_pre", 0.5), ("usage_pre", 1.0), ("C(segment)", 1.0)],
        (r2_t_slider.value, r2_y_slider.value))
    slider_bias = ovb_bias(full_fit, r2_y_slider.value, r2_t_slider.value)
    mo.hstack([
        full_contour_fig,
        mo.vstack([
            mo.stat(f"{slider_bias:.2f} pts", label="Bias from your U (blue star)"),
            mo.stat(f"{full_fit.params['onboarded'] - slider_bias:+.2f} pts", label="Estimate if U inflated it"),
            mo.stat(f"{full_fit.params['onboarded'] + slider_bias:+.2f} pts", label="Estimate if U masked it"),
        ]),
    ], justify="start", gap=2)
    return full_benchmark_rows, sensitivity_contour


@app.cell
def _(full_benchmark_rows, full_fit, mo, pd, robustness_value):
    full_rv = robustness_value(full_fit)
    full_benchmark_table = pd.DataFrame(full_benchmark_rows, columns=[
        "hidden confounder as strong as", "R² with treatment", "R² with outcome", "max bias (pts)"]).round(3)
    full_benchmark_table["estimate if it inflated the effect"] = (full_fit.params["onboarded"] - full_benchmark_table["max bias (pts)"]).round(2)
    mo.vstack([
        mo.md(f"""
    ### Reading it

    **Robustness value: {full_rv:.0%}.** A hidden confounder would have to explain {full_rv:.0%} of the
    leftover variance of *both* onboarding and NRR to take the estimate to zero. Whether that is
    a lot depends on the domain, so compare it with something you have measured. The diamonds
    do that: each one asks what would happen if $U$ were as strong as an observed covariate.
    """),
        full_benchmark_table,
        mo.md(r"""
    `usage_pre` is the strongest driver of retention anyone at Northwind can name. A hidden
    variable as strong as `usage_pre` again (and unrelated to it) would bias the estimate by at
    most about half its size. The effect would shrink and stay clearly positive. That is a
    statement you can defend in a meeting: *to explain this away you need something that drives
    retention harder than early usage does, and that CSMs select on far more strongly than they
    select on usage.*

    Two limits to keep in view. The benchmark is a yardstick, and it says nothing about whether
    such a variable exists. And the bound is on the size of the bias. If CSMs pick strugglers,
    hidden selection masks the effect and the truth is larger.

    **E-values** are the same idea for a risk ratio: $E = RR + \sqrt{RR\,(RR-1)}$ is the risk
    ratio a confounder would need with both treatment and outcome to explain away an observed
    $RR$. Use them for binary outcomes reported as ratios. The logic and the limits are identical.
    """),
    ])
    return (full_rv,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The same analysis in DoWhy

    `add_unobserved_common_cause` has two modes worth knowing. `linear-partial-R2` reproduces the
    numbers above. `direct-simulation` generates an artificial confounder, adds its effect to
    treatment and outcome, and re-estimates. The heatmap is that second mode over a grid.
    """)
    return


@app.cell
def _(CausalModel, accounts, ck, np, pd, plt):
    def run_dowhy_sensitivity(data):
        frame = data[["nrr", "onboarded", "usage_pre"]].assign(
            seg_mid=(data["segment"] == "Mid-Market").astype(int),
            seg_ent=(data["segment"] == "Enterprise").astype(int))
        edges = [(c, "onboarded") for c in ("seg_mid", "seg_ent", "usage_pre")] + \
                [(c, "nrr") for c in ("seg_mid", "seg_ent", "usage_pre")] + [("onboarded", "nrr")]
        model = CausalModel(data=frame, treatment="onboarded", outcome="nrr", graph=ck.dags.to_dot(edges))
        estimand = model.identify_effect()
        estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
        r2_refuter = model.refute_estimate(
            estimand, estimate, method_name="add_unobserved_common_cause",
            simulation_method="linear-partial-R2", benchmark_common_causes=["usage_pre"],
            effect_fraction_on_treatment=[0.5, 1.0], effect_fraction_on_outcome=[0.5, 1.0], plot_estimate=False)
        np.random.seed(12)
        flip = np.array([0.01, 0.03, 0.06, 0.10])
        shift = np.array([1.0, 3.0, 6.0, 10.0])
        grid_refuter = model.refute_estimate(
            estimand, estimate, method_name="add_unobserved_common_cause",
            confounders_effect_on_treatment="binary_flip", confounders_effect_on_outcome="linear",
            effect_strength_on_treatment=flip, effect_strength_on_outcome=shift, plotmethod=None)
        np.random.seed(12)
        placebo = model.refute_estimate(estimand, estimate, method_name="placebo_treatment_refuter",
                                        placebo_type="permute", num_simulations=20)
        random_cause = model.refute_estimate(estimand, estimate, method_name="random_common_cause",
                                             num_simulations=20)
        return estimate, r2_refuter, grid_refuter, flip, shift, placebo, random_cause

    (dowhy_estimate, dowhy_r2, dowhy_grid, dowhy_flip, dowhy_shift, dowhy_placebo,
     dowhy_random_cause) = run_dowhy_sensitivity(accounts)

    def dowhy_heatmap():
        grid = np.asarray(dowhy_grid.new_effect_array)
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        im = ax.imshow(grid, cmap="RdBu", vmin=-abs(grid).max(), vmax=abs(grid).max(), aspect="auto")
        ax.set_xticks(range(len(dowhy_shift)), [f"{s:g}" for s in dowhy_shift])
        ax.set_yticks(range(len(dowhy_flip)), [f"{f:.0%}" for f in dowhy_flip])
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=9)
        ax.set_xlabel("U's effect on NRR (points per unit of U)")
        ax.set_ylabel("Share of treatments flipped by U")
        ax.set_title("DoWhy direct simulation: new estimate", fontsize=10, loc="left")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        return fig

    dowhy_summary = pd.DataFrame({
        "quantity": ["estimate", "robustness value", "partial R² of treatment with outcome"],
        "DoWhy": [dowhy_r2.stats["estimate"], dowhy_r2.stats["robustness_value"], dowhy_r2.stats["r2yt_w"]],
    }).round(3)
    dowhy_fig = dowhy_heatmap()
    return dowhy_estimate, dowhy_fig, dowhy_placebo, dowhy_random_cause, dowhy_summary


@app.cell
def _(dowhy_fig, dowhy_summary, full_rv, mo):
    mo.vstack([
        mo.hstack([dowhy_summary, dowhy_fig], justify="start", gap=2),
        mo.md(f"""
    DoWhy's robustness value matches the hand calculation ({full_rv:.3f}). The heatmap is a
    different parameterisation of the same question and is harder to benchmark: "flips 6% of
    treatments and shifts NRR by 6 points per unit" is not a statement about any variable you
    know. Prefer the partial R² mode with a benchmark when you present this. Note also that
    DoWhy's simulated confounder always pushes the estimate one way. The real one may not.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Create a real violation and see what the tools say

    The simulator has a variable strong enough to matter: `usage_pre`. Pretend the warehouse
    never had it. Your DAG would then show `segment` as the only common cause, the backdoor
    criterion would pass on that DAG, and you would report the segment-adjusted estimate.

    Would the sensitivity analysis have warned you?
    """)
    return


@app.cell
def _(ADJUST_SHORT, accounts, full_fit, has_truth, mo, robustness_value, sensitivity_contour, short_fit, truth):
    short_contour_fig, short_benchmark_rows = sensitivity_contour(
        short_fit, accounts, ADJUST_SHORT, [("C(segment)", 1.0), ("C(segment)", 3.0)], (0.0, 0.0))
    short_rv = robustness_value(short_fit)
    mo.hstack([
        short_contour_fig,
        mo.vstack([
            mo.stat(f"{short_fit.params['onboarded']:+.2f} pts", label="Estimate without usage_pre",
                    caption=f"s.e. {short_fit.bse['onboarded']:.2f}, t = {short_fit.tvalues['onboarded']:.0f}"),
            mo.stat(f"{short_rv:.0%}", label="Robustness value"),
            mo.stat(f"{short_benchmark_rows[1][3]:.2f} pts", label="Max bias from a U three times as strong as segment"),
            mo.stat(f"{truth['ate_nrr']:+.2f} pts" if has_truth else f"{full_fit.params['onboarded']:+.2f} pts",
                    label="True ATE" if has_truth else "Estimate with usage_pre"),
        ]),
    ], justify="start", gap=2)
    return (short_rv,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the panel the way you would have without the answer key. The estimate is far from zero
    in standard-error terms. The robustness value says a confounder must explain about a sixth of
    the leftover variance on both sides. The only benchmark you have, `segment`, is weak, and a
    confounder three times as strong moves the estimate by about a point. Every number looks reassuring.
    The estimate is half the true effect.

    The sensitivity analysis did not fail. It answered the question it can answer: *how much
    hidden confounding would it take?* It cannot answer *how much is there?* Three lessons:

    1. **A benchmark is only as good as your measured covariates.** If the strongest driver is
       the missing one, benchmarking against what remains understates the risk. Ask the domain
       expert what the strongest driver of the outcome is, whether or not you have it, and what
       share of variance it plausibly explains.
    2. **Significance is not robustness.** A large $t$ came from $n = 4{,}000$, and bias does not
       shrink with $n$.
    3. **Direction matters as much as size.** Here the hidden selection masked the effect. A
       report that only asked "could this be zero?" would have missed that the program was
       undervalued.

    Exercises 1 and 2 make you verify the mechanics on this violation.

    ### Exercise 1 · Robustness value by hand
    Compute the robustness value of the segment-only estimate (`short_fit`) from its $t$ statistic
    and residual degrees of freedom, without calling `robustness_value`.
    $f = |t| / \sqrt{\text{df}}$ and $RV = \tfrac12\left(\sqrt{f^4 + 4f^2} - f^2\right)$.
    """)
    return


@app.cell
def _():
    # TODO: use short_fit.tvalues["onboarded"] and short_fit.df_resid
    ex1_rv_short = None
    return (ex1_rv_short,)


@app.cell(hide_code=True)
def _(ck, ex1_rv_short, mo, short_rv):
    mo.vstack([
        ck.check.number(ex1_rv_short, float(short_rv), tol=0.003, label="Exercise 1:"),
        ck.check.hint("`f = abs(t) / np.sqrt(df)`. The answer is a share between 0 and 1, about a sixth."),
        ck.check.solution("""
    ex1_f = abs(short_fit.tvalues["onboarded"]) / np.sqrt(short_fit.df_resid)
    ex1_rv_short = 0.5 * (np.sqrt(ex1_f**4 + 4 * ex1_f**2) - ex1_f**2)
    """, notes="$f$ is the partial Cohen's $f$ of the treatment. The robustness value depends only on $t$ and df, "
               "so anyone can compute it from a published regression table."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Check the identity against a known confounder
    Here the "hidden" confounder is in the table, so you can measure its real strength. Compute
    the two partial $R^2$ of `usage_pre` (with `onboarded` given segment; with `nrr` given
    `onboarded` and segment) using `partial_r2`, feed them to `ovb_bias(short_fit, r2_y, r2_t)`,
    and store the implied bias. It should equal the gap between the two regressions.
    """)
    return


@app.cell
def _():
    # TODO: implied absolute bias, in NRR points
    ex2_implied_bias = None
    return (ex2_implied_bias,)


@app.cell(hide_code=True)
def _(ADJUST_FULL, accounts, ck, ex2_implied_bias, full_fit, mo, partial_r2, short_fit):
    usage_r2_t = partial_r2(accounts, "onboarded", ADJUST_FULL, "usage_pre")
    usage_r2_y = partial_r2(accounts, "nrr", ["onboarded"] + ADJUST_FULL, "usage_pre")
    actual_gap = float(full_fit.params["onboarded"] - short_fit.params["onboarded"])
    mo.vstack([
        ck.check.number(ex2_implied_bias, abs(actual_gap), tol=0.02, label="Exercise 2:", fmt=".2f"),
        ck.check.hint("`partial_r2(accounts, 'onboarded', ['C(segment)', 'usage_pre'], 'usage_pre')` gives the "
                      "treatment side. Add `'onboarded'` to the terms and switch the left-hand side to `'nrr'` for the outcome side."),
        ck.check.solution("""
    ex2_r2_t = partial_r2(accounts, "onboarded", ["C(segment)", "usage_pre"], "usage_pre")
    ex2_r2_y = partial_r2(accounts, "nrr", ["onboarded", "C(segment)", "usage_pre"], "usage_pre")
    ex2_implied_bias = ovb_bias(short_fit, ex2_r2_y, ex2_r2_t)
    """, notes=f"`usage_pre` explains {usage_r2_t:.0%} of the leftover variation in onboarding and {usage_r2_y:.0%} of the "
               f"leftover variation in NRR. The formula returns the regression gap of {abs(actual_gap):.2f} points to "
               "rounding error, because it is an identity. Now put that point on the contour plot above: a modest link "
               "to treatment is enough when the link to the outcome is that strong. "
               "A CS leader would have told you that early usage explains a large share of retention. That sentence, "
               "turned into an R² of roughly one half, is the benchmark the table could not give you."),
    ])
    return usage_r2_t, usage_r2_y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The Bayesian version: put $U$ in the model

    The frequentist analysis reports a grid of what-ifs. A Bayesian analysis can do something
    more useful for a decision: state a prior over the what-ifs and carry it through to the
    posterior of the effect.

    Write the outcome model with the hidden confounder in it, scaled to unit variance:

    $$\text{NRR}_i = \alpha_{s[i]} + \tau_{s[i]}\,O_i + b\,\text{usage}_i + \delta\,U_i + \varepsilon_i,
    \qquad E[U \mid O=1, X] - E[U \mid O=0, X] = \lambda$$

    $\delta$ is NRR points per standard deviation of $U$. $\lambda$ is how many standard deviations
    more $U$ the onboarded accounts have. Integrate $U$ out and the data see only

    $$\text{NRR}_i = \alpha_{s[i]} + \underbrace{(\tau_{s[i]} + \delta\lambda)}_{\beta_{s[i]}}\,O_i + b\,\text{usage}_i + \varepsilon_i'$$

    The likelihood depends on $\tau$, $\delta$, $\lambda$ only through $\beta = \tau + \delta\lambda$.
    That is what **not identified** means: infinitely many combinations fit equally well, and
    more data cannot separate them. The model below is written in terms of the identified
    $\beta$ and the two sensitivity parameters, with $\tau = \beta - \delta\lambda$ derived.

    Why not sample one $U_i$ per account directly? It is the same model, and it is a trap: the
    sampler has to explore a ridge of equally good values. On a 1,500-account subsample of these
    data that version returns $\hat R$ above 1.5 for $\delta$ and fewer than 20 effective draws. Marginalising $U$
    is the fix, and it also makes plain what the data can and cannot inform.

    **Priors on the sensitivity parameters.** Benchmarks again, now as prior scales. Standardised
    `usage_pre` has the $\delta$ and $\lambda$ shown below. The default prior says the hidden
    confounder is probably weaker than that: each of $\delta$ and $\lambda$ is normal with scale
    $k$ times the usage benchmark, with $k = 0.5$.
    """)
    return


@app.cell
def _(accounts, full_fit, mo, smf):
    usage_sd = float(accounts["usage_pre"].std())
    bench_delta = float(full_fit.params["usage_pre"] * usage_sd)
    bench_lambda = float(smf.ols("usage_pre ~ onboarded + C(segment)", data=accounts).fit().params["onboarded"] / usage_sd)
    mo.hstack([
        mo.stat(f"{bench_delta:+.1f} pts", label="Benchmark δ", caption="NRR points per SD of usage_pre"),
        mo.stat(f"{bench_lambda:+.2f} SD", label="Benchmark λ", caption="usage_pre of onboarded minus not, given segment"),
        mo.stat(f"{bench_delta * bench_lambda:+.1f} pts", label="δ × λ", caption="the bias from omitting usage_pre"),
    ], justify="start", gap=2)
    return bench_delta, bench_lambda


@app.cell
def _(SEGMENTS, accounts, bench_delta, bench_lambda, np, pm, seg_idx, seg_n):
    seg_weight = seg_n / seg_n.sum()

    def build_outcome_model(prior_k=None):
        """Outcome model for NRR. With prior_k, adds a marginalised hidden confounder whose
        two strengths have normal priors with scale prior_k times the usage_pre benchmark."""
        with pm.Model(coords={"segment": SEGMENTS}) as model:
            alpha = pm.Normal("alpha", 95, 15, dims="segment")
            beta = pm.Normal("beta", 0, 10, dims="segment")      # identified: what the data see
            b_usage = pm.Normal("b_usage", 0, 10)
            sigma = pm.HalfNormal("sigma", 15)
            mu = alpha[seg_idx] + beta[seg_idx] * accounts["onboarded"].to_numpy() + b_usage * accounts["usage_pre"].to_numpy()
            pm.Normal("nrr", mu, sigma, observed=accounts["nrr"].to_numpy())
            if prior_k is None:
                tau = pm.Deterministic("tau", beta, dims="segment")
            else:
                delta = pm.Normal("delta", 0, prior_k * abs(bench_delta))
                lam = pm.Normal("lam", 0, prior_k * abs(bench_lambda))
                tau = pm.Deterministic("tau", beta - delta * lam, dims="segment")
            pm.Deterministic("ate", pm.math.dot(np.asarray(seg_weight), tau))
        return model

    return build_outcome_model, seg_weight


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4a. The outcome model with no hidden confounder

    Prior predictive check, fit, diagnostics, posterior predictive check, then interpretation.
    The priors are weak: segment baselines near 95 NRR points give or take 15, effects within
    about 20 points either way.
    """)
    return


@app.cell
def _(accounts, build_outcome_model, plt, pm):
    base_model = build_outcome_model()
    with base_model:
        base_prior = pm.sample_prior_predictive(draws=300, random_seed=12)

    def prior_predictive_plot(prior, observed, title):
        sims = prior["prior_predictive"]["nrr"].values.reshape(-1, len(observed))
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        ax.hist(sims.mean(axis=1), bins=40, color="#98a2b3", label="prior predictive: mean NRR per simulated dataset")
        ax.axvline(observed.mean(), color="#d92d20", label="observed mean")
        ax.set_xlabel("Mean NRR (points)")
        ax.set_title(title, fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    prior_predictive_plot(base_prior, accounts["nrr"].to_numpy(), "Prior predictive: plausible but not tight")
    return base_model, prior_predictive_plot


@app.cell
def _(base_model, ck, pm):
    with base_model:
        base_idata = pm.sample(draws=1000, chains=4, random_seed=12, progressbar=False)
        base_idata.update(pm.sample_posterior_predictive(base_idata, random_seed=12, progressbar=False))
    ck.check.diagnostics(base_idata)
    return (base_idata,)


@app.cell
def _(SEGMENTS, accounts, base_idata, np, plt, seg_idx):
    def ppc_group_means(idata, data, title):
        pp = idata["posterior_predictive"]["nrr"].values.reshape(-1, len(data))[::8]
        treated = data["onboarded"].to_numpy()
        fig, ax = plt.subplots(figsize=(6.8, 2.8))
        labels = []
        for s, name in enumerate(SEGMENTS):
            for t in (0, 1):
                mask = (seg_idx == s) & (treated == t)
                pos = len(labels)
                sims = pp[:, mask].mean(axis=1)
                ax.plot([pos, pos], np.percentile(sims, [2.5, 97.5]), color="#2f6fde", lw=5, alpha=0.5)
                ax.plot(pos, data["nrr"].to_numpy()[mask].mean(), "o", color="#101828")
                labels.append(f"{name}\n{'onboarded' if t else 'not'}")
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_ylabel("Mean NRR")
        ax.set_title(title, fontsize=10, loc="left")
        fig.tight_layout()
        return fig

    ppc_group_means(base_idata, accounts, "Posterior predictive: group means (bars: 95% predictive, dots: observed)")
    return (ppc_group_means,)


@app.cell
def _(SEGMENTS, base_idata, has_truth, mo, np, pd, truth):
    beta_draws = base_idata["posterior"]["beta"].stack(sample=("chain", "draw")).transpose("sample", "segment").values
    ate_base_draws = base_idata["posterior"]["ate"].values.ravel()

    def summarise_effects(tau_draws, ate_draws):
        table = pd.DataFrame({
            "effect": [f"τ {s}" for s in SEGMENTS] + ["ATE"],
            "posterior mean": list(tau_draws.mean(axis=0)) + [ate_draws.mean()],
            "5%": list(np.percentile(tau_draws, 5, axis=0)) + [np.percentile(ate_draws, 5)],
            "95%": list(np.percentile(tau_draws, 95, axis=0)) + [np.percentile(ate_draws, 95)],
        })
        if has_truth:
            table["truth"] = [truth["cate_nrr"][s] for s in SEGMENTS] + [truth["ate_nrr"]]
        return table.round(2)

    mo.vstack([
        mo.md("**Effects in NRR points, assuming no hidden confounding.** With the valid adjustment set the intervals cover the true segment effects."),
        summarise_effects(beta_draws, ate_base_draws),
    ])
    return ate_base_draws, beta_draws, summarise_effects


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4b. Add the hidden confounder

    Same likelihood, two more parameters, $k = 0.5$. The prior predictive check that matters here
    is on the bias term $\delta\lambda$, because that is the new assumption.
    """)
    return


@app.cell
def _(build_outcome_model, ck, mo, plt, pm):
    sens_model = build_outcome_model(prior_k=0.5)
    with sens_model:
        sens_prior = pm.sample_prior_predictive(draws=2000, random_seed=12)
        sens_idata = pm.sample(draws=1000, chains=4, random_seed=12, progressbar=False)

    def bias_prior_vs_posterior():
        prior_bias = (sens_prior["prior"]["delta"] * sens_prior["prior"]["lam"]).values.ravel()
        post_bias = (sens_idata["posterior"]["delta"] * sens_idata["posterior"]["lam"]).values.ravel()
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        bins = dict(bins=60, range=(-6, 6), density=True)
        ax.hist(prior_bias, color="#98a2b3", label="prior", **bins)
        ax.hist(post_bias, histtype="step", color="#d92d20", lw=1.6, label="posterior", **bins)
        ax.set_xlabel("Bias δλ (NRR points)")
        ax.set_title("The data did not move the sensitivity parameters", fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([ck.check.diagnostics(sens_idata), bias_prior_vs_posterior()])
    return (sens_idata,)


@app.cell
def _(ate_base_draws, mo, np, sens_idata):
    ate_sens_draws = sens_idata["posterior"]["ate"].values.ravel()
    mo.md(f"""
    Diagnostics pass, and the posterior of the bias is its prior. The likelihood is flat in that
    direction, so the prior passes straight through. The posterior predictive check is the one
    you already saw: the two models make identical predictions for every observable.

    What changed is the causal quantity. The ATE's 90% interval went from
    **[{np.percentile(ate_base_draws, 5):.1f}, {np.percentile(ate_base_draws, 95):.1f}]** to
    **[{np.percentile(ate_sens_draws, 5):.1f}, {np.percentile(ate_sens_draws, 95):.1f}]** points. The first interval is
    sampling uncertainty given the assumption. The second adds uncertainty about the assumption,
    and it will not shrink with more accounts. Only a different kind of data shrinks it: an
    experiment, an instrument, or a measurement of the confounder.

    Because $\\delta$ and $\\lambda$ never touch the likelihood, you do not need MCMC to change their
    prior. Take the posterior draws of $\\beta$, draw $\\delta$ and $\\lambda$ from any prior, subtract.
    The panel below does that live. `sensitivity_draws` is the function; the exercises use it.
    """)
    return (ate_sens_draws,)


@app.cell
def _(bench_delta, bench_lambda, beta_draws, np):
    DIRECTIONS = {
        "Unknown direction": 0,
        "CSMs pick strugglers (hidden selection masks the effect)": -1,
        "CSMs pick winners (hidden selection inflates the effect)": 1,
    }

    def sensitivity_draws(k, direction=0, seed=12, beta=beta_draws):
        """Posterior draws of tau by segment, shape (draws, 3), under a hidden confounder whose
        strengths have normal priors with scale k times the usage_pre benchmark.
        direction: 0 either sign, -1 bias is negative (truth above estimate), +1 bias is positive."""
        rng = np.random.default_rng(seed)
        delta = rng.normal(0, k * abs(bench_delta), size=len(beta))
        lam = rng.normal(0, k * abs(bench_lambda), size=len(beta))
        bias = delta * lam
        if direction != 0:
            bias = direction * np.abs(bias)
        return beta - bias[:, None]

    return DIRECTIONS, sensitivity_draws


@app.cell
def _(DIRECTIONS, mo):
    prior_scale = mo.ui.slider(0, 1.5, 0.1, value=0.5, show_value=True,
                               label="Sensitivity prior scale k (1 = as strong as usage_pre)")
    direction_choice = mo.ui.dropdown(list(DIRECTIONS), value="Unknown direction", label="What you believe about hidden selection")
    mo.hstack([prior_scale, direction_choice], justify="start", gap=2)
    return direction_choice, prior_scale


@app.cell
def _(DIRECTIONS, ate_sens_draws, direction_choice, has_truth, mo, np, plt, prior_scale, seg_weight,
      sensitivity_draws, truth):
    tau_live = sensitivity_draws(prior_scale.value, DIRECTIONS[direction_choice.value])
    ate_live = tau_live @ seg_weight

    def sensitivity_prior_plot():
        fig, ax = plt.subplots(figsize=(7, 3))
        for k, color in [(0.0, "#101828"), (0.5, "#2f6fde"), (1.0, "#d9822b")]:
            draws = sensitivity_draws(k, DIRECTIONS[direction_choice.value]) @ seg_weight
            ax.hist(draws, bins=80, range=(0, 20), density=True, histtype="step", color=color, lw=1.3, label=f"k = {k:g}")
        ax.hist(ate_live, bins=80, range=(0, 20), density=True, color="#2f6fde", alpha=0.25, label=f"your k = {prior_scale.value:g}")
        if has_truth:
            ax.axvline(truth["ate_nrr"], color="#d92d20", ls=":", label="truth")
        ax.set_xlabel("ATE (NRR points)")
        ax.set_yticks([])
        ax.legend(fontsize=8, frameon=False)
        ax.set_title("Posterior of the ATE as a function of the sensitivity prior", fontsize=10, loc="left")
        fig.tight_layout()
        return fig

    mcmc_match = sensitivity_draws(0.5) @ seg_weight
    mo.vstack([
        sensitivity_prior_plot(),
        mo.hstack([
            mo.stat(f"{ate_live.mean():.2f} pts", label="Posterior mean ATE"),
            mo.stat(f"[{np.percentile(ate_live, 5):.1f}, {np.percentile(ate_live, 95):.1f}]", label="90% interval"),
            mo.stat(f"{(ate_live > 5).mean():.0%}", label="P(ATE > 5 points)"),
        ], justify="start", gap=2),
        mo.md(f"Check that the shortcut equals the MCMC fit at k = 0.5: posterior sd of the ATE is "
              f"`{ate_sens_draws.std():.2f}` from PyMC and `{mcmc_match.std():.2f}` from the shortcut."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three things to take from the panel:

    - At $k = 0$ you are back to the standard analysis, which is a sensitivity analysis with a
      point-mass prior at "no hidden confounding". Every causal estimate has a sensitivity prior.
      The only choice is whether to state it.
    - The interval grows quickly with $k$, because bias is a product of two strengths.
    - A direction changes the answer more than a scale does. If you can argue from the assignment
      process that CSMs pick strugglers, the estimate becomes a floor.

    The honest summary of an observational estimate is therefore a pair: the estimate, and the
    sensitivity prior under which you are reporting it.

    ### Exercise 3 · Would the Bayesian analysis have covered the truth?
    Go back to the violation: the segment-only analysis. A cautious analyst, lacking `usage_pre`,
    sets the prior from domain knowledge instead: "a hidden driver about as strong as early usage,
    direction unknown", which is $k = 1$. The segment-only posterior for the ATE is approximately
    normal around `short_fit`'s coefficient with its standard error. Draw 4,000 values from that,
    subtract a bias $\delta\lambda$ drawn at $k = 1$, and store the 5% and 95% quantiles of the result.
    """)
    return


@app.cell
def _():
    # TODO: 90% interval for the ATE from the segment-only analysis with a k = 1 sensitivity prior
    ex3_lo, ex3_hi = None, None
    return ex3_hi, ex3_lo


@app.cell(hide_code=True)
def _(ck, ex3_hi, ex3_lo, has_truth, mo, truth):
    mo.vstack([
        ck.check.interval(ex3_lo, ex3_hi, truth["ate_nrr"] if has_truth else None, label="Exercise 3:", max_width=30, fmt=".1f"),
        ck.check.hint("`rng.normal(short_fit.params['onboarded'], short_fit.bse['onboarded'], 4000)` for the identified part. "
                      "For the bias, draw `delta` with scale `abs(bench_delta)` and `lam` with scale `abs(bench_lambda)` and multiply."),
        ck.check.solution("""
    ex3_rng = np.random.default_rng(3)
    ex3_beta = ex3_rng.normal(short_fit.params["onboarded"], short_fit.bse["onboarded"], 4000)
    ex3_bias = ex3_rng.normal(0, abs(bench_delta), 4000) * ex3_rng.normal(0, abs(bench_lambda), 4000)
    ex3_lo, ex3_hi = np.percentile(ex3_beta - ex3_bias, [5, 95])
    """, notes="The interval is wide and it contains the truth. The naive interval was narrow and did not. "
               "Width is the price of honesty about an assumption you could not check. It also shows the limit: with the "
               "direction unknown the interval is nearly as open to zero as to ten. A prior on the direction "
               "(CSMs pick strugglers) would have done more than any amount of data."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Checks worth making routine

    Sensitivity analysis asks "how bad would it have to be?". The checks in this section look
    for direct evidence that something is wrong. None of them can prove the assumptions. Each
    can embarrass them cheaply, which is what you want before a result goes to the CFO.

    | Check | Idea | Fails when |
    |---|---|---|
    | Negative control outcome | Estimate the "effect" on something the treatment cannot cause but that shares the hidden causes | The estimate is not zero |
    | Negative control exposure | Estimate the "effect" of something that cannot affect the outcome but is assigned like the treatment | The estimate is not zero |
    | Placebo treatment | Shuffle the treatment and re-estimate | The estimate is not zero (pipeline bug) |
    | Random common cause | Add a noise covariate | The estimate moves (fragile estimator) |

    ### 5a. Negative controls

    `nrr_prior` is last year's NRR. This year's onboarding cannot have caused it. It does share
    causes with this year's NRR (`champion`, `product_pain`). `webinar_invited` is a marketing
    invitation that goes to low-usage accounts and does nothing for retention.

    Run both under the valid adjustment set and under the violated one.
    """)
    return


@app.cell
def _(ADJUST_FULL, ADJUST_SHORT, accounts, make_formula, mo, pd, smf):
    def negative_control_table():
        rows = []
        for label, covs in [("segment only (violated)", ADJUST_SHORT), ("segment + usage_pre (valid)", ADJUST_FULL)]:
            nco = smf.ols(make_formula("nrr_prior", ["onboarded"] + covs), data=accounts).fit()
            nce = smf.ols(make_formula("nrr", ["onboarded", "webinar_invited"] + covs), data=accounts).fit()
            rows.append((label, "outcome: onboarded → nrr_prior", nco.params["onboarded"], nco.bse["onboarded"]))
            rows.append((label, "exposure: webinar_invited → nrr", nce.params["webinar_invited"], nce.bse["webinar_invited"]))
        table = pd.DataFrame(rows, columns=["adjustment set", "negative control", "estimate (should be 0)", "s.e."])
        table["z"] = table["estimate (should be 0)"] / table["s.e."]
        return table.round(2)

    nc_table = negative_control_table()
    mo.vstack([nc_table, mo.md(r"""
    Under the violated set both controls are many standard errors from zero. Under the valid
    set both are within noise. This is the warning the sensitivity analysis could not give: it
    is evidence about how much confounding there *is*.

    Conditions for a negative control to be informative. The outcome control must be affected
    by the same hidden causes as the real outcome, and the more similar the better. A control
    that shares no causes passes every time and tells you nothing: `tenure_months` here would
    pass under both sets. And the treatment must truly have no path to it. A pre-period version
    of the outcome is usually the best candidate you have.
    """)])
    return (nc_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · Read a negative control
    A colleague proposes `seats` as a negative control outcome: "onboarding cannot change how many
    seats they had already licensed". Under the **segment-only** adjustment, estimate the
    coefficient of `onboarded` on `seats` and its standard error. Then decide: does a pass here
    give any comfort about the missing `usage_pre`? Answer `True` or `False` and check the DAG.
    """)
    return


@app.cell
def _():
    # TODO: z statistic (estimate / s.e.) of onboarded in seats ~ onboarded + C(segment), then True/False
    ex4_seats_z = None
    ex4_pass_is_informative = None
    return ex4_pass_is_informative, ex4_seats_z


@app.cell(hide_code=True)
def _(accounts, ck, ex4_pass_is_informative, ex4_seats_z, mo, smf):
    seats_fit = smf.ols("seats ~ onboarded + C(segment)", data=accounts).fit()
    seats_z = float(seats_fit.tvalues["onboarded"])
    mo.vstack([
        ck.check.number(ex4_seats_z, seats_z, tol=0.05, label="Exercise 4a:", fmt=".2f"),
        ck.check.choice(ex4_pass_is_informative, False, label="Exercise 4b:",
                        why="`seats` has one cause in the DAG, `segment`, and you adjusted for it. It shares nothing with "
                            "the hidden path through `usage_pre`, so it would pass whether or not that path is open."),
        ck.check.hint("`ck.dags.dsep(m12.DAG, 'usage_pre', 'seats', ['segment'])` tells you whether the hidden cause can reach the control."),
        ck.check.solution("""
    ex4_fit = smf.ols("seats ~ onboarded + C(segment)", data=accounts).fit()
    ex4_seats_z = ex4_fit.tvalues["onboarded"]
    ck.dags.dsep(m12.DAG, "usage_pre", "seats", ["segment"])   # True: usage_pre cannot reach seats
    ex4_pass_is_informative = False
    """, notes="A negative control has power only against confounders that also cause the control. Before running "
               "one, draw it on the DAG and check that the hidden variable you fear has an arrow into it."),
    ])
    return


@app.cell
def _(dowhy_estimate, dowhy_placebo, dowhy_random_cause, mo):
    mo.md(f"""
    ### 5b. Placebo and random-cause refuters

    From the DoWhy model in section 2 (20 simulations each, to keep the notebook fast):

    | Refuter | Original | New effect | Expected |
    |---|---|---|---|
    | Placebo treatment (permuted) | {dowhy_estimate.value:.2f} | {float(dowhy_placebo.new_effect):.2f} | 0 |
    | Random common cause | {dowhy_estimate.value:.2f} | {float(dowhy_random_cause.new_effect):.2f} | unchanged |

    Both pass, and both would also pass on the segment-only analysis. These refuters test the
    estimator and the code. They cannot see a missing confounder, because permuting the treatment
    destroys the confounding along with the effect. Run them, and do not present them as
    evidence for the identification assumption.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5c. Measurement error

    **In the treatment.** CRM flags are wrong at some rate. If `onboarded` is misrecorded at
    random, treated and control groups are each contaminated with the other, and the estimate
    shrinks toward zero. Try it.
    """)
    return


@app.cell
def _(mo):
    flip_rate = mo.ui.slider(0, 0.3, 0.01, value=0.10, show_value=True, label="Share of onboarding flags recorded wrongly")
    flip_rate
    return (flip_rate,)


@app.cell
def _(accounts, flip_rate, full_fit, mo, np, smf):
    def misclassified_estimate(rate, seed=12):
        rng = np.random.default_rng(seed)
        flipped = rng.uniform(size=len(accounts)) < rate
        noisy = accounts.assign(onboarded=np.where(flipped, 1 - accounts["onboarded"], accounts["onboarded"]))
        return smf.ols("nrr ~ onboarded + C(segment) + usage_pre", data=noisy).fit().params["onboarded"]

    flip_estimate = misclassified_estimate(flip_rate.value)
    mo.hstack([
        mo.stat(f"{full_fit.params['onboarded']:.2f} pts", label="With correct flags"),
        mo.stat(f"{flip_estimate:.2f} pts", label=f"With {flip_rate.value:.0%} flipped"),
        mo.stat(f"{flip_estimate / full_fit.params['onboarded']:.0%}", label="Share of the effect that survives"),
    ], justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ten percent bad flags costs roughly a quarter of the effect. If the error is not random (CSMs
    tick the box after an account renews) the bias can go either way.

    **In the confounder.** This one is more dangerous, because it looks like you adjusted. Suppose
    the warehouse has no product telemetry, only `usage_proxy`: a kickoff-survey score that
    measures true usage with error. Adjusting for a noisy proxy removes only part of the
    confounding. An audit of accounts with both measures put the error standard deviation at
    about 0.7.

    A measurement-error model treats true usage as a latent variable per account, measured by
    the proxy, and lets treatment and outcome depend on the latent value:

    $$x_i \sim N(\mu_{s[i]}, s_x),\quad \text{proxy}_i \sim N(x_i, 0.7),\quad
    O_i \sim \text{Bern}(\text{logit}^{-1}(c_{s[i]} + c_x x_i)),\quad
    \text{NRR}_i \sim N(\alpha_{s[i]} + \tau_{s[i]} O_i + b\,x_i,\ \sigma)$$

    Compare this with section 4. There the latent confounder had no measurement and the model was
    not identified. Here one noisy measurement with known reliability identifies it. That is the
    practical lesson: **a bad measurement of the confounder is worth far more than a good prior on
    it.** The reliability has to come from outside (an audit, a repeat measure). The data cannot
    supply it.
    """)
    return


@app.cell
def _(SEGMENTS, accounts, m12, np, pm, seg_idx, seg_weight, truth):
    PROXY_SD = truth["proxy_error_sd"] if truth is not None else m12.PROXY_ERROR_SD

    def build_measurement_model():
        with pm.Model(coords={"segment": SEGMENTS, "account": accounts["account_id"].to_numpy()}) as model:
            mu_x = pm.Normal("mu_x", 0, 1, dims="segment")
            s_x = pm.HalfNormal("s_x", 1.5)
            z = pm.Normal("z", 0, 1, dims="account")
            x_true = mu_x[seg_idx] + s_x * z                       # latent true usage, non-centred
            pm.Normal("usage_proxy", x_true, PROXY_SD, observed=accounts["usage_proxy"].to_numpy())
            c_seg = pm.Normal("c_seg", 0, 1.5, dims="segment")
            c_x = pm.Normal("c_x", 0, 1.5)
            pm.Bernoulli("onboarded", logit_p=c_seg[seg_idx] + c_x * x_true, observed=accounts["onboarded"].to_numpy())
            alpha = pm.Normal("alpha", 95, 15, dims="segment")
            tau = pm.Normal("tau", 0, 10, dims="segment")
            b_usage = pm.Normal("b_usage", 0, 10)
            sigma = pm.HalfNormal("sigma", 15)
            pm.Normal("nrr", alpha[seg_idx] + tau[seg_idx] * accounts["onboarded"].to_numpy() + b_usage * x_true,
                      sigma, observed=accounts["nrr"].to_numpy())
            pm.Deterministic("ate", pm.math.dot(np.asarray(seg_weight), tau))
        return model

    me_model = build_measurement_model()
    with me_model:
        me_prior = pm.sample_prior_predictive(draws=300, random_seed=12)
        me_idata = pm.sample(draws=1000, chains=4, random_seed=12, progressbar=False)
        me_idata.update(pm.sample_posterior_predictive(me_idata, var_names=["nrr"], random_seed=12, progressbar=False))
    return me_idata, me_prior


@app.cell
def _(accounts, az, ck, me_idata, me_prior, mo, ppc_group_means, prior_predictive_plot):
    mo.vstack([
        prior_predictive_plot(me_prior, accounts["nrr"].to_numpy(), "Measurement-error model, prior predictive"),
        mo.md(f"Diagnostics for the named parameters. The {len(accounts):,} latent usage values are left out of the table; "
              f"their worst R-hat is {float(az.rhat(me_idata, var_names=['z'])['z'].max()):.3f}, which is what the largest of "
              "thousands of noisy R-hat estimates looks like when sampling is healthy."),
        ck.check.diagnostics(me_idata, var_names=["~z"]),
        ppc_group_means(me_idata, accounts, "Measurement-error model, posterior predictive group means"),
    ])
    return


@app.cell
def _(accounts, full_fit, has_truth, me_idata, mo, np, pd, smf, truth):
    def measurement_table():
        proxy_fit = smf.ols("nrr ~ onboarded + C(segment) + usage_proxy", data=accounts).fit()
        me_ate = me_idata["posterior"]["ate"].values.ravel()
        rows = [
            ("OLS adjusting for the noisy proxy", proxy_fit.params["onboarded"],
             proxy_fit.params["onboarded"] - 1.645 * proxy_fit.bse["onboarded"], proxy_fit.params["onboarded"] + 1.645 * proxy_fit.bse["onboarded"]),
            ("Bayesian measurement-error model (proxy + known error sd)", me_ate.mean(), *np.percentile(me_ate, [5, 95])),
            ("OLS adjusting for true usage_pre (not available in this story)", full_fit.params["onboarded"],
             full_fit.params["onboarded"] - 1.645 * full_fit.bse["onboarded"], full_fit.params["onboarded"] + 1.645 * full_fit.bse["onboarded"]),
        ]
        if has_truth:
            rows.append(("Truth", truth["ate_nrr"], np.nan, np.nan))
        return pd.DataFrame(rows, columns=["analysis", "ATE", "5%", "95%"]).round(2)

    me_table = measurement_table()
    mo.vstack([me_table, mo.md(r"""
    The proxy-adjusted regression is confidently wrong. The measurement-error model recovers
    the effect from the same columns, with a wider interval that reflects what the proxy cannot
    tell you. It depends on the stated error standard deviation: rerun with 0.5 or 0.9 and the
    estimate moves, which is the sensitivity analysis for this assumption.
    """)])
    return (me_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5d. Missing outcomes

    Finance records NRR when a renewal closes cleanly. Churned and downgraded accounts are more
    often missing, and CSM-managed (onboarded) accounts are recorded more reliably. So
    `nrr_recorded` is missing as a function of the outcome itself and of the treatment. In the
    DAG, `nrr_recorded` is a child of both. Analysing complete cases conditions on it.

    No model fitted to the recorded rows can fix this, because the reason for missingness is the
    unrecorded value. PyMC's automatic imputation assumes missingness depends only on observed
    variables, so it reproduces the complete-case answer. What you can do is a pattern-mixture
    sensitivity analysis: assume the missing accounts fall short of what the complete-case model
    predicts for them by some number of points, separately by arm, and see how the answer moves.
    """)
    return


@app.cell
def _(mo):
    shortfall_control = mo.ui.slider(0, 20, 0.5, value=0, show_value=True, label="Missing NOT-onboarded accounts: NRR shortfall (pts)")
    shortfall_treated = mo.ui.slider(0, 20, 0.5, value=0, show_value=True, label="Missing onboarded accounts: NRR shortfall (pts)")
    mo.hstack([shortfall_control, shortfall_treated], justify="start", gap=2)
    return shortfall_control, shortfall_treated


@app.cell
def _(accounts, has_truth, mo, np, shortfall_control, shortfall_treated, smf, truth):
    cc_formula = "nrr_recorded ~ onboarded + C(segment) + usage_pre"
    cc_fit = smf.ols(cc_formula, data=accounts).fit()
    is_missing = accounts["nrr_recorded"].isna().to_numpy()
    cc_pred = cc_fit.predict(accounts).to_numpy()
    missing_share = accounts.assign(missing=is_missing).groupby("onboarded")["missing"].mean()

    def pattern_mixture_estimate(short_c, short_t):
        shift = np.where(accounts["onboarded"].to_numpy() == 1, short_t, short_c)
        filled = np.where(is_missing, cc_pred - shift, accounts["nrr_recorded"].to_numpy())
        return smf.ols("filled ~ onboarded + C(segment) + usage_pre", data=accounts.assign(filled=filled)).fit().params["onboarded"]

    true_shortfall = (accounts.assign(gap=cc_pred - accounts["nrr"].to_numpy())[is_missing].groupby("onboarded")["gap"].mean()
                      if has_truth and is_missing.any() else None)
    mo.vstack([
        mo.hstack([
            mo.stat(f"{missing_share.get(0, 0):.0%} / {missing_share.get(1, 0):.0%}", label="Missing: not onboarded / onboarded"),
            mo.stat(f"{cc_fit.params['onboarded']:.2f} pts", label="Complete-case estimate"),
            mo.stat(f"{pattern_mixture_estimate(shortfall_control.value, shortfall_treated.value):.2f} pts", label="With your shortfalls"),
            mo.stat(f"{truth['ate_nrr']:.2f} pts" if has_truth else "unknown", label="True ATE"),
        ], justify="start", gap=2),
        mo.md(f"In the simulation the missing accounts really fell short by **{true_shortfall.get(0, 0):.1f}** points (not onboarded) and "
              f"**{true_shortfall.get(1, 0):.1f}** points (onboarded). Set the sliders there and the estimate recovers. "
              "With real data you would not know these values, so report the range of estimates over the shortfalls "
              "finance finds plausible, and count the missing rows by arm before anything else: unequal missingness "
              "by treatment is the red flag." if true_shortfall is not None else
              "Report the range of estimates over the shortfalls finance finds plausible."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. From a posterior to a decision

    The CFO's question is "should we fund it?", and funding is an intervention. A decision is a
    rung-2 query in which you are the one setting the treatment. The estimand you already
    have, $E[\text{NRR}_{O=1} - \text{NRR}_{O=0}]$ by segment, is exactly what you need. What is
    missing is a utility function.

    **Bayesian decision theory in three lines.**

    1. List the actions $a$ (fund nobody, fund everyone, fund some segments, run a pilot first).
    2. Write the utility $U(a, \theta)$ in dollars, as a function of the unknowns $\theta$.
    3. Choose $a^* = \arg\max_a E_{\theta \mid \text{data}}[U(a, \theta)]$: average the utility over the posterior.

    Significance does not appear anywhere. An effect can be clearly non-zero and not worth its
    cost. An effect with an interval that includes zero can be worth funding if the upside is
    large and the cost small. The posterior carries the uncertainty. The utility decides what it means.

    **Utility for this case.** Onboarding an account in segment $s$ costs $c_s$ (CSM time).
    It raises NRR by $\tau_s$ points, worth $\text{ARR}_i \times \tau_s / 100$ in the first year:

    $$U(\text{fund } s, \tau) = \sum_{i \in s} \text{ARR}_i\,\frac{\tau_s}{100} - n_s c_s, \qquad U(\text{do not fund } s) = 0$$

    The costs are assumptions from Finance, and the sliders let you change them. The sensitivity
    prior from section 4 is here too, because "how sure are you?" depends on it. First-year
    revenue only is conservative, and you should say so in the report.
    """)
    return


@app.cell
def _(mo):
    COST_DEFAULT = {"SMB": 1500, "Mid-Market": 4000, "Enterprise": 12000}
    cost_smb = mo.ui.slider(500, 4000, 100, value=COST_DEFAULT["SMB"], show_value=True, label="Cost per SMB account ($)")
    cost_mid = mo.ui.slider(1000, 9000, 250, value=COST_DEFAULT["Mid-Market"], show_value=True, label="Cost per Mid-Market account ($)")
    cost_ent = mo.ui.slider(4000, 20000, 500, value=COST_DEFAULT["Enterprise"], show_value=True, label="Cost per Enterprise account ($)")
    loss_aversion = mo.ui.slider(1, 5, 0.5, value=1, show_value=True, label="Loss aversion: a lost dollar weighs this many gained dollars")
    return COST_DEFAULT, cost_ent, cost_mid, cost_smb, loss_aversion


@app.cell
def _(np, seg_arr_total, seg_n):
    def net_dollars(tau_draws, costs):
        """Net first-year dollars from funding each segment, shape (draws, 3)."""
        return tau_draws / 100 * seg_arr_total - np.asarray(costs, dtype=float) * seg_n

    def averse(x, weight):
        """Asymmetric utility: losses count `weight` times as much as gains."""
        return np.where(x >= 0, x, weight * x)

    def usd(x):
        return f"{'-' if x < 0 else ''}${abs(x) / 1e6:.2f}M" if abs(x) >= 1e5 else f"{'-' if x < 0 else ''}${abs(x):,.0f}"

    def usd_md(x):
        """usd() for use inside mo.md, where a bare dollar sign starts LaTeX."""
        return usd(x).replace("$", "\\$")

    return averse, net_dollars, usd, usd_md


@app.cell
def _(cost_ent, cost_mid, cost_smb, direction_choice, loss_aversion, mo, prior_scale):
    mo.vstack([
        mo.hstack([cost_smb, cost_mid, cost_ent], justify="start", gap=2),
        mo.hstack([prior_scale, direction_choice], justify="start", gap=2),
        loss_aversion,
    ])
    return


@app.cell
def _(DIRECTIONS, SEGMENTS, averse, cost_ent, cost_mid, cost_smb, direction_choice, has_truth, loss_aversion, mo,
      net_dollars, np, pd, plt, prior_scale, seg_idx, seg_n, sensitivity_draws, truth, usd):
    live_costs = [cost_smb.value, cost_mid.value, cost_ent.value]
    live_tau = sensitivity_draws(prior_scale.value, DIRECTIONS[direction_choice.value])
    live_net = net_dollars(live_tau, live_costs)
    live_fund = averse(live_net, loss_aversion.value).mean(axis=0) > 0
    live_true_net = (np.bincount(seg_idx, weights=truth["dollar_gain"], minlength=3)
                     - np.asarray(live_costs) * seg_n) if has_truth else None

    def decision_table():
        table = pd.DataFrame({
            "segment": SEGMENTS,
            "accounts": seg_n,
            "E[net]": [usd(v) for v in live_net.mean(axis=0)],
            "5% worst case": [usd(v) for v in np.percentile(live_net, 5, axis=0)],
            "P(net > 0)": [f"{p:.0%}" for p in (live_net > 0).mean(axis=0)],
            "effect is 'significant'": ["yes" if lo > 0 else "no" for lo in np.percentile(live_tau, 2.5, axis=0)],
            "fund?": ["FUND" if f else "do not fund" for f in live_fund],
        })
        if has_truth:
            table["true net"] = [usd(v) for v in live_true_net]
        return table

    def policy_table():
        policies = {"Fund nobody": np.zeros(3, bool), "Fund everyone": np.ones(3, bool), "Fund the segments marked FUND": live_fund}
        rows = []
        for name, mask in policies.items():
            total = live_net[:, mask].sum(axis=1)
            rows.append({"policy": name, "E[net]": usd(total.mean()), "5% worst case": usd(np.percentile(total, 5)),
                         "P(loses money)": f"{(total < 0).mean():.0%}",
                         **({"true net": usd(live_true_net[mask].sum())} if has_truth else {})})
        return pd.DataFrame(rows)

    def net_distribution_plot():
        fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.5))
        for s, ax in enumerate(axes):
            ax.hist(live_net[:, s] / 1e6, bins=60, color="#2f6fde" if live_fund[s] else "#98a2b3")
            ax.axvline(0, color="#101828", lw=1)
            if has_truth:
                ax.axvline(live_true_net[s] / 1e6, color="#d92d20", ls=":")
            ax.set_title(SEGMENTS[s], fontsize=10, loc="left")
            ax.set_xlabel("Net first-year $M if funded")
            ax.set_yticks([])
        fig.tight_layout()
        return fig

    mo.vstack([decision_table(), net_distribution_plot(), policy_table()])
    return (live_net,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the first table at the default settings.

    - **Every segment has a "significant" effect** (a 95% interval that excludes zero), and
      Enterprise still should not be funded. Its effect in points is real and small, and at
      \$12,000 per account it does not pay back in a year. *Significant* and *worth doing* are
      different questions.
    - **"Fund everyone" makes money and is still the wrong answer.** It beats funding nobody,
      so a yes/no framing would approve it. The targeted policy beats it by the Enterprise loss.
    - **Now raise the loss-aversion slider.** With a symmetric utility you fund anything with
      positive expected value. A CFO who is penalised more for an overspend than rewarded for a
      gain will want more than a coin-flip's confidence. Mid-Market is the segment to watch as
      you raise $k$ and loss aversion together. Asymmetric loss is a legitimate preference.
      Put it in the utility where everyone can see it, instead of hiding it in a significance threshold.
    - **Set the direction to "CSMs pick strugglers"** and SMB and Mid-Market are funded at every
      $k$. That part of the decision is robust even though the estimate is not. Enterprise turns
      into a marginal yes. Its decision hangs on a belief about selection that these data cannot
      settle, which is the mark of a decision worth paying to inform.

    ### Exercise 5 · Expected value of perfect information
    How much would it be worth to know $\tau$ exactly before deciding? For one segment,

    $$\text{EVPI} = E_\tau[\max(0, \text{net}(\tau))] - \max(0, E_\tau[\text{net}(\tau)])$$

    The first term decides after learning $\tau$. The second decides now. Compute EVPI in dollars
    for **Enterprise** with `tau = sensitivity_draws(0.5)` and
    `net = net_dollars(tau, list(COST_DEFAULT.values()))`.
    """)
    return


@app.cell
def _():
    # TODO: EVPI for the Enterprise segment, in dollars
    ex5_evpi_enterprise = None
    return (ex5_evpi_enterprise,)


@app.cell(hide_code=True)
def _(COST_DEFAULT, SEGMENTS, ck, ex5_evpi_enterprise, mo, net_dollars, np, pd, sensitivity_draws, usd):
    def evpi_by_segment(k, direction=0, costs=tuple(COST_DEFAULT.values()), seed=12):
        net = net_dollars(sensitivity_draws(k, direction, seed=seed), list(costs))
        return np.maximum(net, 0).mean(axis=0) - np.maximum(net.mean(axis=0), 0)

    evpi_reference = evpi_by_segment(0.5, seed=99)
    evpi_table = pd.DataFrame({"segment": SEGMENTS,
                               "EVPI, k = 0": [usd(v) for v in evpi_by_segment(0.0)],
                               "EVPI, k = 0.5": [usd(v) for v in evpi_by_segment(0.5)],
                               "EVPI, k = 1": [usd(v) for v in evpi_by_segment(1.0)]})
    mo.vstack([
        ck.check.number(ex5_evpi_enterprise, float(evpi_reference[2]), tol=0.12 * float(evpi_reference[2]), label="Exercise 5:", fmt=",.0f"),
        ck.check.hint("`np.maximum(net[:, 2], 0).mean() - max(net[:, 2].mean(), 0)`. The answer is in the hundreds of thousands of dollars."),
        ck.check.solution("""
    ex5_tau = sensitivity_draws(0.5)
    ex5_net = net_dollars(ex5_tau, list(COST_DEFAULT.values()))
    ex5_evpi_enterprise = np.maximum(ex5_net[:, 2], 0).mean() - max(ex5_net[:, 2].mean(), 0)
    """, notes="EVPI is an upper bound on what any study of this segment is worth. It is large where the decision is "
               "close and the stakes are high (Enterprise), and near zero where no plausible value of the effect "
               "would change the action (SMB). Uncertainty is only worth paying to remove when it could change what you do."),
        evpi_table,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Is a randomised pilot worth a quarter?

    Perfect information is not for sale. A pilot is: randomise onboarding among $n$ accounts per
    arm in one segment, wait a quarter, then decide. Its value is the **expected value of sample
    information**. The calculation is a simulation of your own future:

    1. Draw a true effect $\tau$ from the current posterior (including the sensitivity prior).
    2. Simulate the pilot estimate $\hat\tau \sim N(\tau, \text{se}^2)$ with $\text{se} = \sigma\sqrt{2/n}$.
       The pilot is randomised, so the hidden-confounding term does not apply to it.
    3. Update, decide, and record the payoff. Average over many futures.

    With a normal approximation to the current posterior, step 3 has a closed form for the
    updated mean, which keeps the panel instant. The pilot costs money, and it delays the rollout:
    with a planning horizon of $H$ quarters, only $(H-1)/H$ of the value remains after waiting.
    Simplifications: the pilot outcome is taken to be as informative as a full-year NRR, and the
    costs and benefits of the pilot accounts themselves are folded into the fixed cost.
    """)
    return


@app.cell
def _(SEGMENTS, mo):
    pilot_segment = mo.ui.dropdown(SEGMENTS, value="Enterprise", label="Pilot segment")
    pilot_n = mo.ui.slider(25, 400, 25, value=150, show_value=True, label="Accounts per arm")
    pilot_cost = mo.ui.slider(0, 500_000, 25_000, value=100_000, show_value=True, label="Fixed cost of running the pilot ($)")
    pilot_horizon = mo.ui.slider(2, 12, 1, value=4, show_value=True, label="Planning horizon (quarters)")
    mo.vstack([mo.hstack([pilot_segment, pilot_n], justify="start", gap=2), mo.hstack([pilot_cost, pilot_horizon], justify="start", gap=2)])
    return pilot_cost, pilot_horizon, pilot_n, pilot_segment


@app.cell
def _(base_idata, np, seg_arr_total, seg_n):
    resid_sigma = float(base_idata["posterior"]["sigma"].mean())

    def pilot_value(tau_seg_draws, seg, cost_per_account, n_arm, fixed_cost, horizon, seed=12):
        """Expected net dollars of: deciding now, and of piloting first then deciding."""
        prior_mean, prior_sd = tau_seg_draws.mean(), tau_seg_draws.std()
        se = resid_sigma * np.sqrt(2 / n_arm)
        shrink = prior_sd**2 / (prior_sd**2 + se**2)
        rng = np.random.default_rng(seed)
        # distribution of the posterior mean after the pilot, before seeing it
        future_mean = prior_mean + np.sqrt(shrink) * prior_sd * rng.normal(size=20_000)
        to_net = lambda tau: tau / 100 * seg_arr_total[seg] - cost_per_account * seg_n[seg]
        decide_now = max(to_net(prior_mean), 0.0)
        after_pilot = np.maximum(to_net(future_mean), 0.0).mean()
        evsi = after_pilot - decide_now
        pilot_first = (horizon - 1) / horizon * after_pilot - fixed_cost
        return {"decide_now": decide_now, "evsi": evsi, "pilot_first": pilot_first, "se": se, "shrink": shrink}

    return (pilot_value,)


@app.cell
def _(DIRECTIONS, SEGMENTS, cost_ent, cost_mid, cost_smb, direction_choice, mo, np, pilot_cost, pilot_horizon, pilot_n,
      pilot_segment, pilot_value, plt, prior_scale, sensitivity_draws, usd, usd_md):
    def pilot_panel():
        seg = SEGMENTS.index(pilot_segment.value)
        cost = [cost_smb.value, cost_mid.value, cost_ent.value][seg]
        tau_seg = sensitivity_draws(prior_scale.value, DIRECTIONS[direction_choice.value])[:, seg]
        now = pilot_value(tau_seg, seg, cost, pilot_n.value, pilot_cost.value, pilot_horizon.value)
        sizes = np.arange(25, 401, 25)
        curve = [pilot_value(tau_seg, seg, cost, n, pilot_cost.value, pilot_horizon.value) for n in sizes]
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.plot(sizes, [c["pilot_first"] / 1e6 for c in curve], color="#2f6fde", label="Pilot first, then decide")
        ax.axhline(now["decide_now"] / 1e6, color="#101828", ls="--", label="Decide now")
        ax.axvline(pilot_n.value, color="#98a2b3", lw=0.8)
        ax.set_xlabel("Accounts per arm")
        ax.set_ylabel("Expected net $M")
        ax.legend(fontsize=8, frameon=False)
        ax.set_title(f"{pilot_segment.value}: value of each path", fontsize=10, loc="left")
        fig.tight_layout()
        better = now["pilot_first"] > now["decide_now"]
        verdict = (f"**Run the pilot.** It is worth {usd_md(now['pilot_first'] - now['decide_now'])} more than deciding now."
                   if better else
                   f"**Decide now.** The pilot would cost {usd_md(now['decide_now'] - now['pilot_first'])} more than it is expected to return.")
        return mo.vstack([
            mo.hstack([
                mo.stat(usd(now["decide_now"]), label="Decide now", caption="best action under the current posterior"),
                mo.stat(usd(now["evsi"]), label="EVSI", caption=f"pilot s.e. {now['se']:.2f} pts"),
                mo.stat(usd(now["pilot_first"]), label="Pilot first", caption="after delay and fixed cost"),
            ], justify="start", gap=2),
            fig, mo.md(verdict),
        ])

    pilot_panel()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try, and what each shows:

    - **Enterprise, defaults.** The decision is close and the stakes are the largest, so the pilot
      has real value. Whether it beats deciding now depends on the delay cost and the fixed cost.
    - **Switch the segment to SMB.** EVSI is about zero. No plausible pilot result would stop you
      funding SMB, so the pilot buys nothing and costs a quarter of the benefit. Do not run
      experiments whose result cannot change the decision.
    - **Set $k$ to 0.** EVSI collapses. If you truly believed there was no hidden confounding, the
      observational data would already have told you nearly everything. **The value of an
      experiment comes from your doubt about identification.** That is the link between the two
      halves of this module, and it is the argument to make when someone asks why you want to
      randomise when "we already have the data".
    - **Lengthen the horizon.** A longer payoff period makes a one-quarter delay cheaper, and the
      pilot wins more often.

    ### Exercise 6 · A targeting rule inside Enterprise
    The benefit of onboarding scales with `arr`, and the cost per account does not. So within a
    segment there is a contract size above which onboarding pays. Using the posterior mean of
    $\tau_{\text{Enterprise}}$ from the baseline model (`beta_draws[:, 2].mean()`) and the default
    Enterprise cost, compute the break-even `arr` in dollars.
    """)
    return


@app.cell
def _():
    # TODO: Enterprise accounts with arr above this should be onboarded
    ex6_arr_threshold = None
    return (ex6_arr_threshold,)


@app.cell(hide_code=True)
def _(COST_DEFAULT, accounts, beta_draws, ck, ex6_arr_threshold, has_truth, mo, seg_idx, truth, usd_md):
    arr_threshold = COST_DEFAULT["Enterprise"] / (beta_draws[:, 2].mean() / 100)

    def threshold_policy_value():
        if not has_truth:
            return mo.md("")
        ent = seg_idx == 2
        big = ent & (accounts["arr"].to_numpy() > arr_threshold)
        value = lambda mask: float((truth["dollar_gain"][mask] - COST_DEFAULT["Enterprise"]).sum())
        return mo.md(f"**True first-year value in Enterprise** (simulation only): onboard all {ent.sum()} accounts "
                     f"{usd_md(value(ent))}; onboard none \\$0; onboard the {big.sum()} accounts above the threshold **{usd_md(value(big))}**.")

    mo.vstack([
        ck.check.number(ex6_arr_threshold, float(arr_threshold), tol=3000, label="Exercise 6:", fmt=",.0f"),
        ck.check.hint("Break-even is where `arr * tau / 100 = cost`."),
        ck.check.solution("""
    ex6_arr_threshold = COST_DEFAULT["Enterprise"] / (beta_draws[:, 2].mean() / 100)
    """, notes="A segment that loses money on average contains accounts that make money. The targeting rule comes from the "
               "utility function, with the same CATE. Module 9's uplift models refine the effect side of this; the "
               "utility side is often where more of the money is. It assumes the effect in points does not vary with contract "
               "size inside the segment, which you should check by adding an `arr` interaction before relying on it."),
        threshold_policy_value(),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The sequential version: bandits and Thompson sampling

    A pilot followed by a decision is a two-step policy: explore for a quarter, then exploit
    forever. A bandit interleaves the two. **Thompson sampling** is the Bayesian form and it is
    three lines: draw one value of the effect from the current posterior, take the action that is
    best for that draw, update on the outcome. Actions that are probably good get chosen often,
    actions that are probably bad get chosen occasionally, and exploration fades as the posterior
    tightens. It is expected-utility maximisation applied one account at a time, with a posterior
    draw standing in for the expectation.

    The simulation below onboards Enterprise accounts one at a time. The true net gain per account
    is on the slider. Three policies are compared: fund everyone, a fixed pilot then commit, and
    Thompson sampling. Outcome noise per account is large relative to the mean, as it is in the data.
    """)
    return


@app.cell
def _(mo):
    bandit_true_net = mo.ui.slider(-3000, 3000, 250, value=-500, show_value=True, label="True net gain per onboarded account ($)")
    bandit_true_net
    return (bandit_true_net,)


@app.cell
def _(bandit_true_net, mo, np, plt, usd_md):
    def simulate_bandit(true_net, horizon=800, noise_sd=25_000, prior_sd=5_000, pilot=200, reps=300, seed=12):
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, noise_sd, size=(reps, horizon))
        # Thompson sampling with a normal posterior on the mean net gain; the other arm pays 0 for sure.
        post_prec = np.full(reps, 1 / prior_sd**2)
        post_mean = np.zeros(reps)
        thompson = np.zeros((reps, horizon))
        for step in range(horizon):
            draw = rng.normal(post_mean, 1 / np.sqrt(post_prec))
            act = draw > 0
            reward = np.where(act, true_net + noise[:, step], 0.0)
            thompson[:, step] = np.where(act, true_net, 0.0)
            new_prec = post_prec + act / noise_sd**2
            post_mean = np.where(act, (post_mean * post_prec + reward / noise_sd**2) / new_prec, post_mean)
            post_prec = new_prec
        # Fixed pilot: onboard half of the first `pilot` accounts, then commit to the better arm.
        pilot_mean = true_net + noise[:, :pilot // 2].mean(axis=1)
        commit = pilot_mean > 0
        fixed = np.zeros((reps, horizon))
        fixed[:, :pilot] = true_net / 2
        fixed[:, pilot:] = np.where(commit, true_net, 0.0)[:, None]
        everyone = np.full((reps, horizon), float(true_net))
        return {"Fund everyone": everyone, f"Pilot {pilot}, then commit": fixed, "Thompson sampling": thompson}

    def bandit_plot():
        results = simulate_bandit(bandit_true_net.value)
        best = max(bandit_true_net.value, 0) * np.arange(1, 801)
        fig, ax = plt.subplots(figsize=(6.8, 2.9))
        for (name, path), color in zip(results.items(), ["#98a2b3", "#d9822b", "#2f6fde"]):
            ax.plot((best - path.cumsum(axis=1).mean(axis=0)) / 1e3, label=name, color=color)
        ax.set_xlabel("Accounts decided so far")
        ax.set_ylabel("Expected regret ($K)")
        ax.set_title("Dollars lost versus knowing the right action from the start", fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        totals = " · ".join(f"{name}: {usd_md(path.sum(axis=1).mean())}" for name, path in results.items())
        return mo.vstack([fig, mo.md(f"Expected total net over 800 accounts. {totals}")])

    bandit_plot()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Thompson sampling adapts to the truth without being told how long to explore. Move the slider
    to see that it stops onboarding when the gain is negative and converges on it when positive.

    Now the limits, which matter more for this case than the algorithm does:

    - **Feedback delay.** NRR arrives a year after the decision. A bandit that learns nothing for
      four quarters is a fixed design with extra machinery. Bandits fit fast outcomes: email
      subject lines, in-app prompts, pricing-page variants.
    - **Inference afterwards.** Adaptive assignment makes the simple difference in means biased and
      its interval wrong. If you also need a clean estimate for the board, a fixed randomised
      pilot is easier to defend.
    - **Stationarity.** The algorithm assumes the effect does not drift. Onboarding content,
      CSM staffing and the product all change.
    - **It still randomises.** The assignment probabilities are known, so it sits on rung 2 for
      the same reason an experiment does. It does not help with the observational data you already have.

    ## 7. Reporting a causal result to executives

    An executive needs four things, in this order, on one page. Statistical detail goes in an appendix.

    | Part | What it answers | Common failure |
    |---|---|---|
    | **Decision** | What should we do, and what is it worth? | Leading with a coefficient |
    | **Estimand** | The effect of what, on what, for whom, over what period? | "Onboarding drives retention" |
    | **Assumptions** | What must be true for this to be right, in words a CSM could dispute? | "Controlling for confounders" |
    | **What would change the answer** | Which facts or data would flip the decision, and what would it cost to get them? | A list of generic caveats |

    The cell below fills that template from the numbers in this notebook, at the default costs
    and a $k = 0.5$ sensitivity prior. Treat it as a draft to edit.
    """)
    return


@app.cell
def _(COST_DEFAULT, SEGMENTS, full_rv, mo, nc_table, net_dollars, np, pilot_value, seg_n, sensitivity_draws, usd_md):
    def executive_memo():
        costs = list(COST_DEFAULT.values())
        tau_mid, tau_none = sensitivity_draws(0.5), sensitivity_draws(0.0)
        net = net_dollars(tau_mid, costs)
        fund = net.mean(axis=0) > 0
        funded = [s for s, f in zip(SEGMENTS, fund) if f] or ["no segment"]
        held = [s for s, f in zip(SEGMENTS, fund) if not f]
        targeted = net[:, fund].sum(axis=1)
        everyone = net.sum(axis=1)
        pilot = pilot_value(tau_mid[:, 2], 2, costs[2], 150, 100_000, 4)
        nc_valid = nc_table[nc_table["adjustment set"].str.contains("valid")]["z"].abs().max()
        lines = [
            f"**Decision.** Fund guided onboarding for {' and '.join(funded)}"
            + (f". Do not fund it for {' or '.join(held)} at the current cost" if held else "") + ". "
            f"Expected first-year net gain: **{usd_md(targeted.mean())}** (90% range {usd_md(np.percentile(targeted, 5))} to "
            f"{usd_md(np.percentile(targeted, 95))}; probability of losing money {(targeted < 0).mean():.0%}). "
            f"Funding every account is expected to return {usd_md(everyone.mean())}, less than the targeted plan.",
            "**Estimand.** The change in net revenue retention over the contract year if an account receives guided "
            "onboarding versus not, by segment: "
            + ", ".join(f"{s} {m:+.1f} points" for s, m in zip(SEGMENTS, tau_none.mean(axis=0)))
            + ". Dollars are first-year revenue only; multi-year effects would add to the gain.",
            "**Assumptions.** These are observational data. The estimate is right if CSMs chose accounts using only "
            "segment and early product usage, or using other things that do not themselves drive retention. We cannot test that "
            f"directly. Two checks that could have exposed a problem did not (largest |z| on the negative controls: {nc_valid:.1f}). "
            f"A hidden factor would need to explain {full_rv:.0%} of the remaining variation in both who was onboarded and in "
            "retention to erase the effect; early usage, the strongest driver we know, falls well short of that. "
            "The ranges above already allow for a hidden factor up to about half as strong as early usage, in either direction.",
            "**What would change the answer.** (1) Enterprise is close: "
            f"its expected net is {usd_md(net[:, 2].mean())} with a {(net[:, 2] > 0).mean():.0%} chance of being positive. "
            f"A randomised pilot of 150 Enterprise accounts per arm for one quarter is worth about {usd_md(pilot['evsi'])} in better decisions"
            + (", more than its cost and delay." if pilot["pilot_first"] > pilot["decide_now"] else ", which does not cover its cost and delay at a one-year horizon.")
            + " (2) If CSMs select on something unrecorded that favours healthy accounts, the SMB and Mid-Market gains shrink; "
            "logging the CSM's pre-assignment health score would settle it. (3) Onboarding cost: the Enterprise decision "
            "flips if the per-account cost falls by roughly "
            f"{usd_md(abs(net[:, 2].mean()) / seg_n[2])} or if it is restricted to the largest contracts.",
        ]
        return mo.callout(mo.md("### Draft memo to the CFO\n\n" + "\n\n".join(lines)), kind="neutral")

    executive_memo()
    return


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The CFO pushes back", """
    You sent the memo. Her reply:

    *"Two things. First, last year Sales Ops showed me a propensity-matched analysis with a p-value of 0.001 that
    said the executive-sponsor program was a sure thing, and it did nothing. Why is this different? Second, you
    want me to hold back on Enterprise, our most valuable accounts, because of a model. Convince me, or tell me
    what you would need to be convinced yourself."*

    Write the reply. It should (1) explain in two sentences why a small p-value did not protect the earlier analysis
    and what you did here that it did not, (2) state the sensitivity prior you are reporting under and defend it,
    (3) make the Enterprise recommendation as a decision with a utility, including the option she did not ask about,
    and (4) say what observation would make you change your mind, in each direction.

    Work in new cells below. Use the panels above to get your numbers.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **Why this is different.** A p-value measures sampling noise under the assumption that matching removed all
    selection. With thousands of accounts it will be tiny whether or not that assumption holds, so it carried no
    information about the thing that went wrong. Here I have separated the two: the interval I gave you includes an
    explicit allowance for selection we cannot see, and I ran two checks (last year's NRR, the webinar invitation)
    that would have shown an effect where none can exist if CSMs were selecting on something we missed. Both came back clean.

    **The prior I am reporting under.** A hidden factor up to about half as strong as early product usage, on both
    the selection side and the retention side, direction unknown. Usage is the strongest driver of retention we
    measure, and CSMs say it is the main thing they look at. If you believe CSMs lean toward struggling accounts, which is what
    they tell us, the SMB and Mid-Market numbers are floors. If you want the answer under a harsher prior, at "as
    strong as usage" SMB still pays with high probability and Mid-Market becomes a closer call.

    **Enterprise.** The effect in Enterprise is real: about four NRR points. At \$12,000 per account that is
    roughly break-even on first-year revenue, leaning negative. So the choice is among three actions. Fund all of
    Enterprise: expected to lose about \$1.2M, with a real chance of a multi-million swing either way. Fund none: zero.
    Or the two better options: fund only contracts above about \$300K, where the same four points clear the cost;
    and randomise onboarding among 150 or so of the remaining Enterprise accounts per arm this quarter. The pilot
    is worth several hundred thousand dollars in expected decision quality because this is the one segment where
    the answer could go either way. I would not run a pilot in SMB: no result would change what we do there.

    **What would change my mind.** Toward funding all of Enterprise: a pilot estimate above about 4.4 points, a
    multi-year retention effect (I counted one year), or a cost per account under about \$10,000. Against
    funding SMB and Mid-Market: evidence that CSMs choose accounts on an unrecorded signal that predicts renewal
    on its own, for example a negative-control check on the CSM health score once we log it, or a failed
    negative control on next year's cohort.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - Every observational estimate has a sensitivity prior. The standard analysis uses a point mass
      at "no hidden confounding". State yours, benchmark it against the strongest driver the
      domain expert can name, and argue the direction from how treatment was assigned.
    - Sensitivity analysis tells you how much confounding it would take. Negative controls tell
      you whether there is some. A noisy measurement of the confounder with known reliability
      beats both, because it restores identification.
    - A latent confounder with no measurement is not identified: its posterior is its prior, and
      more rows will not narrow the effect. Only different data will.
    - Decisions maximise posterior expected utility. Significance is not an input. Asymmetric
      preferences belong in the utility function.
    - The value of an experiment comes from the chance that it changes the decision. Compute it
      before asking for one, and before agreeing to one.

    **Make it yours.** Take the last causal estimate your team shipped. Write down the strongest
    driver of the outcome that was not in the model, guess its two partial R² with a domain
    expert, and compute the bias. Then write the utility function for the decision it informed
    and check whether any value inside the widened interval would have changed the action.

    **Next:** the capstones. `capstone_work.py` walks the full workflow on a question from your
    own company. `capstone_sports.py` does the same on real NFL data.
    """)
    return


if __name__ == "__main__":
    app.run()

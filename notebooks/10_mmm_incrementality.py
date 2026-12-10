import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="10 · Marketing mix models and incrementality")


@app.cell
def _():
    import warnings

    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import pytensor.tensor as pt
    import statsmodels.formula.api as smf

    import coursekit as ck
    from coursekit.scenarios import m10_marketing as mk

    warnings.filterwarnings("ignore")
    CHANNELS = mk.CHANNELS
    CHANNEL_COLORS = dict(zip(CHANNELS, ["#2f6fde", "#d9822b", "#2e7d32", "#7a5af8"]))
    return CHANNELS, CHANNEL_COLORS, az, ck, mk, mo, np, pd, plt, pm, pt, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 10 · Marketing mix models and incrementality

    **Case:** Northwind's CMO has three years of weekly spend on paid search, paid social, events and
    webinars, and the qualified pipeline created each week. She wants the return on each channel and
    a recommendation for next year's mix. The data is simulated, so each channel's true contribution
    and ROAS are known. **Time:** about 2 hours. **You need:** DAGs and backdoor adjustment (Modules 1
    and 3), the Bayesian workflow (Module 2), difference-in-differences (Module 7).

    By the end you can:

    1. Draw the DAG behind a marketing mix model (MMM) and say which channel effects it identifies.
    2. Write adstock and saturation transforms in PyTensor and build the MMM by hand in PyMC, with
       priors chosen by prior predictive checks.
    3. Decompose pipeline into channel contributions and report ROAS as posteriors.
    4. Diagnose over-credit caused by demand confounding and fix it with a proxy control and with a
       geo lift test, analysed by a Bayesian difference-in-differences.
    5. Recognise what an MMM cannot identify (collinear channels, flat spend, the adstock and
       saturation ridge) from the shape of the posterior.
    6. Turn the posterior into a budget reallocation with an expected gain and a probability of
       being right, and know where the model is extrapolating.

    The habit this module builds: **an MMM is a causal model whether or not anyone says so. Its
    coefficients are only as good as its DAG.**
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m10")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Three ways to answer "what did marketing do?"

    | Tool | What it computes | Rung | What it assumes |
    |---|---|---|---|
    | Attribution dashboard (last touch, multi-touch) | Which touches preceded each opportunity | 1 | Nothing causal. A buyer who was going to convert anyway still clicks a branded search ad |
    | Marketing mix model | $E[\text{pipeline} \mid do(\text{spend})]$ from time-series variation in spend | 2 | A DAG: everything that moves both spend and pipeline is in the model |
    | Lift test (geo holdout) | The same quantity, for one channel, at one spend level | 2 | Randomised regions, parallel trends |

    A dashboard cannot be fixed with a better attribution rule, because the question it answers is
    "who touched what", and the budget question is "what happens if we spend differently". The MMM
    answers the budget question for every channel at once and leans on assumptions. The lift test
    needs few assumptions and answers narrowly. The module uses the second to discipline the first.
    """)
    return


@app.cell
def _(mo):
    # Bring your own data: DATA_PATH is a weekly CSV/Parquet with the columns in mk.WEEKLY_SCHEMA.
    # GEO_PATH is a region x week file for a geo holdout test of paid search (mk.GEO_SCHEMA).
    # Leave both as None to use the simulated data and the answer key. If you set DATA_PATH and leave
    # GEO_PATH as None, the simulated geo test is used so the cells still run; ignore the calibrated
    # model in that case, because the experiment is not yours.
    DATA_PATH = None
    GEO_PATH = None
    mo.md("`DATA_PATH = None` → using simulated marketing data with a known answer key.") if DATA_PATH is None else mo.md(f"Using your data: `{DATA_PATH}`")
    return DATA_PATH, GEO_PATH


@app.cell
def _(CHANNELS, DATA_PATH, GEO_PATH, mk):
    weekly, truth = mk.load(DATA_PATH)
    geo, geo_truth = mk.load_geo(GEO_PATH)
    has_truth = truth is not None
    has_geo_truth = geo_truth is not None and (DATA_PATH is None or GEO_PATH is not None)
    spend_cols = [f"spend_{c}" for c in CHANNELS]
    spend_totals = weekly[spend_cols].sum().to_numpy()
    weekly.head(6)
    return geo, geo_truth, has_geo_truth, has_truth, spend_cols, spend_totals, truth, weekly


@app.cell
def _(CHANNELS, CHANNEL_COLORS, has_truth, plt, truth, weekly):
    def data_picture():
        fig, axes = plt.subplots(3 if has_truth else 2, 1, figsize=(10, 6.2 if has_truth else 4.4), sharex=True)
        axes[0].plot(weekly.week, weekly.pipeline, color="#101828", lw=1)
        axes[0].axvline(weekly.week[weekly.launch.to_numpy().argmax()], color="#b42318", ls=":", lw=1)
        axes[0].set_ylabel("Pipeline, $k per week")
        axes[0].set_title("Qualified pipeline (dotted line: product launch)", fontsize=10, loc="left")
        for c in CHANNELS:
            axes[1].plot(weekly.week, weekly[f"spend_{c}"], color=CHANNEL_COLORS[c], lw=1, label=c)
        axes[1].set_ylabel("Spend, $k per week")
        axes[1].legend(frameon=False, fontsize=8, ncol=4)
        if has_truth:
            axes[2].plot(weekly.week, truth["latent"]["demand"], color="#667085", lw=1, label="latent demand (never observed)")
            twin = axes[2].twinx()
            twin.plot(weekly.week, weekly.category_index, color="#d9822b", lw=1, alpha=0.8)
            twin.set_ylabel("category_index", color="#d9822b")
            axes[2].set_ylabel("Demand (sd units)")
            axes[2].legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        return fig

    data_picture()
    return


@app.cell
def _(CHANNELS, has_truth, mo, np, pd, smf, spend_totals, truth, weekly):
    def spreadsheet_regression():
        fit = smf.ols("pipeline ~ spend_search + spend_social + spend_events + spend_webinars + launch + t",
                      data=weekly.assign(t=np.arange(len(weekly)))).fit()
        table = pd.DataFrame({
            "channel": CHANNELS,
            "total spend ($k)": spend_totals.round(0),
            "regression: pipeline $ per spend $": [fit.params[f"spend_{c}"] for c in CHANNELS],
            "std err": [fit.bse[f"spend_{c}"] for c in CHANNELS],
            "true ROAS": [truth["roas"][c] if has_truth else np.nan for c in CHANNELS],
        }).round(2)
        return fit, table

    ols_fit, ols_table = spreadsheet_regression()
    mo.vstack([
        mo.md("**The spreadsheet version.** A linear regression of weekly pipeline on weekly spend, launch and a trend. "
              "ROAS here means pipeline dollars per dollar of spend."),
        ols_table,
        mo.md((f"Events gets {ols_table.iloc[2, 2]:.1f} against a true {ols_table.iloc[2, 4]:.1f}, because its effect arrives in the weeks "
               f"after the spend. Webinars has a standard error of {ols_table.iloc[3, 3]:.1f}, which is no estimate at all. "
               if has_truth else "")
              + ("Search lands near its true value here. Section 4 fits a better-specified model without a demand control and "
                 "gets search badly wrong, so read that as errors that happened to offset. " if has_truth else "") +
              "This regression is already a causal model. It claims that spend acts only in the week it is spent, that every "
              "dollar returns the same, and that nothing outside the regression moves both spend and pipeline. The rest of "
              "the module replaces each claim with a better one."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Model: the DAG an MMM assumes

    Three facts about how Northwind's spend gets set, from talking to the marketing ops team:

    - **Paid search follows demand.** Most search spend is on branded and category keywords, paid per
      click. When more buyers are in market, they search more, clicks rise and spend rises with them.
      Those same buyers create pipeline whether or not the ad exists. `demand` has no column.
    - **A quarterly budget plan** sets social, webinars and part of search together.
    - **The product launch** raised pipeline and came with a burst of paid social.

    `category_index` is a third-party search-interest index for the product category. It is an effect
    of demand, so it is a noisy measurement of it.
    """)
    return


@app.cell
def _(ck, mk):
    ck.dags.draw(mk.MMM_DAG, latent=mk.MMM_LATENT, treatment="spend_search", outcome="pipeline", figsize=(10, 4.8))
    return


@app.cell
def _(ck, mk, mo):
    def identification_table():
        others = lambda c: [f"spend_{k}" for k in mk.CHANNELS if k != c]
        rows = []
        for channel in ("search", "social"):
            base = others(channel) + ["launch", "season"]
            for label, extra in [("other channels, launch, season", []), ("+ category_index", ["category_index"]),
                                 ("+ demand (if it were observed)", ["demand"])]:
                ok = ck.dags.is_valid_backdoor_set(mk.MMM_DAG, f"spend_{channel}", "pipeline", base + extra)
                rows.append(f"| `spend_{channel}` | {label} | **{ok}** |")
        return mo.md("| Effect of | Adjusting for | Backdoor criterion satisfied? |\n|---|---|---|\n" + "\n".join(rows))

    identification_table()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Identify.** Read the table before any modelling.

    - The effect of paid search is **not identified** from the observed columns. The path
      `spend_search ← demand → pipeline` is open and `demand` is latent. Adding `category_index` does not
      close it: a proxy is a child of the confounder, and conditioning on a child blocks the path only
      in part. How much depends on how well the index tracks demand, which the data cannot tell you.
    - The effect of paid social is not cleanly identified either, and the reason is less obvious.
      Social shares a budget plan with search, so search must be in the model. But search is a
      collider between `budget_plan` and `demand`. Conditioning on it opens
      `spend_social ← budget_plan → spend_search ← demand → pipeline`. One confounded channel leaks
      into the others.
    - If demand were observed, everything would be identified.

    So the honest position before fitting anything: the MMM will over-credit search by an amount
    the time series cannot reveal. Two things can help. A good proxy shrinks the bias. An experiment
    measures the search effect directly, without the DAG. Sections 5 to 7 do both.

    One simplification in the picture: the DAG is collapsed over time. Spend this week also affects
    pipeline in later weeks, which is the adstock in the next section.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Two transforms carry the marketing theory

    **Adstock (carry-over).** An event in March still creates pipeline in April. Geometric adstock
    replaces spend with a weighted sum of the current and previous weeks, with weights
    $\alpha^0, \alpha^1, \dots, \alpha^{L-1}$ normalised to sum to 1:

    $$a_t = \frac{\sum_{l=0}^{L-1} \alpha^l\, s_{t-l}}{\sum_{l=0}^{L-1} \alpha^l}$$

    **Saturation (diminishing returns).** The tenth thousand dollars in a week buys less than the
    first. A one-parameter curve that does this:

    $$f(a) = \frac{a}{a + \kappa}$$

    $\kappa$ is the half-saturation point: the adstocked spend at which the channel delivers half of
    its ceiling. The channel's weekly contribution is $\beta \cdot f(a_t)$, with $\beta$ the ceiling.

    Three parameters per channel, and each has a business meaning. Move them and watch what changes.
    """)
    return


@app.cell
def _(CHANNELS, mo):
    transform_channel = mo.ui.dropdown(CHANNELS, value="events", label="Channel")
    transform_alpha = mo.ui.slider(0.0, 0.95, 0.05, value=0.6, label="Adstock decay α", show_value=True)
    transform_kappa = mo.ui.slider(0.2, 5.0, 0.1, value=1.5, label="Half-saturation κ (multiples of mean weekly spend)", show_value=True)
    mo.hstack([transform_channel, transform_alpha, transform_kappa], justify="start", gap=2)
    return transform_alpha, transform_channel, transform_kappa


@app.cell
def _(np):
    MAX_LAG = 8

    def geometric_adstock(spend, alpha, max_lag=MAX_LAG):
        """NumPy reference version: normalised geometric carry-over."""
        weights = alpha ** np.arange(max_lag)
        weights = weights / weights.sum()
        padded = np.concatenate([np.zeros(max_lag - 1), np.asarray(spend, dtype=float)])
        return np.array([padded[i:i + max_lag][::-1] @ weights for i in range(len(spend))])

    def saturate(adstocked, kappa):
        return adstocked / (adstocked + kappa)
    return MAX_LAG, geometric_adstock, saturate


@app.cell
def _(CHANNEL_COLORS, MAX_LAG, geometric_adstock, mo, np, plt, saturate, transform_alpha, transform_channel, transform_kappa, weekly):
    def transform_view(channel, alpha, kappa):
        spend = weekly[f"spend_{channel}"].to_numpy()
        x = spend / spend.mean()
        ad = geometric_adstock(x, alpha)
        color = CHANNEL_COLORS[channel]
        fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
        axes[0].plot(x[:78], color="#98a2b3", lw=1, label="spend")
        axes[0].plot(ad[:78], color=color, lw=1.4, label="adstocked")
        axes[0].set_xlabel("Week (first 18 months)")
        axes[0].set_ylabel("Multiples of mean spend")
        axes[0].legend(frameon=False, fontsize=8)
        grid = np.linspace(0, max(ad.max(), x.max()) * 1.05, 200)
        axes[1].plot(grid, saturate(grid, kappa), color=color)
        axes[1].plot(ad, np.full_like(ad, -0.03), "|", color="#101828", ms=6, alpha=0.4)
        axes[1].axvline(kappa, color="#667085", ls=":", lw=1)
        axes[1].set_xlabel("Adstocked spend (ticks: observed weeks)")
        axes[1].set_ylabel("Share of ceiling delivered")
        axes[1].set_ylim(-0.06, 1)
        axes[2].plot(saturate(ad, kappa)[:78], color=color, lw=1.2)
        axes[2].set_xlabel("Week")
        axes[2].set_ylabel("Contribution / ceiling")
        fig.tight_layout()
        weights = alpha ** np.arange(MAX_LAG)
        first_week = weights[0] / weights.sum()
        half_life = np.log(0.5) / np.log(alpha) if alpha > 0 else 0.0
        avg_response = saturate(1.0, kappa)                      # at mean spend, per unit of spend
        marginal = kappa / (1.0 + kappa) ** 2                    # derivative at mean spend
        seen = np.mean(ad > kappa)
        return mo.vstack([
            mo.hstack([mo.stat(f"{first_week:.0%}", label="Effect landing in the week of spend"),
                       mo.stat(f"{half_life:.1f} wk", label="Carry-over half-life"),
                       mo.stat(f"{marginal / avg_response:.0%}", label="Marginal ROAS as a share of average ROAS", caption="at mean spend"),
                       mo.stat(f"{seen:.0%}", label="Weeks with adstocked spend above κ")], justify="start", gap=1.5),
            fig])

    transform_view(transform_channel.value, transform_alpha.value, transform_kappa.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to notice:

    - Raising $\alpha$ smooths a lumpy channel like events into a slow wave. For a channel with steady
      spend (try search) the adstocked series barely changes with $\alpha$. **If spend hardly moves,
      the data cannot tell you the carry-over.**
    - Marginal ROAS is always below average ROAS on a saturating curve, at mean spend by the factor
      $\kappa / (1 + \kappa)$. Budget decisions run on marginal ROAS. Reports usually show average ROAS.
    - Push $\kappa$ to 5. Every observed week sits on the nearly straight part of the curve. Then only
      the slope $\beta / \kappa$ matters, and $\beta$ and $\kappa$ cannot be told apart. Section 8
      shows that ridge in the posterior.

    ## 4. The model, by hand

    $$\text{pipeline}_t = \underbrace{b_0 + b_1 t + \text{season}_t + b_L\,\text{launch}_t}_{\text{baseline}}
      + \sum_c \beta_c\, f\big(a_{c,t};\ \kappa_c\big) + \varepsilon_t$$

    Pipeline is divided by its mean and each channel's spend by its mean, so priors are on a
    readable scale: a contribution of 0.10 is 10% of average weekly pipeline.

    One parameterisation choice matters for sampling. $\beta_c$ and $\kappa_c$ trade off along a
    ridge, so the model samples $b_c$, **the contribution at mean spend**, and derives the ceiling as
    $\beta_c = b_c (1 + \kappa_c)$. The data pins down $b_c$ far better than the ceiling. With $\beta_c$
    sampled directly this model produced a few divergences per run; with $b_c$ it produces none.

    ### Priors, checked by what they predict

    Use the slider to set the prior mean of $b_c$ and see the implied prior on the share of pipeline
    that media explains. A CMO can react to that number. She cannot react to "Gamma(2, 20)".
    """)
    return


@app.cell
def _(mo):
    prior_b_mean = mo.ui.slider(0.02, 0.5, 0.02, value=0.1, label="Prior mean of each channel's contribution at mean spend (share of pipeline)", show_value=True)
    prior_b_mean
    return (prior_b_mean,)


@app.cell
def _(CHANNELS, mo, np, plt, prior_b_mean):
    def prior_share_view(mean_b, n=20_000):
        rng = np.random.default_rng(0)
        b = rng.gamma(2.0, mean_b / 2.0, size=(n, len(CHANNELS)))
        media = b.sum(axis=1)
        fig, ax = plt.subplots(figsize=(6.5, 2.3))
        ax.hist(media, bins=np.linspace(0, 2, 81), color="#2f6fde")
        ax.axvline(1.0, color="#b42318", lw=1.2)
        ax.set_xlabel("Prior share of average pipeline explained by the four channels (red: 100%)")
        ax.set_yticks([])
        fig.tight_layout()
        return mo.vstack([fig, mo.md(
            f"Prior mean per channel {mean_b:.2f} → media explains {np.quantile(media, 0.055):.0%} to {np.quantile(media, 0.945):.0%} "
            f"of pipeline (89% interval), and the prior puts **{np.mean(media > 1):.0%}** on media explaining more than all of it.")])

    prior_share_view(prior_b_mean.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At 0.10 per channel the prior says media most likely drives a fifth to two thirds of pipeline,
    which is a defensible range for a B2B company with an inbound motion and a sales team. At 0.40 the
    prior believes media creates more pipeline than exists. We use Gamma(2, 20), mean 0.10. The Gamma
    with shape 2 also keeps mass away from exactly zero, which matters for geometry: a half-normal
    piles up against the boundary for weak channels.

    The remaining priors: $\alpha_c \sim \text{Beta}(2, 3)$ (carry-over is usually under half per
    week and rarely above 0.8), $\kappa_c \sim \text{LogNormal}(0.3, 0.7)$ (half-saturation somewhere
    between a third of mean spend and five times it).
    """)
    return


@app.cell
def _(CHANNELS, MAX_LAG, geo, np, spend_cols, weekly):
    def make_mmm_design(df):
        spend = df[spend_cols].to_numpy(float)
        spend_mean = spend.mean(axis=0)
        x = spend / spend_mean
        n = len(df)
        # lagged[t, c, l] = scaled spend of channel c at week t - l (zero before the data starts)
        lagged = np.stack([np.concatenate([np.zeros((lag, len(CHANNELS))), x[:n - lag]], axis=0) for lag in range(MAX_LAG)], axis=-1)
        angle = 2 * np.pi * df.week.dt.dayofyear.to_numpy() / 365.25
        proxy = df.category_index.to_numpy(float)
        return {
            "n": n, "spend": spend, "spend_mean": spend_mean, "lagged": lagged,
            "y_mean": float(df.pipeline.mean()), "y": df.pipeline.to_numpy(float) / df.pipeline.mean(),
            "trend": np.arange(n) / n,
            "fourier": np.c_[np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)],
            "launch": df.launch.to_numpy(float),
            "proxy": (proxy - proxy.mean()) / proxy.std(),
        }

    design = make_mmm_design(weekly)
    # National paid-search spend per week during the geo test: the spend level the experiment speaks to.
    lift_test_spend = float(geo[geo.period == "test"].groupby("week").spend_search_planned.sum().mean())
    return design, lift_test_spend


@app.cell
def _(CHANNELS, MAX_LAG, design, pm, pt):
    def adstock_pt(lagged, alpha):
        """Geometric adstock in PyTensor. lagged: (week, channel, lag); alpha: (channel,)."""
        weights = alpha[:, None] ** pt.arange(MAX_LAG)[None, :]
        weights = weights / weights.sum(axis=1, keepdims=True)
        return (lagged * weights[None, :, :]).sum(axis=-1)

    def saturate_pt(adstocked, kappa):
        return adstocked / (adstocked + kappa)

    def build_mmm(use_proxy=False, lift=None):
        """Marketing mix model.

        use_proxy: add the standardised demand proxy as a control.
        lift: None, or (roas_mean, roas_sd, weekly_spend) from an experiment on the FIRST channel.
              Adds one likelihood term tying the model's ROAS at that spend level to the experiment.
        """
        with pm.Model(coords={"channel": CHANNELS, "fourier": ["sin1", "cos1", "sin2", "cos2"]}) as model:
            alpha = pm.Beta("alpha", 2, 3, dims="channel")
            kappa = pm.LogNormal("kappa", 0.3, 0.7, dims="channel")
            b_mean_spend = pm.Gamma("b_mean_spend", alpha=2, beta=20, dims="channel")
            ceiling = pm.Deterministic("ceiling", b_mean_spend * (1 + kappa), dims="channel")
            adstocked = adstock_pt(design["lagged"], alpha)
            contribution = ceiling * saturate_pt(adstocked, kappa)                       # (week, channel)

            intercept = pm.Normal("intercept", 0.6, 0.3)
            trend = pm.Normal("trend", 0, 0.3)
            season = pm.Normal("season", 0, 0.1, dims="fourier")
            launch = pm.Normal("launch", 0, 0.2)
            mu = (intercept + trend * design["trend"] + pt.dot(design["fourier"], season) + launch * design["launch"]
                  + contribution.sum(axis=1))
            if use_proxy:
                demand_proxy = pm.Normal("demand_proxy", 0, 0.2)
                mu = mu + demand_proxy * design["proxy"]
            sigma = pm.HalfNormal("sigma", 0.1)
            pm.Normal("pipeline", mu, sigma, observed=design["y"])
            if lift is not None:
                x_test = lift[2] / design["spend_mean"][0]
                roas_at_test = pm.Deterministic(
                    "roas_at_test", ceiling[0] * saturate_pt(x_test, kappa[0]) * design["y_mean"] / lift[2])
                pm.Normal("lift_test", roas_at_test, lift[1], observed=lift[0])
        return model

    def sample_mmm(model, seed=10):
        with model:
            return pm.sample(draws=2000, tune=2000, chains=4, target_accept=0.98, random_seed=seed, progressbar=False)
    return build_mmm, sample_mmm


@app.cell
def _(CHANNELS, MAX_LAG, az, design, np):
    def contribution_draws(source, multipliers=None, n_draws=1000, group="posterior"):
        """Channel contributions in $k for each draw: array (draw, week, channel).

        multipliers scales each channel's whole spend history (for what-if budgets)."""
        draws = az.extract(source, group=group, num_samples=n_draws, random_seed=0) if group == "posterior" else az.extract(source, group=group)
        alpha, kappa, ceiling = draws["alpha"].values.T, draws["kappa"].values.T, draws["ceiling"].values.T   # (draw, channel)
        weights = alpha[:, :, None] ** np.arange(MAX_LAG)[None, None, :]
        weights = weights / weights.sum(axis=2, keepdims=True)
        lagged = design["lagged"] if multipliers is None else design["lagged"] * np.asarray(multipliers)[None, :, None]
        adstocked = np.einsum("tcl,dcl->dtc", lagged, weights)
        return ceiling[:, None, :] * adstocked / (adstocked + kappa[:, None, :]) * design["y_mean"]

    def roas_draws(source, **kw):
        """Average ROAS per channel over the whole window: (draw, channel)."""
        return contribution_draws(source, **kw).sum(axis=1) / design["spend"].sum(axis=0)

    def marginal_roas_draws(source, bump=0.10):
        base = contribution_draws(source).sum(axis=1)
        out = []
        for i in range(len(CHANNELS)):
            mult = np.ones(len(CHANNELS))
            mult[i] = 1 + bump
            out.append((contribution_draws(source, multipliers=mult).sum(axis=1)[:, i] - base[:, i]) / (bump * design["spend"][:, i].sum()))
        return np.stack(out, axis=1)
    return contribution_draws, marginal_roas_draws, roas_draws


@app.cell
def _(CHANNELS, CHANNEL_COLORS, build_mmm, contribution_draws, design, mo, np, plt, pm, roas_draws, weekly):
    mmm_naive = build_mmm()

    def mmm_prior_check():
        with mmm_naive:
            prior = pm.sample_prior_predictive(draws=500, random_seed=10)
        y_prior = prior["prior_predictive"]["pipeline"].values.reshape(500, -1) * design["y_mean"]
        share = contribution_draws(prior, group="prior").sum(axis=(1, 2)) / weekly.pipeline.sum()
        roas = roas_draws(prior, group="prior")
        fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
        lo, hi = np.quantile(y_prior, [0.055, 0.945], axis=0)
        axes[0].fill_between(weekly.week, lo, hi, color="#98a2b3", alpha=0.5, label="89% prior predictive")
        axes[0].plot(weekly.week, weekly.pipeline, color="#101828", lw=0.8, label="observed")
        axes[0].set_ylabel("Pipeline, $k")
        axes[0].tick_params(axis="x", labelrotation=30, labelsize=7)
        axes[0].legend(frameon=False, fontsize=7)
        axes[1].hist(share, bins=30, color="#2f6fde")
        axes[1].set_xlabel("Prior media share of pipeline")
        axes[1].set_yticks([])
        axes[2].boxplot([roas[:, i] for i in range(len(CHANNELS))], vert=False, whis=(5.5, 94.5), showfliers=False, tick_labels=CHANNELS,
                        medianprops={"color": "#101828"})
        axes[2].set_xlabel("Prior ROAS (box: middle 50%, whiskers: 89%)")
        fig.tight_layout()
        return fig, np.quantile(share, [0.055, 0.945]), np.quantile(roas, [0.055, 0.945])

    mmm_prior_fig, mmm_prior_share, mmm_prior_roas = mmm_prior_check()
    mo.vstack([mmm_prior_fig, mo.md(
        f"The full model's prior: pipeline anywhere in a broad band around what was observed, media share between "
        f"{mmm_prior_share[0]:.0%} and {mmm_prior_share[1]:.0%}, channel ROAS between {mmm_prior_roas[0]:.1f} and {mmm_prior_roas[1]:.1f}. "
        "No channel is assumed to be better than another, and a ROAS far above 10 is treated as unlikely before the data is seen.")])
    return (mmm_naive,)


@app.cell
def _(ck, mmm_naive, sample_mmm):
    idata_naive = sample_mmm(mmm_naive)
    ck.check.diagnostics(idata_naive)
    return (idata_naive,)


@app.cell
def _(design, idata_naive, mmm_naive, mo, np, plt, pm, weekly):
    def mmm_ppc(model, idata, title, seed=1):
        with model:
            ppc = pm.sample_posterior_predictive(idata["posterior"].isel(draw=slice(None, None, 4)), var_names=["pipeline"],
                                                 progressbar=False, random_seed=seed)
        rep = ppc["posterior_predictive"]["pipeline"].values.reshape(-1, design["n"]) * design["y_mean"]
        lo, hi = np.quantile(rep, [0.055, 0.945], axis=0)
        obs = weekly.pipeline.to_numpy()
        resid = obs - rep.mean(axis=0)
        fig, axes = plt.subplots(1, 2, figsize=(11, 2.8), gridspec_kw={"width_ratios": [3, 1]})
        axes[0].fill_between(weekly.week, lo, hi, color="#2f6fde", alpha=0.35, label="89% posterior predictive")
        axes[0].plot(weekly.week, obs, color="#101828", lw=0.8, label="observed")
        axes[0].set_ylabel("Pipeline, $k")
        axes[0].set_title(title, fontsize=10, loc="left")
        axes[0].legend(frameon=False, fontsize=7)
        axes[1].hist(rep.std(axis=1), bins=30, color="#2f6fde", alpha=0.6)
        axes[1].axvline(obs.std(), color="#101828")
        axes[1].set_xlabel("sd of weekly pipeline\n(line: observed)")
        axes[1].set_yticks([])
        fig.tight_layout()
        return fig, float(np.mean((obs >= lo) & (obs <= hi))), float(np.corrcoef(resid[1:], resid[:-1])[0, 1])

    naive_ppc_fig, naive_ppc_cover, naive_resid_ac = mmm_ppc(mmm_naive, idata_naive, "Model 1 (no demand control): posterior predictive")
    mo.vstack([naive_ppc_fig, mo.md(
        f"{naive_ppc_cover:.0%} of weeks fall inside the 89% band, and the replicated series has the right spread. "
        f"Lag-1 autocorrelation of the residuals: **{naive_resid_ac:.2f}**. The fit looks fine. Keep that in mind for the next table.")])
    return (mmm_ppc,)


@app.cell
def _(CHANNELS, CHANNEL_COLORS, contribution_draws, has_truth, idata_naive, marginal_roas_draws, mo, np, pd, plt, roas_draws,
      truth, weekly):
    def roas_table(idata):
        roas, mroas = roas_draws(idata), marginal_roas_draws(idata)
        share = contribution_draws(idata).sum(axis=1) / weekly.pipeline.sum()
        return pd.DataFrame({
            "channel": CHANNELS,
            "share of pipeline": share.mean(axis=0),
            "true share": [truth["contribution_share"][c] if has_truth else np.nan for c in CHANNELS],
            "ROAS": roas.mean(axis=0),
            "ROAS 89% lower": np.quantile(roas, 0.055, axis=0),
            "ROAS 89% upper": np.quantile(roas, 0.945, axis=0),
            "true ROAS": [truth["roas"][c] if has_truth else np.nan for c in CHANNELS],
            "marginal ROAS": mroas.mean(axis=0),
            "true marginal ROAS": [truth["marginal_roas"][c] if has_truth else np.nan for c in CHANNELS],
        }).round(2)

    def decomposition_fig(idata, title):
        contrib = contribution_draws(idata).mean(axis=0)
        baseline = weekly.pipeline.to_numpy() - contrib.sum(axis=1)
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.stackplot(weekly.week, baseline, *[contrib[:, i] for i in range(len(CHANNELS))],
                     colors=["#e4e7ec"] + [CHANNEL_COLORS[c] for c in CHANNELS], labels=["baseline + noise"] + CHANNELS)
        ax.set_ylabel("Pipeline, $k per week")
        ax.set_title(title, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper left")
        fig.tight_layout()
        return fig

    naive_roas_table = roas_table(idata_naive)
    mo.vstack([decomposition_fig(idata_naive, "Model 1: posterior mean contribution by channel"), naive_roas_table])
    return decomposition_fig, naive_roas_table, roas_table


@app.cell
def _(has_truth, mo, naive_roas_table):
    mo.callout(mo.md(
        f"**Paid search is over-credited.** Model 1 puts its ROAS at {naive_roas_table.loc[0, 'ROAS']:.1f} "
        f"(89% interval {naive_roas_table.loc[0, 'ROAS 89% lower']:.1f} to {naive_roas_table.loc[0, 'ROAS 89% upper']:.1f})"
        + (f"; the truth is {naive_roas_table.loc[0, 'true ROAS']:.1f}, "
           + ("outside the interval. " if not naive_roas_table.loc[0, 'ROAS 89% lower'] <= naive_roas_table.loc[0, 'true ROAS'] <= naive_roas_table.loc[0, 'ROAS 89% upper'] else "at the edge of the interval. ")
           if has_truth else ". ")
        + "The diagnostics passed and the posterior predictive check passed. Neither can see the problem, because the model "
          "predicts pipeline well: demand moves search spend, so search spend is a fine predictor of demand-driven pipeline. "
          "Prediction is rung 1. The DAG in section 2 said this would happen, and it is the only thing that did."), kind="danger")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Fix one: a demand control the DAG justifies

    Adding a control because it "improves fit" is how colliders and mediators get into models. The
    question to ask of `category_index` is where it sits in the DAG.

    - It is caused by `demand` and by nothing in marketing's control (it measures category interest
      across all vendors). So it is neither a mediator of spend nor a collider.
    - It is a noisy child of the confounder. Conditioning on it removes the part of the confounding it
      measures.

    If the index were Northwind's **own** branded search volume, the answer would change: social and
    event spend raise branded search, so it would be a mediator and controlling for it would strip
    credit from those channels. Same kind of column, different arrow, opposite advice.
    """)
    return


@app.cell
def _(build_mmm, ck, sample_mmm):
    mmm_proxy = build_mmm(use_proxy=True)
    idata_proxy = sample_mmm(mmm_proxy)
    ck.check.diagnostics(idata_proxy)
    return idata_proxy, mmm_proxy


@app.cell
def _(has_truth, idata_proxy, mmm_ppc, mmm_proxy, mo, roas_table):
    proxy_ppc_fig, proxy_ppc_cover, proxy_resid_ac = mmm_ppc(mmm_proxy, idata_proxy, "Model 2 (demand proxy): posterior predictive", seed=2)
    proxy_roas_table = roas_table(idata_proxy)
    mo.vstack([
        proxy_ppc_fig,
        mo.md(f"{proxy_ppc_cover:.0%} of weeks inside the 89% band; residual lag-1 autocorrelation {proxy_resid_ac:.2f}."),
        proxy_roas_table,
        mo.md(f"Search ROAS falls to {proxy_roas_table.loc[0, 'ROAS']:.1f} "
              f"({proxy_roas_table.loc[0, 'ROAS 89% lower']:.1f} to {proxy_roas_table.loc[0, 'ROAS 89% upper']:.1f})"
              + (f"; the truth is {proxy_roas_table.loc[0, 'true ROAS']:.1f}. " if has_truth else ". ")
              + "The estimate moved a long way in the right direction. The identification step said a proxy removes only part "
                "of the confounding, so some upward bias should remain, and nothing in this output says how much. The interval "
                "is also wide: once demand is accounted for, less independent variation in search spend is left to learn from."),
    ])
    return (proxy_roas_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The geo lift test, analysed on its own

    Marketing ran an experiment in the 20 weeks after the modelling window. Twelve sales regions,
    eight weeks of normal operation, then paid search switched off in six randomly chosen regions for
    twelve weeks.

    **Query.** Incremental pipeline per dollar of paid search, at the spend level of the test.
    **Model.** Regions were randomised, so nothing about a region causes its assignment.
    **Identify.** Difference-in-differences: the change in holdout regions minus the change in the
    others. It needs parallel trends, which randomisation gives in expectation and the pre-period lets
    you inspect.

    Regions differ in size, so everything is put on a national-equivalent scale by dividing by the
    region's share of pipeline.
    """)
    return


@app.cell
def _(geo, mo, np, plt):
    geo_scaled = geo.assign(
        pipeline_idx=geo.pipeline / geo.region_share,
        withheld_idx=(geo.spend_search_planned - geo.spend_search) / geo.region_share,
    )

    def geo_picture():
        means = geo_scaled.groupby(["week", "holdout"]).pipeline_idx.mean().unstack()
        test_start = geo_scaled.loc[geo_scaled.period == "test", "week"].min()
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3))
        axes[0].plot(means.index, means[0], color="#101828", label="Search on (6 regions)")
        axes[0].plot(means.index, means[1], color="#2f6fde", label="Search withheld in test (6 regions)")
        axes[0].axvline(test_start, color="#b42318", ls=":")
        axes[0].set_ylabel("Pipeline, national-equivalent $k")
        axes[0].tick_params(axis="x", labelrotation=30, labelsize=7)
        axes[0].legend(frameon=False, fontsize=8)
        gap = means[1] - means[0]
        axes[1].bar(np.arange(len(gap)), gap, color=np.where(gap.index >= test_start, "#2f6fde", "#98a2b3"))
        axes[1].axhline(0, color="#101828", lw=0.8)
        axes[1].set_xlabel("Week of experiment (grey: pre-period)")
        axes[1].set_ylabel("Holdout minus control")
        fig.tight_layout()
        pre_gap = gap[gap.index < test_start]
        return fig, float(pre_gap.mean()), float(pre_gap.std(ddof=1) / np.sqrt(len(pre_gap)))

    geo_fig, geo_pre_gap, geo_pre_gap_se = geo_picture()
    mo.vstack([geo_fig, mo.md(
        f"Pre-period gap between the groups: {geo_pre_gap:+.0f} ± {geo_pre_gap_se:.0f} (mean ± se over 8 weeks). "
        "A level difference is absorbed by region effects. What DiD needs is that the gap would have stayed put.")])
    return (geo_scaled,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The model is a two-way layout with the withheld spend as the treatment dose:

    $$y_{rt} = a_r + g_t - \rho \cdot \text{withheld}_{rt} + \varepsilon_{rt}$$

    $a_r$ is a region level, $g_t$ a week effect shared by all regions (national demand, season and
    the other channels all live there), and $\rho$ is the incremental ROAS. Week effects are
    hierarchical and non-centered. The prior on $\rho$ is Normal(2, 3): a ROAS between about −3 and 7,
    so the experiment is allowed to say that search does nothing or does harm.
    """)
    return


@app.cell
def _(geo_scaled, mo, np, pd, plt, pm):
    def build_did():
        regions, region_idx = np.unique(geo_scaled.region, return_inverse=True)
        weeks, week_idx = np.unique(geo_scaled.week, return_inverse=True)
        scale = float(geo_scaled.pipeline_idx.mean())
        y = geo_scaled.pipeline_idx.to_numpy() / scale
        withheld = geo_scaled.withheld_idx.to_numpy() / scale
        with pm.Model(coords={"region": regions, "week": [str(pd.Timestamp(w).date()) for w in weeks]}) as model:
            region_level = pm.Normal("region_level", 1.0, 0.3, dims="region")
            sd_week = pm.HalfNormal("sd_week", 0.2)
            z_week = pm.ZeroSumNormal("z_week", 1, dims="week")
            roas = pm.Normal("roas", 2.0, 3.0)
            sigma = pm.HalfNormal("sigma", 0.2)
            mu = region_level[region_idx] + sd_week * z_week[week_idx] - roas * withheld
            pm.Normal("pipeline_idx", mu, sigma, observed=y)
        return model, scale

    did_model, did_scale = build_did()

    def did_prior_check():
        with did_model:
            prior = pm.sample_prior_predictive(draws=500, random_seed=10)
        sims = prior["prior_predictive"]["pipeline_idx"].values.reshape(500, -1) * did_scale
        fig, ax = plt.subplots(figsize=(6.5, 2.3))
        ax.hist(sims.mean(axis=1), bins=40, color="#98a2b3")
        ax.axvline(geo_scaled.pipeline_idx.mean(), color="#b42318")
        ax.set_xlabel("Prior predictive mean pipeline index (red: observed)")
        ax.set_yticks([])
        fig.tight_layout()
        return fig, np.quantile(sims, [0.005, 0.995])

    did_prior_fig, did_prior_range = did_prior_check()
    mo.vstack([did_prior_fig, mo.md(
        f"Prior predictive region-weeks range from {did_prior_range[0]:.0f} to {did_prior_range[1]:.0f} (99% interval); "
        f"the data runs from {geo_scaled.pipeline_idx.min():.0f} to {geo_scaled.pipeline_idx.max():.0f}. Wide enough, and on the right scale.")])
    return (did_model,)


@app.cell
def _(ck, did_model, pm):
    with did_model:
        idata_did = pm.sample(draws=1000, tune=1000, chains=4, target_accept=0.9, random_seed=10, progressbar=False)
    ck.check.diagnostics(idata_did)
    return (idata_did,)


@app.cell
def _(did_model, geo_scaled, geo_truth, has_geo_truth, idata_did, mo, np, plt, pm):
    def did_results():
        with did_model:
            ppc = pm.sample_posterior_predictive(idata_did, progressbar=False, random_seed=3)
        rep = ppc["posterior_predictive"]["pipeline_idx"].values.reshape(-1, len(geo_scaled))
        cell = ((geo_scaled.holdout == 1) & (geo_scaled.period == "test")).to_numpy()
        obs = geo_scaled.pipeline_idx.to_numpy() / geo_scaled.pipeline_idx.mean()
        gap_rep = rep[:, cell].mean(axis=1) - rep[:, ~cell].mean(axis=1)
        gap_obs = obs[cell].mean() - obs[~cell].mean()
        rho = idata_did["posterior"]["roas"].values.ravel()
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
        axes[0].hist(gap_rep, bins=40, color="#2f6fde", alpha=0.6)
        axes[0].axvline(gap_obs, color="#101828")
        axes[0].set_xlabel("Posterior predictive: mean of holdout×test cells minus the rest\n(line: observed)")
        axes[0].set_yticks([])
        axes[1].hist(rho, bins=50, color="#2f6fde")
        if has_geo_truth:
            axes[1].axvline(geo_truth["incremental_roas"], color="#b42318", ls="--", label="true incremental ROAS in the test")
            axes[1].legend(frameon=False, fontsize=8)
        axes[1].set_xlabel("Incremental ROAS of paid search (posterior)")
        axes[1].set_yticks([])
        fig.tight_layout()
        return fig, rho

    did_fig, did_roas = did_results()
    lift_mean, lift_sd = float(did_roas.mean()), float(did_roas.std())
    mo.vstack([did_fig, mo.md(
        f"The experiment says paid search returns about **{lift_mean:.1f} dollars of pipeline per dollar**, with a posterior sd of {lift_sd:.1f}."),
        mo.hstack([
        mo.stat(f"{lift_mean:.2f}", label="Experimental ROAS of paid search", caption=f"89%: {np.quantile(did_roas, 0.055):.2f} to {np.quantile(did_roas, 0.945):.2f}"),
        mo.stat(f"{(did_roas > 0).mean():.0%}", label="P(search creates any pipeline)"),
        mo.stat(f"{geo_truth['incremental_roas']:.2f}" if has_geo_truth else "unknown", label="True ROAS in the test", caption="simulator"),
    ], justify="start", gap=2)])
    return did_roas, lift_mean, lift_sd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The experiment used no DAG beyond "regions were randomised", so the demand confounding that broke
    Model 1 cannot touch it. Its estimate is far below Model 1's. It also speaks about one channel only,
    at the spend level of twelve particular weeks. That is the usual trade: the
    experiment is unbiased and narrow, the MMM is broad and biased.

    Two cautions about reading it. Switching search off completely measures **average** ROAS at that
    spend level, and the budget question needs marginal ROAS, which is lower. And search has little
    carry-over; for a channel like events, the first weeks of a holdout still enjoy past spend, so a
    short test understates the effect.

    ## 7. Fix two: calibrate the MMM with the experiment

    The experiment's result enters the MMM as one more piece of data. The MMM implies a search ROAS at
    any spend level $s$: $\text{ROAS}(s) = \beta\, f(s; \kappa) \cdot \bar{y} / s$. At the test's spend
    level that implied value should agree with the experiment, up to the experiment's uncertainty:

    $$\hat\rho_{\text{exp}} \sim \text{Normal}\big(\text{ROAS}_{\text{model}}(s_{\text{test}}),\ \text{se}_{\text{exp}}\big)$$

    This is an extra likelihood term. It is the same thing as an informative prior on a function of
    $\beta$ and $\kappa$, and writing it as a likelihood avoids having to invent a prior for each
    parameter that happens to imply the right ROAS. The experiment came after the modelling window,
    so it is independent evidence and using it this way does not count any data twice.
    """)
    return


@app.cell
def _(build_mmm, ck, lift_mean, lift_sd, lift_test_spend, mo, sample_mmm):
    lift_evidence = (lift_mean, lift_sd, lift_test_spend)
    mmm_lift = build_mmm(use_proxy=False, lift=lift_evidence)
    idata_lift = sample_mmm(mmm_lift)
    mmm_final = build_mmm(use_proxy=True, lift=lift_evidence)
    idata_final = sample_mmm(mmm_final)
    mo.vstack([mo.md("**Model 3** (lift test, no proxy)"), ck.check.diagnostics(idata_lift),
               mo.md("**Model 4** (proxy and lift test)"), ck.check.diagnostics(idata_final)])
    return idata_final, idata_lift, mmm_final


@app.cell
def _(CHANNELS, has_truth, idata_final, idata_lift, idata_naive, idata_proxy, mmm_final, mmm_ppc, mo, np, plt, roas_draws, truth):
    model_roas = {
        "1 · no demand control": roas_draws(idata_naive),
        "2 · demand proxy": roas_draws(idata_proxy),
        "3 · lift-test calibration": roas_draws(idata_lift),
        "4 · proxy + lift test": roas_draws(idata_final),
    }

    def roas_forest():
        fig, axes = plt.subplots(1, len(CHANNELS), figsize=(11, 2.8), sharey=True)
        colors = ["#b42318", "#d9822b", "#2f6fde", "#101828"]
        for i, (ax, channel) in enumerate(zip(axes, CHANNELS)):
            for j, (name, draws) in enumerate(model_roas.items()):
                lo, hi = np.quantile(draws[:, i], [0.055, 0.945])
                ax.plot([lo, hi], [j, j], color=colors[j], lw=3, alpha=0.6)
                ax.plot(draws[:, i].mean(), j, "o", color=colors[j])
            if has_truth:
                ax.axvline(truth["roas"][channel], color="#101828", ls="--", lw=1)
            ax.set_title(channel, fontsize=10)
            ax.set_xlabel("ROAS")
        axes[0].set_yticks(range(len(model_roas)), list(model_roas))
        axes[0].invert_yaxis()
        fig.tight_layout()
        return fig

    final_ppc_fig, final_ppc_cover, final_resid_ac = mmm_ppc(mmm_final, idata_final, "Model 4 (proxy + lift test): posterior predictive", seed=4)
    mo.vstack([roas_forest(),
               mo.md("Posterior mean and 89% interval of each channel's ROAS under the four models" + (" (dashed: truth)." if has_truth else ".")),
               final_ppc_fig,
               mo.md(f"Model 4: {final_ppc_cover:.0%} of weeks inside the 89% band; residual lag-1 autocorrelation {final_resid_ac:.2f}.")])
    return (model_roas,)


@app.cell
def _(idata_final, mo, roas_table):
    final_roas_table = roas_table(idata_final)
    mo.vstack([mo.md("**Model 4, the one we carry forward:**"), final_roas_table])
    return (final_roas_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the forest plot row by row.

    - **Search.** Model 1 is confidently wrong. The proxy moves it most of the way and leaves it
      uncertain. The lift test pins it down, with or without the proxy. One experiment of twelve weeks
      did more for this number than three years of observational data.
    - **Events** has the lowest ROAS in every model and the tightest interval of the three channels
      the experiment did not touch. Its spend is lumpy and set by the conference calendar, so it has
      variation that nothing else explains. The season terms matter here: events cluster in spring and
      autumn, and pipeline has a seasonal shape of its own.
    - **Social and webinars** have wide intervals in every model, and no model fixes that. The
      experiment was about search and says nothing about them. The next section shows why the time
      series cannot say much either.
    - Calibration does not repair the whole model. Model 3 has the right search ROAS and still has no
      demand term, so demand-driven variation has to go somewhere. Model 4 has both.

    ## 8. What an MMM cannot identify

    Section 2 dealt with causal identification: bias that more weeks of the same data would not
    remove. This section is about a second, statistical kind: parameters the data constrains only in
    combination. The posterior tells you about these if you look at its joint shape.
    """)
    return


@app.cell
def _(CHANNELS, CHANNEL_COLORS, az, contribution_draws, idata_final, mo, np, plt, weekly):
    def ridge_figure():
        contrib = contribution_draws(idata_final).sum(axis=1) / weekly.pipeline.sum()          # share, (draw, channel)
        i_soc, i_web = CHANNELS.index("social"), CHANNELS.index("webinars")
        draws = az.extract(idata_final, num_samples=1000, random_seed=0)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
        axes[0].scatter(contrib[:, i_soc], contrib[:, i_web], s=4, alpha=0.3, color="#667085")
        axes[0].set_xlabel("social: share of pipeline")
        axes[0].set_ylabel("webinars: share of pipeline")
        axes[0].set_title("Collinear channels", fontsize=10, loc="left")
        ch = "search"
        k = CHANNELS.index(ch)
        axes[1].scatter(draws["kappa"].values[k], draws["ceiling"].values[k], s=4, alpha=0.3, color=CHANNEL_COLORS[ch])
        axes[1].set_xlabel("κ (half-saturation)")
        axes[1].set_ylabel("β (ceiling)")
        axes[1].set_title(f"{ch}: ceiling vs half-saturation", fontsize=10, loc="left")
        axes[2].scatter(draws["kappa"].values[k], draws["b_mean_spend"].values[k], s=4, alpha=0.3, color=CHANNEL_COLORS[ch])
        axes[2].set_xlabel("κ (half-saturation)")
        axes[2].set_ylabel("b (contribution at mean spend)")
        axes[2].set_title(f"{ch}: the sampled parameterisation", fontsize=10, loc="left")
        fig.tight_layout()
        total = contrib[:, i_soc] + contrib[:, i_web]
        spend_corr = float(np.corrcoef(weekly.spend_social, weekly.spend_webinars)[0, 1])
        return fig, {
            "spend_corr": spend_corr, "post_corr": float(np.corrcoef(contrib[:, i_soc], contrib[:, i_web])[0, 1]),
            "cv_social": float(contrib[:, i_soc].std() / contrib[:, i_soc].mean()), "cv_web": float(contrib[:, i_web].std() / contrib[:, i_web].mean()),
            "cv_total": float(total.std() / total.mean()),
            "ridge_corr": float(np.corrcoef(np.log(draws["kappa"].values[k]), np.log(draws["ceiling"].values[k]))[0, 1]),
            "b_corr": float(np.corrcoef(np.log(draws["kappa"].values[k]), np.log(draws["b_mean_spend"].values[k]))[0, 1]),
        }

    ridge_fig, ridge_stats = ridge_figure()
    mo.vstack([ridge_fig, mo.md(f"""
    - **Collinear channels.** Social and webinar spend are correlated at {ridge_stats['spend_corr']:.2f} because one budget
      plan sets both. Their posterior contributions are correlated at {ridge_stats['post_corr']:.2f}: the model can give
      credit to either. The coefficient of variation is {ridge_stats['cv_social']:.0%} for social, {ridge_stats['cv_web']:.0%}
      for webinars, and {ridge_stats['cv_total']:.0%} for their sum. Report the sum, or break the collinearity by design.
    - **The saturation ridge.** For search, $\\log\\kappa$ and $\\log\\beta$ are correlated at {ridge_stats['ridge_corr']:.2f}.
      Search spend stays in a narrow band, so the data sees one stretch of the curve and many (ceiling, half-saturation)
      pairs pass through it. The sampled parameter $b$ has correlation {ridge_stats['b_corr']:.2f} with $\\kappa$, which
      is why the sampler copes. The reparameterisation fixed the geometry. It did not create information: "where does
      search saturate?" is still mostly answered by the prior.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The third problem is the trade-off between adstock and saturation, and it depends on how much
    spend varies. The simulation below generates one channel with $\alpha = 0.5$ and $\kappa = 1$,
    then profiles the likelihood over a grid of $(\alpha, \kappa)$. The shaded region is every pair
    the data cannot distinguish from the best fit at roughly the 90% level.
    """)
    return


@app.cell
def _(mo):
    ident_cv = mo.ui.slider(0.05, 1.5, 0.05, value=0.15, label="Week-to-week variation in spend (coefficient of variation)", show_value=True)
    ident_pattern = mo.ui.dropdown(["Steady with noise", "Flights (six-week blocks at different levels)"], value="Steady with noise", label="Spend pattern")
    ident_noise = mo.ui.slider(0.02, 0.3, 0.02, value=0.1, label="Noise sd (share of channel ceiling)", show_value=True)
    mo.hstack([ident_cv, ident_pattern, ident_noise], justify="start", gap=2)
    return ident_cv, ident_noise, ident_pattern


@app.cell
def _(geometric_adstock, ident_cv, ident_noise, ident_pattern, mo, np, plt, saturate):
    def profile_surface(cv, pattern, noise_sd, n=156, seed=0):
        rng = np.random.default_rng(seed)
        if pattern.startswith("Flights"):
            levels = np.clip(1 + cv * rng.uniform(-1.7, 1.7, size=n // 6 + 1), 0.0, None)   # same sd as the steady pattern
            spend = levels[np.arange(n) // 6] * rng.lognormal(0, 0.05, n)
        else:
            spend = np.clip(1 + cv * rng.normal(size=n), 0.02, None)
        spend = spend / spend.mean()
        y = saturate(geometric_adstock(spend, 0.5), 1.0) + rng.normal(0, noise_sd, n)
        alphas, kappas = np.linspace(0.0, 0.9, 19), np.exp(np.linspace(np.log(0.125), np.log(8), 25))
        sse = np.empty((len(kappas), len(alphas)))
        for j, a in enumerate(alphas):
            ad = geometric_adstock(spend, a)
            for i, k in enumerate(kappas):
                design_matrix = np.c_[np.ones(n), saturate(ad, k)]
                resid = y - design_matrix @ np.linalg.lstsq(design_matrix, y, rcond=None)[0]
                sse[i, j] = resid @ resid
        deviance = (sse - sse.min()) / noise_sd**2
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.contourf(alphas, kappas, deviance, levels=[0, 4.6], colors=["#cfe3ff"])
        ax.contour(alphas, kappas, deviance, levels=[1, 4.6, 12, 30], colors="#667085", linewidths=0.7)
        ax.plot(0.5, 1.0, "x", color="#b42318", ms=9, mew=2)
        ax.set_yscale("log")
        ax.set_xlabel("Adstock decay α")
        ax.set_ylabel("Half-saturation κ")
        fig.tight_layout()
        inside = deviance <= 4.6
        a_in, k_in = alphas[inside.any(axis=0)], kappas[inside.any(axis=1)]
        return mo.vstack([fig, mo.md(
            f"Compatible with the data: α from **{a_in.min():.2f} to {a_in.max():.2f}**, κ from **{k_in.min():.2f} to {k_in.max():.1f}** "
            f"(truth: 0.5 and 1.0; grid limits are 0 to 0.9 and 0.13 to 8). "
            f"{inside.mean():.0%} of the grid is in the shaded region.")])

    profile_surface(ident_cv.value, ident_pattern.value, ident_noise.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With steady spend and 15% variation the shaded region covers most of the grid: almost any
    carry-over and any saturation point fit about as well, because every one of them turns a flat
    input into a flat output. Raise the variation to 1.0 and the region shrinks to about a tenth of the
    grid. Then switch to flights: the same amount of variation, arranged in six-week blocks at
    different levels, closes the region around the truth. The weeks after a level change show the
    decay directly, and the levels themselves trace the curve.

    The practical reading: **spend variation is the experiment an MMM runs on.** A channel whose
    budget has been flat for three years has not been measured, however long the series. Planned
    pulsing and geo tests create the variation. More sophisticated priors do not.

    ## 9. The budget decision

    The CMO's question is about next year's mix. A reallocation is an intervention on spend, and the
    posterior turns it into a distribution of outcomes. The what-if below scales each channel's whole
    three-year spend history up or down and recomputes pipeline draw by draw, so the answer carries the
    parameter uncertainty and the correlations between channels.
    """)
    return


@app.cell
def _(CHANNELS, mo):
    budget_from = mo.ui.dropdown(CHANNELS, value="events", label="Take budget from")
    budget_to = mo.ui.dropdown(CHANNELS, value="search", label="Give it to")
    budget_pct = mo.ui.slider(0, 60, 5, value=20, label="Share of the source channel's budget to move (%)", show_value=True)
    mo.hstack([budget_from, budget_to, budget_pct], justify="start", gap=2)
    return budget_from, budget_pct, budget_to


@app.cell
def _(CHANNELS, contribution_draws, idata_final, np, spend_totals):
    baseline_contribution = contribution_draws(idata_final).sum(axis=(1, 2))

    def shift_multipliers(source, target, share):
        """Spend multipliers that move `share` of the source channel's budget to the target, total unchanged."""
        mult = np.ones(len(CHANNELS))
        i, j = CHANNELS.index(source), CHANNELS.index(target)
        if i != j:
            mult[i] = 1 - share
            mult[j] = 1 + share * spend_totals[i] / spend_totals[j]
        return mult

    def reallocation_gain_draws(multipliers):
        """Posterior draws of the change in total pipeline ($k over the window) under new spend multipliers."""
        return contribution_draws(idata_final, multipliers=multipliers).sum(axis=(1, 2)) - baseline_contribution
    return reallocation_gain_draws, shift_multipliers


@app.cell
def _(CHANNELS, CHANNEL_COLORS, az, budget_from, budget_pct, budget_to, design, geometric_adstock, has_truth, idata_final, mk, mo, np,
      plt, reallocation_gain_draws, shift_multipliers, weekly):
    def budget_view(source, target, share):
        mult = shift_multipliers(source, target, share)
        gain = reallocation_gain_draws(mult)
        true_gain = mk.reallocation_gain(weekly, dict(zip(CHANNELS, mult))) if has_truth else None
        draws = az.extract(idata_final, num_samples=600, random_seed=1)
        fig, axes = plt.subplots(1, len(CHANNELS) + 1, figsize=(12.5, 2.9))
        beyond = {}
        for i, channel in enumerate(CHANNELS):
            ax = axes[i]
            alpha_mean = float(draws["alpha"].values[i].mean())
            seen = geometric_adstock(design["spend"][:, i], alpha_mean)
            grid = np.linspace(0, max(seen.max() * max(mult[i], 1.0), seen.max()) * 1.1, 80)
            x = grid / design["spend_mean"][i]
            curves = draws["ceiling"].values[i][:, None] * x[None, :] / (x[None, :] + draws["kappa"].values[i][:, None]) * design["y_mean"]
            lo, hi = np.quantile(curves, [0.055, 0.945], axis=0)
            ax.fill_between(grid, lo, hi, color=CHANNEL_COLORS[channel], alpha=0.3)
            ax.plot(grid, curves.mean(axis=0), color=CHANNEL_COLORS[channel])
            ax.axvspan(seen.max(), grid.max(), color="#f2f4f7", zorder=0)
            ax.axvline(seen.mean(), color="#101828", lw=1)
            ax.axvline(seen.mean() * mult[i], color="#b42318", lw=1, ls="--")
            ax.set_title(channel, fontsize=9)
            ax.set_xlabel("Adstocked spend, $k/wk")
            beyond[channel] = float(np.mean(seen * mult[i] > seen.max()))
        axes[0].set_ylabel("Pipeline, $k/wk")
        axes[-1].hist(gain / 1000, bins=40, color="#2f6fde")
        axes[-1].axvline(0, color="#101828", lw=1)
        if true_gain is not None:
            axes[-1].axvline(true_gain / 1000, color="#b42318", ls="--")
        axes[-1].set_title("Gain in pipeline, $M", fontsize=9)
        axes[-1].set_yticks([])
        fig.tight_layout()
        moved = share * weekly[f"spend_{source}"].sum()
        warn = [f"{c}: {v:.0%} of weeks" for c, v in beyond.items() if v > 0.02]
        note = ("**Extrapolation.** The new plan puts adstocked spend above anything observed for " + "; ".join(warn) +
                ". The curve there is the saturation formula and the prior, with no data behind it (grey zone)."
                if warn else "The new plan stays inside the range of spend the model has seen.")
        return mo.vstack([
            mo.hstack([mo.stat(f"${moved:,.0f}k", label=f"Moved from {source} to {target}", caption="over the three-year window"),
                       mo.stat(f"${gain.mean():+,.0f}k", label="Expected change in pipeline",
                               caption=f"89%: {np.quantile(gain, 0.055):+,.0f} to {np.quantile(gain, 0.945):+,.0f}"),
                       mo.stat(f"{(gain > 0).mean():.0%}", label="P(new mix beats old)"),
                       mo.stat(f"${true_gain:+,.0f}k" if true_gain is not None else "unknown", label="True change", caption="simulator")],
                      justify="start", gap=1.5),
            fig,
            mo.md("Solid line: current mean spend. Dashed red: mean spend under the new plan. Band: 89% posterior of the response curve."),
            mo.callout(mo.md(note), kind="warn" if warn else "success")])

    budget_view(budget_from.value, budget_to.value, budget_pct.value / 100)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Try these and read all four numbers each time.

    - **Events → search, 20%.** The model is close to sure this helps: events has the lowest marginal
      ROAS and search one of the highest. In the simulated truth the move does help, by about half of the
      model's expected gain, and the truth is inside the interval.
    - **Raise it to 40%, then 60%.** The model's expected gain keeps growing. The extrapolation warning,
      already showing at 20%, now matters much more: the plan puts search spend far above most of what
      three years of data contain. In the simulated truth
      the gain stops growing after 20% and is almost gone at 60%, because search saturates sooner than
      the posterior mean curve says. Section 8 showed that the data barely constrains where search
      saturates. An MMM is fit on the mixes that were tried. Its answer about a mix far from those is
      an assumption about functional form.
    - **Social ↔ webinars.** The interval is wide in both directions. Section 8 already said the
      model cannot separate them, so it cannot rank them.
    - Under Model 1 the same sliders would say to pour far more money into search, with more
      confidence. Every reallocation inherits the identification of the ROAS behind it.

    The decision rule this supports is small steps: move 10 to 20% toward the channel with the higher
    marginal ROAS, inside the range where the model has data, and make the move itself informative. Stagger it across
    regions and you have the next lift test.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Exercises

    ### Exercise 1 · Adstock by hand
    Apply the geometric adstock with $\alpha = 0.6$ and the notebook's eight-week window to
    `weekly.spend_events`. Store the **largest** adstocked value. Then compare it with the largest
    raw weekly spend and say what the ratio means for a channel bought in bursts.
    """)
    return


@app.cell
def _():
    # TODO: the maximum of the adstocked events series, in $k
    ex1_adstock_peak = None
    return (ex1_adstock_peak,)


@app.cell(hide_code=True)
def _(ck, ex1_adstock_peak, geometric_adstock, mo, weekly):
    mo.vstack([
        ck.check.number(ex1_adstock_peak, float(geometric_adstock(weekly.spend_events.to_numpy(), 0.6).max()), tol=0.5, label="Exercise 1:", fmt=".1f"),
        ck.check.hint("`geometric_adstock(weekly.spend_events.to_numpy(), 0.6)` returns the whole series. Or write the loop yourself: "
                      "weights `0.6 ** np.arange(8)`, normalised."),
        ck.check.solution("""
    adstocked_events = geometric_adstock(weekly.spend_events.to_numpy(), 0.6)
    ex1_adstock_peak = adstocked_events.max()
    ex1_adstock_peak / weekly.spend_events.max()      # well below 1
    """, notes="A conference week's spend is spread over the following two months, so the peak of the adstocked series is "
               "under half of the peak spend. That is why a bursty channel saturates less than its biggest invoice suggests, "
               "and why its effect is easy to miss in a same-week regression."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Would their own search volume be a good control?
    A colleague proposes replacing `category_index` with Northwind's **own branded search volume**,
    since it tracks demand more closely. Assume social and event spend raise branded search volume,
    and branded searchers create pipeline. Add the node `branded_search` to the DAG with edges from
    `demand`, `spend_social` and `spend_events` and into `pipeline`. Is
    `["spend_search", "spend_webinars", "spend_events", "launch", "season", "demand", "branded_search"]`
    a valid backdoor set for the effect of `spend_social` on `pipeline`? Answer `True` or `False`.
    (`demand` is included so that the only question is what `branded_search` does.)
    """)
    return


@app.cell
def _():
    # TODO: True or False
    ex2_branded_search_valid = None
    return (ex2_branded_search_valid,)


@app.cell(hide_code=True)
def _(ck, ex2_branded_search_valid, mo):
    mo.vstack([
        ck.check.choice(ex2_branded_search_valid, False, label="Exercise 2:",
                        why="`branded_search` is a descendant of `spend_social` and sits on a causal path to pipeline. It is a mediator. "
                            "Controlling for it removes the part of social's effect that works by making people search for Northwind."),
        ck.check.hint("Build the new edge list: `mk.MMM_DAG + [('demand', 'branded_search'), ...]`, then call `ck.dags.is_valid_backdoor_set`."),
        ck.check.solution("""
    dag2 = mk.MMM_DAG + [("demand", "branded_search"), ("spend_social", "branded_search"),
                         ("spend_events", "branded_search"), ("branded_search", "pipeline")]
    adjust = ["spend_search", "spend_webinars", "spend_events", "launch", "season", "demand"]
    ck.dags.is_valid_backdoor_set(dag2, "spend_social", "pipeline", adjust)                         # True
    ex2_branded_search_valid = ck.dags.is_valid_backdoor_set(dag2, "spend_social", "pipeline", adjust + ["branded_search"])   # False
    """, notes="This is the most common way an MMM under-credits upper-funnel channels: a 'demand control' that the upper funnel "
               "itself moves. A control for demand has to be something marketing cannot influence. Category-level or "
               "competitor-inclusive indices qualify; your own brand metrics do not."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · The lift test as a two-by-two
    Estimate the incremental ROAS of paid search from `geo_scaled` without a model. Compute the
    difference-in-differences of mean `pipeline_idx` (holdout vs not, test vs pre), and divide the
    pipeline lost by the mean `withheld_idx` in the holdout × test cell.
    """)
    return


@app.cell
def _():
    # TODO: incremental ROAS from the 2x2 difference-in-differences
    ex3_did_roas = None
    return (ex3_did_roas,)


@app.cell(hide_code=True)
def _(ck, ex3_did_roas, geo_truth, has_geo_truth, lift_mean, mo):
    mo.vstack([
        ck.check.number(ex3_did_roas, geo_truth["incremental_roas"] if has_geo_truth else None, tol=1.0, label="Exercise 3:", fmt=".2f"),
        mo.md(f"The Bayesian DiD in section 6 gave {lift_mean:.2f}.") if ex3_did_roas is not None else mo.md(""),
        ck.check.hint("`geo_scaled.groupby(['holdout', 'period']).pipeline_idx.mean().unstack()` gives the four cell means. "
                      "The effect on pipeline is negative; ROAS is its size divided by the spend withheld."),
        ck.check.solution("""
    cells = geo_scaled.groupby(["holdout", "period"]).pipeline_idx.mean().unstack()
    did = (cells.loc[1, "test"] - cells.loc[1, "pre"]) - (cells.loc[0, "test"] - cells.loc[0, "pre"])
    withheld = geo_scaled.loc[(geo_scaled.holdout == 1) & (geo_scaled.period == "test"), "withheld_idx"].mean()
    ex3_did_roas = -did / withheld
    """, notes="The two-by-two and the model agree closely, as they should with a balanced design. The model adds an interval, "
               "and it uses the week-by-week dose, which matters when the withheld spend varies over the test. The tolerance on "
               "this check is one whole ROAS point, because that is roughly the experiment's standard error."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · Report search ROAS from the calibrated model
    `model_roas["4 · proxy + lift test"]` holds ROAS draws, one column per channel in the order of
    `CHANNELS`. Store the 89% interval for paid search. Then compute the same interval under Model 1
    and note how its width compares.
    """)
    return


@app.cell
def _():
    # TODO: 89% interval for paid-search ROAS under Model 4
    ex4_lower, ex4_upper = None, None
    return ex4_lower, ex4_upper


@app.cell(hide_code=True)
def _(ck, ex4_lower, ex4_upper, has_truth, mo, truth):
    mo.vstack([
        ck.check.interval(ex4_lower, ex4_upper, truth["roas"]["search"] if has_truth else None, label="Exercise 4:", max_width=2.5, fmt=".2f"),
        ck.check.hint("`np.quantile(draws[:, 0], [0.055, 0.945])`. Search is column 0."),
        ck.check.solution("""
    ex4_lower, ex4_upper = np.quantile(model_roas["4 · proxy + lift test"][:, 0], [0.055, 0.945])
    np.quantile(model_roas["1 · no demand control"][:, 0], [0.055, 0.945])      # wider, and in the wrong place
    """, notes="Model 1's interval excludes the truth; Model 4's covers it and is narrower. An interval describes uncertainty "
               "given the model. When the model's DAG is wrong the interval is about the wrong quantity, and no amount of "
               "data moves it to the right one."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · A reallocation as a probability
    Finance proposes cutting webinars by 30% and giving the money to paid social. Use
    `shift_multipliers` and `reallocation_gain_draws` to get the posterior of the change in pipeline,
    and store the probability that the new mix beats the old one. Would you sign off?
    """)
    return


@app.cell
def _():
    # TODO: P(gain > 0) for moving 30% of webinar budget to social
    ex5_prob_better = None
    return (ex5_prob_better,)


@app.cell(hide_code=True)
def _(CHANNELS, ck, ex5_prob_better, has_truth, mk, mo, reallocation_gain_draws, shift_multipliers, weekly):
    def ex5_check():
        mult = shift_multipliers("webinars", "social", 0.30)
        reference = float((reallocation_gain_draws(mult) > 0).mean())
        extra = (f"True change in pipeline for this move: ${mk.reallocation_gain(weekly, dict(zip(CHANNELS, mult))):+,.0f}k."
                 if has_truth else "")
        return mo.vstack([
            ck.check.number(ex5_prob_better, reference, tol=0.02, label="Exercise 5:", fmt=".2f"),
            mo.md(extra) if ex5_prob_better is not None else mo.md(""),
            ck.check.hint("`gain = reallocation_gain_draws(shift_multipliers('webinars', 'social', 0.30))`, then the share of draws above zero."),
            ck.check.solution("""
    gain = reallocation_gain_draws(shift_multipliers("webinars", "social", 0.30))
    ex5_prob_better = (gain > 0).mean()
    gain.mean(), np.quantile(gain, [0.055, 0.945])
    """, notes="The probability is about one in three and the interval runs from a clear loss to a clear gain. The model "
               "cannot separate these two channels (section 8), so it cannot rank them, and the right answer to Finance is "
               "'the data does not support this move or its reverse'. If the decision matters, alternate the two channels "
               "across regions or quarters for six months and refit."),
        ])

    ex5_check()
    return


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The CMO and the CFO disagree about paid search", """
    **CMO:** *"The attribution dashboard says paid search sources 40% of our pipeline, and the agency's mix model
    gives it a ROAS near 7. I want to double the search budget next year."*

    **CFO:** *"We turned search off in six regions for a quarter and barely noticed. I want to cut it to zero."*

    Write the one-page memo that both will read. It should (1) explain in their terms why the dashboard, the
    agency's model and the experiment give three different answers, and which question each one answers,
    (2) give your estimate of search ROAS and marginal ROAS with intervals and say what it rests on, (3) respond
    to both proposals with an expected outcome and a probability, including what the model cannot say about
    doubling, and (4) propose what to do next quarter that would shrink the biggest remaining uncertainty.

    Work in new cells below. Compare with the reference after.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **Three numbers, three questions.** The dashboard counts opportunities that touched a search ad. Many of
    those buyers were already looking for us; the ad was on their route, not the reason for the trip. The
    agency's model asks the right question, what pipeline would be at a different spend, and answers it from
    three years in which search spend rose whenever demand rose. It cannot tell the two apart, so it credits
    search with demand. The experiment asks the same question and removes the problem by design: regions were
    chosen at random, so demand was the same in both groups.

    **Estimate.** Paid search returns about \$2.9 of pipeline per dollar on average (89% interval roughly 2.1
    to 3.8), from a model that includes a category-demand control and is calibrated to the geo test. Without
    the experiment the same model says 4, with an interval from 2 to 6. Without the demand control it says 7.
    The marginal dollar returns less than the average one, about \$1.8, and that number depends on the
    curve's shape more than on data.

    **The CFO's proposal.** "Barely noticed" is a statement about noise. The test's estimate is clearly above
    zero: the probability that search creates pipeline is above 99%. Cutting it to zero would lose pipeline
    worth about three times the saving.

    **The CMO's proposal.** Doubling takes search to spend levels we have never run. The model's answer there
    comes from an assumed saturation curve, and section 8 shows the data barely constrains where search
    saturates. I can say that the first 10 to 20% of extra spend has a marginal return well below the average
    and above what events returns at the margin, so funding it from the events budget is a sound small step.
    I cannot say what the second 50% does, and neither can the agency.

    **Next quarter.** Hold total budget. Raise search by 25% in six randomly chosen regions, funded from
    events, and leave the rest as they are. That measures the marginal return directly, at the margin the decision is about. Run it for
    twelve weeks, analyse it as a difference-in-differences, and feed the result into the model as a second
    calibration point. Separately, stop moving social and webinar budgets together: alternate them by quarter,
    so that next year the model can tell them apart.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - An MMM is a causal model of spend on outcome. Draw its DAG. Spend that follows demand is
      confounded, and neither fit statistics nor MCMC diagnostics will show it.
    - Adstock and saturation are the marketing theory; their parameters are identified by spend
      variation and by little else. Check priors on the scale of contribution share and ROAS.
    - A demand control helps when the DAG says it is a proxy of the confounder, and hurts when
      marketing itself moves it.
    - A lift test is narrow and unbiased. Entered as a likelihood term, it corrects the channel it
      tested. A Bayesian DiD gives the estimate and the standard error that the calibration needs.
    - Budget moves are decisions under uncertainty: report expected gain and the probability of
      improvement, stay near observed spend, and design the move so that it teaches you something.

    **Make it yours.** List your company's channels and, for each, who or what sets the weekly spend.
    Any channel whose spend responds to demand (branded search, retargeting, inbound SDR capacity) is
    confounded in the same way as search here. Which one could you switch off in a few regions for a
    quarter? For the sports side: "pass rate causes winning" has the same structure in reverse. Game
    state drives play selection and the outcome, as demand drives spend and pipeline.

    **Next:** Module 11 climbs to rung 3. Counterfactuals for a single account or a single play:
    what would have happened to this unit if we had acted differently.
    """)
    return


if __name__ == "__main__":
    app.run()

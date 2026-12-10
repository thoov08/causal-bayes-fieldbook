import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="02 · The Bayesian workflow, generatively")


@app.cell
def _():
    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import scipy.stats as st

    import coursekit as ck
    return az, ck, mo, np, pd, plt, pm, st


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 2 · The Bayesian workflow, generatively

    **Case:** how good is each NFL quarterback, really? Real play-by-play, 2022 to 2024, scored as
    expected points added (EPA) per dropback.
    **Time:** about 2 hours. **You need:** hierarchical models, MCMC diagnostics, Module 1.

    By the end you can:

    1. Write a model as a generative story first, and only then as PyMC code.
    2. Run the whole loop in the PyMC 6 / ArviZ 1.x stack: prior predictive check, fit, diagnostics,
       posterior predictive check, expansion, LOO comparison.
    3. Tell a likelihood patch (Student-t) from a fix to the story (the variance of a mean depends on $n$).
    4. Read a shrinkage plot and turn a posterior into a statement a coach can use.
    5. Say exactly what a well-fitting predictive model of quarterbacks does **not** tell you about causes.

    You know the pieces already. This module is a fast pass through the whole loop on real data,
    with one habit pushed hard: **write down how the data came to be before you look at it.**
    From Module 4 on, the causal models are this same generative story plus the arrows of a DAG.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m02")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The loop, and where each step lives in the API

    | Step | Question it answers | PyMC 6 / ArviZ 1.x |
    |---|---|---|
    | Generative story | How could this data have been produced? | plain NumPy, before any model |
    | Prior predictive | Do my priors produce data that could exist? | `pm.sample_prior_predictive` → `idata["prior_predictive"]` |
    | Fit | What does the data say, given the story? | `pm.sample` (nutpie is picked automatically) → `xarray.DataTree` |
    | Diagnostics | Did the sampler explore the posterior? | `az.summary`, `idata["sample_stats"]["diverging"]` |
    | Posterior predictive | Can the fitted model reproduce the features I care about? | `pm.sample_posterior_predictive` → `idata["posterior_predictive"]` |
    | Expand and compare | Does one more piece of story predict better? | `az.loo`, `az.compare` (needs `idata["log_likelihood"]`) |

    Two API facts that differ from what you may remember. `pm.sample` returns a `DataTree`, so groups
    are reached with brackets: `idata["posterior"]["tau"]`. And `az.summary` reports an 89% equal-tailed
    interval by default, in columns `eti89_lb` and `eti89_ub`.

    ## 2. The generative story

    Before loading a single play, say how a quarterback's stat line comes to exist:

    1. Each QB $j$ has a true level $\theta_j$, in EPA per dropback. QBs differ: $\theta_j \sim \text{Normal}(\mu, \tau)$.
    2. Each dropback is a noisy draw around $\theta_j$ with a large per-play spread $\sigma$.
       One play can be worth $+7$ or $-7$ points.
    3. A game is $n$ dropbacks. The game's average is what we will model.

    Step 3 has a consequence that needs no data to derive. The mean of $n$ plays has standard deviation
    $\sigma/\sqrt{n}$. A 12-dropback relief appearance is far noisier than a 45-dropback start.
    Hold on to that; it decides Section 5.

    The simulator below is that story in NumPy. Move the sliders and watch how much of a
    leaderboard is noise.
    """)
    return


@app.cell
def _(mo):
    story_tau = mo.ui.slider(0.02, 0.30, 0.01, value=0.10, label="τ: spread of true QB levels (EPA/play)", show_value=True)
    story_dropbacks = mo.ui.slider(50, 2000, 50, value=300, label="Dropbacks per QB", show_value=True)
    story_seed = mo.ui.slider(0, 20, 1, value=0, label="Random seed", show_value=True)
    mo.hstack([story_tau, story_dropbacks, story_seed], justify="start", gap=2)
    return story_dropbacks, story_seed, story_tau


@app.cell
def _(mo, np, plt, story_dropbacks, story_seed, story_tau):
    def simulate_league(tau, n_dropbacks, seed, n_qb=60, mu=0.0, sigma_play=1.37):
        """The generative story: true levels, then noisy plays, then the average we observe."""
        rng = np.random.default_rng(seed)
        true_level = rng.normal(mu, tau, size=n_qb)
        raw_mean = true_level + rng.normal(0, sigma_play / np.sqrt(n_dropbacks), size=n_qb)
        return true_level, raw_mean

    def story_plot():
        true_level, raw_mean = simulate_league(story_tau.value, story_dropbacks.value, story_seed.value)
        signal_share = story_tau.value**2 / (story_tau.value**2 + 1.37**2 / story_dropbacks.value)
        top_raw = np.argsort(raw_mean)[-10:]
        truly_top = np.argsort(true_level)[-10:]
        overlap = len(set(top_raw) & set(truly_top))
        fig, ax = plt.subplots(figsize=(5.2, 4))
        lim = max(0.45, np.abs(raw_mean).max() * 1.1)
        ax.plot([-lim, lim], [-lim, lim], color="#667085", lw=1, ls=":")
        ax.scatter(true_level, raw_mean, s=22, color="#2f6fde", alpha=0.8)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("True level θ (EPA/play)"); ax.set_ylabel("Observed raw mean")
        ax.set_title("60 simulated quarterbacks", fontsize=10, loc="left")
        fig.tight_layout()
        return mo.hstack([
            fig,
            mo.vstack([
                mo.stat(f"{signal_share:.0%}", label="Share of leaderboard variance that is real",
                        caption="τ² / (τ² + σ²/n)"),
                mo.stat(f"{overlap} of 10", label="Raw top-10 who are truly top-10"),
                mo.stat(f"{raw_mean.std():.3f} vs {true_level.std():.3f}", label="SD of raw means vs SD of true levels",
                        caption="Raw leaderboards are always too spread out"),
            ]),
        ], justify="start", gap=2)

    story_plot()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With τ near 0.10 and per-play noise near 1.37 (the values the real data will give us), a QB
    needs close to 190 dropbacks before his own average deserves as much weight as the league
    average. That is five or six full games. The statistic in the first tile is the shrinkage
    weight you will meet again in Section 7.

    ## 3. The data

    `ck.nfl.qb_dropbacks` returns one row per regular-season dropback from nflverse play-by-play.
    This is **real data**. We keep the 2022 to 2024 seasons and QBs with at least 50 dropbacks,
    then aggregate to one row per QB-game: the mean EPA and the number of dropbacks $n$.
    Aggregating keeps sampling to a couple of seconds per model, and it loses nothing for a Normal
    likelihood, since a mean with known $n$ is a sufficient summary.
    """)
    return


@app.cell
def _(ck):
    # Change SEASONS to use other years; uncached seasons download once (about 30 MB each).
    SEASONS = [2022, 2023, 2024]
    dropbacks = ck.nfl.qb_dropbacks(SEASONS, min_dropbacks=50)
    return (dropbacks,)


@app.cell
def _(dropbacks, mo, pd):
    def make_games(plays, min_n=5):
        g = (plays.groupby(["passer_player_id", "passer_player_name", "game_id", "season", "week", "posteam", "defteam"],
                           as_index=False)
             .agg(epa_mean=("epa", "mean"), n=("epa", "size")))
        g = g.rename(columns={"passer_player_name": "qb"})
        return g[g["n"] >= min_n].reset_index(drop=True)

    all_games = make_games(dropbacks, min_n=1)
    games = make_games(dropbacks, min_n=5)
    qb_table = (games.groupby(["passer_player_id", "qb"], as_index=False)
                .apply(lambda d: pd.Series({"dropbacks": d["n"].sum(), "games": len(d),
                                            "raw_mean": (d["epa_mean"] * d["n"]).sum() / d["n"].sum()}),
                       include_groups=False))
    qb_table["dropbacks"] = qb_table["dropbacks"].astype(int)
    qb_table["games"] = qb_table["games"].astype(int)
    mo.vstack([
        mo.hstack([
            mo.stat(f"{len(dropbacks):,}", label="Dropbacks"),
            mo.stat(f"{len(games):,}", label="QB-games with 5+ dropbacks"),
            mo.stat(f"{len(all_games) - len(games)}", label="QB-games dropped (under 5 dropbacks)"),
            mo.stat(f"{qb_table.shape[0]}", label="Quarterbacks"),
        ], justify="start", gap=2),
        games.head(6),
    ])
    return all_games, games, qb_table


@app.cell
def _(dropbacks, games, mo, np, plt, st):
    def data_plot():
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        epa = dropbacks["epa"].to_numpy()
        axes[0].hist(epa, bins=120, color="#2f6fde", density=True)
        grid = np.linspace(-8, 8, 400)
        axes[0].plot(grid, st.norm.pdf(grid, epa.mean(), epa.std()), color="#d9822b", lw=1.5, label="Normal, same mean and SD")
        axes[0].set_xlim(-8, 8); axes[0].set_xlabel("EPA on one dropback"); axes[0].legend(fontsize=7, frameon=False)
        axes[0].set_title(f"Per play: excess kurtosis {st.kurtosis(epa):.1f}", fontsize=10, loc="left")
        axes[1].hist(games["epa_mean"], bins=60, color="#2f6fde")
        axes[1].set_xlabel("Mean EPA per dropback in one game")
        axes[1].set_title(f"Per QB-game: excess kurtosis {st.kurtosis(games['epa_mean']):.1f}", fontsize=10, loc="left")
        axes[2].scatter(games["n"], games["epa_mean"], s=6, alpha=0.35, color="#2f6fde")
        n_grid = np.arange(5, games["n"].max() + 1)
        for sign in (-1, 1):
            axes[2].plot(n_grid, epa.mean() + sign * 2 * epa.std() / np.sqrt(n_grid), color="#d9822b", lw=1.5)
        axes[2].set_xlabel("Dropbacks in the game (n)"); axes[2].set_ylabel("Mean EPA per dropback")
        axes[2].set_title("Spread narrows with n (orange: ±2σ/√n)", fontsize=10, loc="left")
        fig.tight_layout()
        return fig

    mo.vstack([data_plot(), mo.md(
        "A single dropback is far from Normal: a spike just below zero (incompletions), a long right tail "
        "(explosive plays) and rare disasters (pick-sixes). Game means are much better behaved, but still "
        "show more tail than a Normal with one fixed spread. The right panel shows why: the story from "
        "Section 2 predicted the funnel.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Prior predictive check

    The model, written the way the story was told:

    $$
    \begin{aligned}
    \mu &\sim \text{Normal}(0,\ s_\mu) &&\text{league average EPA/play}\\
    \tau &\sim \text{HalfNormal}(s_\tau) &&\text{spread of true QB levels}\\
    \theta_j &= \mu + \tau z_j,\quad z_j \sim \text{Normal}(0, 1) &&\text{non-centered QB level}\\
    \sigma &\sim \text{HalfNormal}(s_\sigma) &&\text{per-play noise}\\
    \bar y_{g} &\sim \text{Normal}\!\left(\theta_{j[g]},\ \sigma/\sqrt{n_g}\right) &&\text{game mean}
    \end{aligned}
    $$

    The scales $s_\mu, s_\tau, s_\sigma$ are yours to choose, and football knowledge constrains them
    before any data does. A season at $+0.30$ EPA/play is an MVP season. A QB at $-0.30$ loses his job.
    A prior that routinely generates QBs at $\pm 1$ is describing a different sport.

    Set the scales and see what league they imply. The grey band is $\pm 0.30$.
    """)
    return


@app.cell
def _(mo):
    prior_mu_sd = mo.ui.slider(0.05, 2.0, 0.05, value=0.20, label="s_μ", show_value=True)
    prior_tau_sd = mo.ui.slider(0.05, 2.0, 0.05, value=0.15, label="s_τ", show_value=True)
    prior_sigma_sd = mo.ui.slider(0.5, 10.0, 0.5, value=1.5, label="s_σ", show_value=True)
    mo.hstack([prior_mu_sd, prior_tau_sd, prior_sigma_sd], justify="start", gap=2)
    return prior_mu_sd, prior_sigma_sd, prior_tau_sd


@app.cell
def _(games, mo, np, plt, prior_mu_sd, prior_sigma_sd, prior_tau_sd):
    def prior_predictive_plot(s_mu, s_tau, s_sigma, n_leagues=400, n_qb=32, seed=1):
        rng = np.random.default_rng(seed)
        mu = rng.normal(0, s_mu, size=n_leagues)
        tau = np.abs(rng.normal(0, s_tau, size=n_leagues))
        sigma = np.abs(rng.normal(0, s_sigma, size=n_leagues))
        theta = mu[:, None] + tau[:, None] * rng.normal(size=(n_leagues, n_qb))
        game_mean = theta + sigma[:, None] / np.sqrt(33) * rng.normal(size=(n_leagues, n_qb))
        outside = (np.abs(theta) > 0.30).mean()
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
        clip = 1.5
        axes[0].hist(np.clip(theta.ravel(), -clip, clip), bins=80, color="#2f6fde")
        axes[0].axvspan(-0.30, 0.30, color="#667085", alpha=0.18)
        axes[0].set_xlabel("True QB level θ implied by the prior (clipped at ±1.5)")
        axes[0].set_title(f"{outside:.0%} of prior QBs are outside ±0.30", fontsize=10, loc="left")
        axes[1].hist(np.clip(game_mean.ravel(), -3, 3), bins=80, color="#2f6fde", density=True, label="Prior predictive")
        axes[1].hist(games["epa_mean"], bins=60, histtype="step", color="#101828", lw=1.3, density=True, label="Observed (peek)")
        axes[1].set_xlabel("Mean EPA/play in a 33-dropback game (clipped at ±3)")
        axes[1].legend(fontsize=7, frameon=False)
        axes[1].set_title("Prior predictive for a game", fontsize=10, loc="left")
        fig.tight_layout()
        return fig, outside

    prior_fig, prior_outside = prior_predictive_plot(prior_mu_sd.value, prior_tau_sd.value, prior_sigma_sd.value)
    mo.vstack([prior_fig, mo.callout(mo.md(
        "Plausible. Most prior quarterbacks live inside the band, and the prior still allows a few outside it."
        if prior_outside < 0.35 else
        "Too wide. This prior expects a league full of quarterbacks better than any MVP season or worse than any benched starter. "
        "With 89 QBs the data would overrule it, but the same prior on a small group would not be overruled."),
        kind="success" if prior_outside < 0.35 else "warn")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Try `s_τ = 1`. The "uninformative" choice says a typical league has quarterbacks a full point
    per play apart, which is about 35 points per game. Weakly informative means the prior rules
    out the impossible and is otherwise relaxed. We keep $s_\mu = 0.2$, $s_\tau = 0.15$, $s_\sigma = 1.5$.

    The comparison with observed data in the right panel is a peek for teaching. In your own work,
    judge the prior predictive against what you knew before the data arrived.

    Now the same thing in PyMC. One builder function covers every model in this module; the
    `likelihood` argument selects the observation model and the flags add pieces of story later.
    """)
    return


@app.cell
def _(games, np, pd, pm):
    qb_idx, qb_ids = pd.factorize(games["passer_player_id"], sort=True)
    qb_names = games.groupby("passer_player_id")["qb"].first().loc[qb_ids].to_numpy()
    def_idx, def_names = pd.factorize(games["defteam"], sort=True)
    offense_idx, offense_names = pd.factorize(games["posteam"] + " " + games["season"].astype(str), sort=True)
    y_game = games["epa_mean"].to_numpy()
    inv_sqrt_n = 1 / np.sqrt(games["n"].to_numpy())

    def build_qb_model(likelihood="story", defense=False, offense=False, centered=False):
        """likelihood: 'constant' (Normal, one sigma), 'student' (Student-t, one sigma),
        'story' (Normal, sigma / sqrt(n)), 'story_student' (Student-t, sigma / sqrt(n))."""
        coords = {"qb": qb_names, "game": np.arange(len(games)), "defense": def_names, "offense": offense_names}
        with pm.Model(coords=coords) as model:
            mu = pm.Normal("mu", 0, 0.2)
            tau = pm.HalfNormal("tau", 0.15)
            if centered:
                theta = pm.Normal("theta", mu, tau, dims="qb")
            else:
                z = pm.Normal("z", 0, 1, dims="qb")
                theta = pm.Deterministic("theta", mu + tau * z, dims="qb")
            location = theta[qb_idx]
            if defense:
                tau_def = pm.HalfNormal("tau_def", 0.1)
                z_def = pm.Normal("z_def", 0, 1, dims="defense")
                defense_effect = pm.Deterministic("defense_effect", tau_def * z_def, dims="defense")
                location = location + defense_effect[def_idx]
            if offense:
                tau_off = pm.HalfNormal("tau_off", 0.1)
                z_off = pm.Normal("z_off", 0, 1, dims="offense")
                offense_effect = pm.Deterministic("offense_effect", tau_off * z_off, dims="offense")
                location = location + offense_effect[offense_idx]
            if likelihood in ("constant", "student"):
                sigma_game = pm.HalfNormal("sigma_game", 0.5)
                scale = sigma_game
            else:
                sigma_play = pm.HalfNormal("sigma_play", 1.5)
                scale = sigma_play * inv_sqrt_n
            if likelihood in ("student", "story_student"):
                nu = pm.Gamma("nu", 2, 0.1)
                pm.StudentT("y", nu=nu, mu=location, sigma=scale, observed=y_game, dims="game")
            else:
                pm.Normal("y", location, scale, observed=y_game, dims="game")
        return model

    def fit_qb_model(model, seed=2, draws=2000):
        """Sample, keep pointwise log-likelihood for LOO, and add posterior predictive draws."""
        with model:
            idata = pm.sample(draws=draws, tune=1000, chains=4, random_seed=seed, progressbar=False,
                              idata_kwargs={"log_likelihood": True})
            idata.update(pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False))
        return idata

    return build_qb_model, fit_qb_model, qb_ids, qb_names, y_game


@app.cell
def _(build_qb_model, mo, np, plt, pm, y_game):
    model_story = build_qb_model("story")
    with model_story:
        prior_story = pm.sample_prior_predictive(draws=500, random_seed=1)

    def prior_story_plot():
        prior_y = prior_story["prior_predictive"]["y"].stack(sample=("chain", "draw")).values
        prior_theta = prior_story["prior"]["theta"].values.ravel()
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3))
        axes[0].hist(prior_theta, bins=80, color="#2f6fde")
        axes[0].axvspan(-0.30, 0.30, color="#667085", alpha=0.18)
        axes[0].set_xlabel("θ from pm.sample_prior_predictive")
        sd_by_draw = prior_y.std(axis=0)
        axes[1].hist(sd_by_draw, bins=60, color="#2f6fde")
        axes[1].axvline(y_game.std(), color="#101828", lw=1.5)
        axes[1].set_xlabel("SD of game means in a simulated dataset (line: observed)")
        fig.tight_layout()
        return fig, float((np.abs(prior_theta) > 0.3).mean()), float((sd_by_draw > y_game.std()).mean())

    prior_story_fig, prior_story_outside, prior_story_sd_tail = prior_story_plot()
    mo.vstack([prior_story_fig, mo.md(
        f"`pm.sample_prior_predictive` agrees with the slider version: {prior_story_outside:.0%} of prior "
        f"quarterbacks fall outside ±0.30. The observed spread of game means sits inside the prior predictive "
        f"distribution ({prior_story_sd_tail:.0%} of simulated datasets are more spread out), so the prior "
        "neither forbids the data nor bets on it.")])
    return (model_story,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three likelihoods, one posterior predictive check

    Suppose you had skipped Section 2 and written the model most people write first: QB effects
    plus Normal noise with a single $\sigma$ for every game. We fit that model, then a Student-t
    version of it, then the model from the story, and ask each the same question: **can you
    reproduce the tails of the data you were fitted to?**

    All three share the priors checked above. Each takes a few seconds. We run 2,000 draws per
    chain because the models are cheap and the extra draws give the effective sample sizes headroom.
    """)
    return


@app.cell
def _(build_qb_model, fit_qb_model, model_story):
    idata_constant = fit_qb_model(build_qb_model("constant"))
    idata_student = fit_qb_model(build_qb_model("student"))
    idata_story = fit_qb_model(model_story)
    return idata_constant, idata_story, idata_student


@app.cell
def _(ck, idata_constant, idata_story, idata_student, mo):
    mo.hstack([
        mo.vstack([mo.md("**Normal, one σ**"), ck.check.diagnostics(idata_constant)]),
        mo.vstack([mo.md("**Student-t, one σ**"), ck.check.diagnostics(idata_student)]),
        mo.vstack([mo.md("**Normal, σ/√n (the story)**"), ck.check.diagnostics(idata_story)]),
    ], justify="start", gap=1)
    return


@app.cell
def _(games, idata_constant, idata_story, idata_student, mo, np, pd, plt, st, y_game):
    def predictive_draws(idata):
        return idata["posterior_predictive"]["y"].stack(sample=("chain", "draw")).values  # (game, sample)

    def ppc_pvalue(idata, statistic):
        """Share of replicated datasets whose statistic is at least the observed one."""
        replicated = statistic(predictive_draws(idata))
        return float((replicated >= statistic(y_game[:, None])[0]).mean()), replicated

    def kurtosis_stat(y):
        return st.kurtosis(y, axis=0)

    small_n = (games["n"] < 20).to_numpy()
    large_n = (games["n"] >= 35).to_numpy()

    def spread_ratio_stat(y):
        return y[small_n].std(axis=0) / y[large_n].std(axis=0)

    ppc_models = {"Normal, one σ": idata_constant, "Student-t, one σ": idata_student, "Normal, σ/√n": idata_story}

    def ppc_plot():
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.2))
        rows = []
        for col, (name, idata) in enumerate(ppc_models.items()):
            p_kurt, rep_kurt = ppc_pvalue(idata, kurtosis_stat)
            p_ratio, rep_ratio = ppc_pvalue(idata, spread_ratio_stat)
            for row, (rep, observed, label) in enumerate([
                    (rep_kurt, kurtosis_stat(y_game[:, None])[0], "Excess kurtosis of game means"),
                    (rep_ratio, spread_ratio_stat(y_game[:, None])[0], "SD(n < 20) / SD(n ≥ 35)")]):
                ax = axes[row, col]
                ax.hist(np.clip(rep, None, np.quantile(rep, 0.995)), bins=50, color="#2f6fde")
                ax.axvline(observed, color="#101828", lw=1.8)
                ax.set_xlabel(label, fontsize=8)
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(name, fontsize=10, loc="left")
            rows.append({"model": name, "p(kurtosis)": p_kurt, "p(spread ratio)": p_ratio})
        fig.tight_layout()
        return fig, pd.DataFrame(rows).round(3)

    ppc_fig, ppc_table = ppc_plot()
    mo.vstack([ppc_fig, mo.md("Histogram: the statistic in 8,000 replicated datasets. Line: the observed value. "
                              "A posterior predictive p-value near 0 or 1 means the model cannot produce what happened."),
               ppc_table])
    return kurtosis_stat, ppc_pvalue, ppc_table


@app.cell
def _(all_games, idata_story, idata_student, mo, ppc_table, st):
    nu_mean = float(idata_student["posterior"]["nu"].mean())
    sigma_play_mean = float(idata_story["posterior"]["sigma_play"].mean())
    mo.md(rf"""
    Read the two rows of the figure together.

    - **Normal, one σ** fails both checks (p = {ppc_table.loc[0, 'p(kurtosis)']:.3f} and
      {ppc_table.loc[0, 'p(spread ratio)']:.3f}). It never produces tails as heavy as the data's, and it
      predicts that short and long games are equally noisy.
    - **Student-t, one σ** passes the kurtosis check (p = {ppc_table.loc[1, 'p(kurtosis)']:.2f}) with
      $\nu \approx {nu_mean:.0f}$. It still fails the spread-ratio check (p = {ppc_table.loc[1, 'p(spread ratio)']:.3f}).
      It learned that outliers happen. It did not learn **where**: it hands out heavy tails to a
      45-dropback start and a 9-dropback cameo alike.
    - **Normal, σ/√n** passes both (p = {ppc_table.loc[2, 'p(kurtosis)']:.2f} and
      {ppc_table.loc[2, 'p(spread ratio)']:.2f}), with no extra parameter, and recovers a per-play spread of
      {sigma_play_mean:.2f}. The second p-value is on the low side: short games are still a little
      noisier than σ/√n says, for the reason given under "An honest limit" below.

    The heavy tails were never a property of quarterbacks. They were a mixture of games with different
    $n$, and the story said so before we looked. A robust likelihood is a good tool when you cannot explain
    the outliers. When you can, model the explanation.

    **An honest limit.** We dropped QB-games with fewer than 5 dropbacks. Put them back and the
    σ/√n model fails the kurtosis check too: the observed excess kurtosis jumps to
    {st.kurtosis(all_games['epa_mean']):.0f}, driven by a handful of one-play appearances that ended in a
    pick-six. A mean of one or two plays inherits the per-play distribution from Section 3, and no Normal
    describes that. The Central Limit Theorem is doing real work in this model, and it needs a few plays to do it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Diagnostics, and a parameterization surprise

    All three models passed the table above: zero divergences, $\hat R < 1.01$, bulk and tail ESS above 400.
    Those four numbers are the gate. Nothing downstream is read until they pass.

    You were taught to prefer the non-centered form $\theta_j = \mu + \tau z_j$. It removes the funnel
    when groups have little data. Here most quarterbacks have hundreds of dropbacks, which is the
    regime where the centered form $\theta_j \sim \text{Normal}(\mu, \tau)$ samples better. Compare them.
    Pick a parameter to see its chains.
    """)
    return


@app.cell
def _(build_qb_model, fit_qb_model):
    idata_story_centered = fit_qb_model(build_qb_model("story", centered=True))
    return (idata_story_centered,)


@app.cell
def _(mo):
    trace_param = mo.ui.dropdown(["mu", "tau", "sigma_play"], value="tau", label="Parameter")
    trace_param
    return (trace_param,)


@app.cell
def _(az, ck, idata_story, idata_story_centered, mo, pd, plt, trace_param):
    def parameterization_table():
        rows = []
        for name, idata in [("Non-centered", idata_story), ("Centered", idata_story_centered)]:
            summary = az.summary(idata, var_names=["mu", "tau", "sigma_play"])
            for param in summary.index:
                rows.append({"parameterization": name, "parameter": param, "mean": summary.loc[param, "mean"],
                             "ess_bulk": int(summary.loc[param, "ess_bulk"]), "ess_tail": int(summary.loc[param, "ess_tail"]),
                             "r_hat": summary.loc[param, "r_hat"]})
        return pd.DataFrame(rows)

    def trace_plot(param):
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharey=True)
        for ax, (name, idata) in zip(axes, [("Non-centered", idata_story), ("Centered", idata_story_centered)]):
            chains = idata["posterior"][param].values
            for c in range(chains.shape[0]):
                ax.plot(chains[c, :500], lw=0.6, alpha=0.8)
            ax.set_title(f"{name}: {param}, first 500 draws per chain", fontsize=10, loc="left")
            ax.set_xlabel("Draw")
        fig.tight_layout()
        return fig

    mo.vstack([
        parameterization_table(),
        trace_plot(trace_param.value),
        mo.hstack([mo.vstack([mo.md("**Centered: gate**"), ck.check.diagnostics(idata_story_centered)])], justify="start"),
        mo.md("Same posterior means, and the centered version has two to three times the effective sample size for "
              "$\\mu$ and $\\tau$. Both pass, so we keep the non-centered fit: it stays safe when we add "
              "effects with little data behind them (defenses, team-seasons) in Section 8. The lesson to keep "
              "is that parameterization is an empirical choice. Check ESS; do not follow a rule."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. What the posterior says: shrinkage

    Diagnostics pass and the model reproduces the tails. Now, and only now, read the parameters.

    Each QB's estimate is pulled from his raw mean toward the league mean. The weight on his own data is

    $$ w_j = \frac{\tau^2}{\tau^2 + \sigma^2 / N_j}, $$

    where $N_j$ is his total dropbacks. Low volume means small $w_j$ and a long arrow in the plot.
    """)
    return


@app.cell
def _(idata_story, mo, np, plt, qb_ids, qb_table):
    theta_draws = idata_story["posterior"]["theta"].stack(sample=("chain", "draw")).values  # (qb, sample)
    shrink_table = qb_table.set_index("passer_player_id").loc[qb_ids].reset_index()
    shrink_table["pooled_mean"] = theta_draws.mean(axis=1)
    shrink_table["lo"] = np.quantile(theta_draws, 0.055, axis=1)
    shrink_table["hi"] = np.quantile(theta_draws, 0.945, axis=1)
    league_mu = float(idata_story["posterior"]["mu"].mean())
    tau_hat = float(idata_story["posterior"]["tau"].mean())
    sigma_hat = float(idata_story["posterior"]["sigma_play"].mean())

    def shrinkage_plot():
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        for _, row in shrink_table.iterrows():
            ax.annotate("", xy=(row["dropbacks"], row["pooled_mean"]), xytext=(row["dropbacks"], row["raw_mean"]),
                        arrowprops=dict(arrowstyle="-", color="#98a2b3", lw=0.8))
        ax.scatter(shrink_table["dropbacks"], shrink_table["raw_mean"], s=18, color="#d9822b", label="Raw mean", zorder=3)
        ax.scatter(shrink_table["dropbacks"], shrink_table["pooled_mean"], s=18, color="#2f6fde", label="Partially pooled (posterior mean)", zorder=3)
        ax.axhline(league_mu, color="#101828", lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("Total dropbacks, 2022 to 2024 (log scale)"); ax.set_ylabel("EPA per dropback")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return fig

    mo.vstack([shrinkage_plot(), mo.md(
        f"Posterior means: league average μ = {league_mu:+.3f}, spread of true levels τ = {tau_hat:.3f}, "
        f"per-play noise σ = {sigma_hat:.2f}. The half-weight point σ²/τ² is about "
        f"{sigma_hat**2 / tau_hat**2:.0f} dropbacks. The raw means span "
        f"{shrink_table['raw_mean'].min():+.2f} to {shrink_table['raw_mean'].max():+.2f}; the pooled estimates span "
        f"{shrink_table['pooled_mean'].min():+.2f} to {shrink_table['pooled_mean'].max():+.2f}.")])
    return league_mu, shrink_table, sigma_hat, tau_hat, theta_draws


@app.cell
def _(mo, qb_names):
    qb_pick = mo.ui.dropdown(sorted(qb_names.tolist()), value="B.Purdy", label="Quarterback")
    qb_versus = mo.ui.dropdown(sorted(qb_names.tolist()), value="P.Mahomes", label="Compare with")
    mo.hstack([qb_pick, qb_versus], justify="start", gap=2)
    return qb_pick, qb_versus


@app.cell
def _(league_mu, mo, np, plt, qb_names, qb_pick, qb_versus, shrink_table, theta_draws):
    def qb_card(name_a, name_b):
        a = int(np.flatnonzero(qb_names == name_a)[0]); b = int(np.flatnonzero(qb_names == name_b)[0])
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        for idx, color in [(a, "#2f6fde"), (b, "#d9822b")]:
            ax.hist(theta_draws[idx], bins=60, color=color, alpha=0.6, density=True, label=qb_names[idx])
            ax.axvline(shrink_table.loc[idx, "raw_mean"], color=color, lw=1.5, ls="--")
        ax.axvline(league_mu, color="#101828", lw=1, ls=":")
        ax.set_xlabel("True level θ (EPA/play). Dashed: raw mean. Dotted: league mean."); ax.set_yticks([])
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        diff = theta_draws[a] - theta_draws[b]
        rank = (theta_draws > theta_draws[a]).sum(axis=0) + 1
        return mo.hstack([fig, mo.vstack([
            mo.stat(f"{(diff > 0).mean():.0%}", label=f"P({name_a} better than {name_b})"),
            mo.stat(f"{35 * diff.mean():+.1f} pts", label="Expected gap per 35-dropback game",
                    caption=f"89% interval {35 * np.quantile(diff, 0.055):+.1f} to {35 * np.quantile(diff, 0.945):+.1f}"),
            mo.stat(f"{int(np.quantile(rank, 0.055))} to {int(np.quantile(rank, 0.945))}", label=f"{name_a}: 89% interval for rank",
                    caption=f"{shrink_table.loc[a, 'dropbacks']:,} dropbacks"),
        ])], justify="start", gap=2)

    qb_card(qb_pick.value, qb_versus.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    EPA is in points, so the translation for a coach is direct: a gap of 0.05 EPA/play over 35
    dropbacks is 1.75 points per game. Notice how wide the rank intervals are, even for three-year
    starters. "Who is the fifth best quarterback" is a question the data mostly cannot answer.
    Pick a low-volume backup to see an interval that covers half the league.

    ## 8. Expand one step at a time

    The story so far ignores who was on the other side of the ball. A QB who drew a soft
    schedule looks better than he is. Add one piece of story at a time, check it, and compare
    by leave-one-game-out predictive accuracy.

    - **+ defense**: each of the 32 defenses shifts the game mean by $d_k \sim \text{Normal}(0, \tau_{\text{def}})$.
    - **+ offense-season**: each team-season (for example "SF 2023") shifts it by $o_t \sim \text{Normal}(0, \tau_{\text{off}})$.
      This stands in for everything around the QB that year: line, receivers, play-caller.
    """)
    return


@app.cell
def _(build_qb_model, fit_qb_model):
    idata_defense = fit_qb_model(build_qb_model("story", defense=True))
    idata_offense = fit_qb_model(build_qb_model("story", defense=True, offense=True))
    return idata_defense, idata_offense


@app.cell
def _(ck, idata_defense, idata_offense, kurtosis_stat, mo, ppc_pvalue):
    mo.hstack([
        mo.vstack([mo.md("**+ defense**"), ck.check.diagnostics(idata_defense),
                   mo.md(f"PPC, kurtosis: p = {ppc_pvalue(idata_defense, kurtosis_stat)[0]:.2f}")]),
        mo.vstack([mo.md("**+ defense + offense-season**"), ck.check.diagnostics(idata_offense),
                   mo.md(f"PPC, kurtosis: p = {ppc_pvalue(idata_offense, kurtosis_stat)[0]:.2f}")]),
    ], justify="start", gap=1)
    return


@app.cell
def _(az, idata_constant, idata_defense, idata_offense, idata_story, idata_student, mo, plt):
    loo_table = az.compare({
        "Normal, one σ": idata_constant, "Student-t, one σ": idata_student, "Story: σ/√n": idata_story,
        "Story + defense": idata_defense, "Story + defense + offense-season": idata_offense,
    }, round_to="none")

    def loo_plot():
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ordered = loo_table.sort_values("elpd")
        ax.errorbar(ordered["elpd"], range(len(ordered)), xerr=ordered["se"], fmt="o", color="#2f6fde", capsize=3)
        ax.set_yticks(range(len(ordered))); ax.set_yticklabels(ordered.index, fontsize=8)
        ax.set_xlabel("ELPD (leave-one-game-out), higher is better; bars are ±1 SE")
        fig.tight_layout()
        return fig

    mo.vstack([loo_table[["rank", "elpd", "se", "p", "elpd_diff", "dse", "weight"]].astype(float).round(1), loo_plot()])
    return (loo_table,)


@app.cell
def _(az, idata_defense, idata_offense, idata_story, loo_table, mo, np):
    def step_gain(bigger, smaller):
        pair = az.compare({"bigger": bigger, "smaller": smaller}, round_to="none")
        gain = float(pair.loc["bigger", "elpd"] - pair.loc["smaller", "elpd"])
        return gain, float(pair["dse"].max())

    def expansion_text():
        gap_constant = loo_table.loc["Story: σ/√n", "elpd"] - loo_table.loc["Normal, one σ", "elpd"]
        gap_student = loo_table.loc["Story: σ/√n", "elpd"] - loo_table.loc["Student-t, one σ", "elpd"]
        gap_defense, dse_defense = step_gain(idata_defense, idata_story)
        gap_offense, dse_offense = step_gain(idata_offense, idata_defense)
        tau_def = idata_defense["posterior"]["tau_def"]
        tau_off = idata_offense["posterior"]["tau_off"]
        tau_before = float(idata_story["posterior"]["tau"].mean())
        tau_after = float(idata_offense["posterior"]["tau"].mean())
        return rf"""
    Three readings.

    **The story beats the patch by a wide margin.** σ/√n is ahead of the one-σ Normal by about
    {gap_constant:.0f} ELPD and ahead of the Student-t by about {gap_student:.0f}. Knowing which games
    are noisy is worth far more out of sample than knowing that some games are.

    **The expansions are a statistical tie.** Adding defense moves ELPD by {gap_defense:+.1f} (standard error
    of the difference {dse_defense:.1f}), and adding offense-season by a further {gap_offense:+.1f} (standard
    error {dse_offense:.1f}). Neither gain is distinguishable from zero.
    LOO does not tell you to add them. It does not tell you to drop them either. The defense spread is
    $\tau_{{\text{{def}}}}$ = {float(tau_def.mean()):.3f} (89% interval {float(np.quantile(tau_def.values, 0.055)):.3f} to
    {float(np.quantile(tau_def.values, 0.945)):.3f}), about a quarter of the QB spread, and a schedule adjustment belongs
    in the story whether or not three seasons can prove it. Keep a term because the process has it; use LOO
    to catch terms that hurt.

    **Look at what the offense-season term did to τ.** The spread of QB levels fell from {tau_before:.3f} to
    {tau_after:.3f}, and $\tau_{{\text{{off}}}}$ = {float(tau_off.mean()):.3f} (89% interval
    {float(np.quantile(tau_off.values, 0.055)):.3f} to {float(np.quantile(tau_off.values, 0.945)):.3f}). Some of what
    the simpler model called quarterback is now called team. The two models predict equally well. They
    disagree about **who gets the credit**, and prediction cannot referee that. Section 9 is about why.
    """

    mo.md(expansion_text())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. A model that fits is still silent about causes

    Everything above is rung 1 of the ladder from Module 1. $\theta_j$ answers: *what EPA per play
    do we expect when quarterback $j$ drops back, in the situations he has been in?* It is the
    right number for forecasting next Sunday if nothing changes.

    A general manager asks a rung-2 question: *what would this quarterback produce **here**, with
    our line, our receivers and our play-caller?* Here is the process that generates a game's EPA.
    Dashed nodes have no column in the data.
    """)
    return


@app.cell
def _(ck):
    QB_DAG = [
        ("front_office", "qb_skill"), ("front_office", "supporting_cast"), ("front_office", "play_caller"),
        ("play_caller", "scheme"), ("qb_skill", "epa"), ("supporting_cast", "epa"), ("scheme", "epa"),
        ("defense", "epa"), ("qb_skill", "scheme"),
    ]
    QB_LATENT = ["front_office", "qb_skill", "supporting_cast", "scheme"]
    ck.dags.draw(QB_DAG, latent=QB_LATENT, treatment="qb_skill", outcome="epa", figsize=(9, 4.4))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three things in this graph break a causal reading of $\theta_j$.

    - **Confounding by the front office.** Good organisations acquire good quarterbacks *and* good
      receivers *and* good play-callers. `qb_skill ← front_office → supporting_cast → epa` is an open
      backdoor path, and every node on it is latent.
    - **No variation to separate them.** Most quarterbacks play for one team over these three seasons.
      Within a team-season, QB and cast are the same column. The offense-season term in Section 8
      was identified only through backups and movers, and the prior did the rest.
    - **Part of the effect runs through the scheme.** Coaches build the offense around the QB
      (`qb_skill → scheme → epa`). Whether that belongs to "the quarterback's effect" depends on the question.

    The simulation below makes the first point concrete. Every simulated QB plays 1,000 dropbacks with a
    supporting cast whose quality is correlated with his own. We fit the same partial-pooling estimate as
    Section 7 and ask how well it predicts two things: next season with the same cast, and the QB's own skill.
    """)
    return


@app.cell
def _(mo):
    cast_share = mo.ui.slider(0.0, 0.8, 0.05, value=0.4, label="Supporting cast's share of the offense (0 = all QB)", show_value=True)
    cast_matching = mo.ui.slider(-0.5, 0.9, 0.1, value=0.5, label="Correlation of QB skill with cast quality", show_value=True)
    mo.hstack([cast_share, cast_matching], justify="start", gap=2)
    return cast_matching, cast_share


@app.cell
def _(cast_matching, cast_share, mo, np, plt):
    def confounded_league(share, rho, n_qb=2000, n_dropbacks=1000, total_sd=0.10, sigma_play=1.37, seed=5):
        rng = np.random.default_rng(seed)
        z_qb = rng.normal(size=n_qb)
        z_cast = rho * z_qb + np.sqrt(1 - rho**2) * rng.normal(size=n_qb)
        skill, cast = np.sqrt(1 - share) * z_qb, np.sqrt(share) * z_cast
        rescale = total_sd / (skill + cast).std()   # hold the observable team spread fixed
        skill, cast = rescale * skill, rescale * cast
        sd_qb = float(skill.std())
        noise_sd = sigma_play / np.sqrt(n_dropbacks)
        raw = skill + cast + rng.normal(0, noise_sd, n_qb)
        tau2 = max(raw.var() - noise_sd**2, 1e-6)
        estimate = raw.mean() + tau2 / (tau2 + noise_sd**2) * (raw - raw.mean())
        next_season = skill + cast + rng.normal(0, noise_sd, n_qb)
        traded = skill + rng.normal(0, noise_sd, n_qb)   # same QB, average cast
        return {
            "Next season, same team": np.corrcoef(estimate, next_season)[0, 1],
            "Next season, traded to an average team": np.corrcoef(estimate, traded)[0, 1],
            "The QB's own skill": np.corrcoef(estimate, skill)[0, 1],
        }, float(np.sqrt(np.mean((estimate - skill) ** 2))), float(sd_qb)

    def confounding_plot():
        corrs, rmse, sd_qb = confounded_league(cast_share.value, cast_matching.value)
        fig, ax = plt.subplots(figsize=(6.8, 2.4))
        ax.barh(list(corrs), list(corrs.values()), color=["#2f6fde", "#d9822b", "#101828"])
        ax.set_xlim(0, 1); ax.invert_yaxis()
        ax.set_xlabel("Correlation with the partially pooled estimate")
        fig.tight_layout()
        return mo.hstack([fig, mo.vstack([
            mo.stat(f"{rmse:.3f}", label="RMSE of the estimate as a measure of QB skill",
                    caption=f"True QB skill SD is {sd_qb:.3f}"),
        ])], justify="start", gap=2)

    confounding_plot()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The blue bar barely moves when you drag the sliders. As a forecast for the same QB on the same
    team the estimate is as good as the noise allows, whatever the cast contributes. No
    posterior predictive check and no LOO score can see the difference between the worlds you are
    sliding through: the simulation holds the spread of team passing EPA fixed, so every setting generates
    the same observable data.

    The other two bars fall as the cast matters more. With matching at zero and a large cast share, the
    error in the estimate as a measure of skill is as large as the spread of skill itself.

    What would let you separate quarterback from situation?

    | What you need | Where the course goes |
    |---|---|
    | Quarterbacks who change teams, and a defensible claim about why they moved | Module 6: crossed QB and coach effects |
    | Measured stand-ins for the latents (pass-block win rate, separation, play-action rate) and a DAG that says which to adjust for | Modules 3 to 5 |
    | A statement of how strong a hidden confounder would have to be to change the decision | Module 12 |

    ## 10. Exercises

    Each exercise has a cell with a `None` to replace, a checker, a hint and a solution.

    ### Exercise 1 · Prior predictive by hand
    Under the priors we kept, $\mu \sim \text{Normal}(0, 0.2)$ and $\tau \sim \text{HalfNormal}(0.15)$, what
    fraction of prior-drawn quarterbacks have $|\theta| > 0.30$? Simulate at least 200,000 draws with NumPy.
    """)
    return


@app.cell
def _():
    # TODO: a fraction between 0 and 1
    ex1_prior_outside = None
    return (ex1_prior_outside,)


@app.cell(hide_code=True)
def _(ck, ex1_prior_outside, mo):
    mo.vstack([
        ck.check.number(ex1_prior_outside, 0.213, tol=0.015, label="Exercise 1:"),
        ck.check.hint("Draw `mu`, then `tau = abs(normal(0, 0.15))`, then `theta = mu + tau * normal()`. "
                      "One θ per draw of (μ, τ) is enough."),
        ck.check.solution("""
    rng = np.random.default_rng(0)
    mu_draw = rng.normal(0, 0.2, 1_000_000)
    tau_draw = np.abs(rng.normal(0, 0.15, 1_000_000))
    theta_draw = mu_draw + tau_draw * rng.normal(size=1_000_000)
    ex1_prior_outside = (np.abs(theta_draw) > 0.30).mean()   # about 0.21
    """, notes="About one prior quarterback in five is outside the plausible band. That is loose on purpose: "
               "the prior should be surprised by nothing that could happen. Most of the mass outside comes from μ, "
               "the league average, and 1,700 games pin that down at once."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · How many dropbacks until we believe you?
    Using the posterior means of `tau` and `sigma_play` from `idata_story`, compute the number of
    dropbacks at which a QB's own mean gets weight $w = 0.5$.
    """)
    return


@app.cell
def _():
    # TODO: number of dropbacks at which w = 0.5
    ex2_half_weight_n = None
    return (ex2_half_weight_n,)


@app.cell(hide_code=True)
def _(ck, ex2_half_weight_n, mo, sigma_hat, tau_hat):
    mo.vstack([
        ck.check.number(ex2_half_weight_n, sigma_hat**2 / tau_hat**2, tol=12, label="Exercise 2:", fmt=".0f"),
        ck.check.hint("Set $\\tau^2 = \\sigma^2 / N$ and solve for $N$. Read the means with "
                      "`float(idata_story['posterior']['tau'].mean())`."),
        ck.check.solution("""
    tau_mean = float(idata_story["posterior"]["tau"].mean())
    sigma_mean = float(idata_story["posterior"]["sigma_play"].mean())
    ex2_half_weight_n = sigma_mean**2 / tau_mean**2
    """, notes="Five or six starts. Before that, the league average is the better half of your estimate. "
               "Plugging in posterior means is a shortcut; the full posterior of σ²/τ² is right-skewed because τ is "
               "in the denominator. Compute it from the draws and compare the median with this number."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · A posterior predictive p-value
    Compute the posterior predictive p-value for **excess kurtosis** under the Student-t model
    (`idata_student`): the share of replicated datasets whose kurtosis is at least the observed
    kurtosis of `y_game`. The replicated data is in `idata_student["posterior_predictive"]["y"]`.
    """)
    return


@app.cell
def _():
    # TODO: a p-value between 0 and 1
    ex3_student_pvalue = None
    return (ex3_student_pvalue,)


@app.cell(hide_code=True)
def _(ck, ex3_student_pvalue, idata_student, kurtosis_stat, mo, ppc_pvalue):
    mo.vstack([
        ck.check.number(ex3_student_pvalue, ppc_pvalue(idata_student, kurtosis_stat)[0], tol=0.02, label="Exercise 3:"),
        ck.check.hint("Stack chain and draw into one `sample` dimension, so the array is (game, sample). "
                      "Then `scipy.stats.kurtosis(array, axis=0)` gives one value per replicated dataset."),
        ck.check.solution("""
    replicated = idata_student["posterior_predictive"]["y"].stack(sample=("chain", "draw")).values
    replicated_kurtosis = st.kurtosis(replicated, axis=0)
    ex3_student_pvalue = (replicated_kurtosis >= st.kurtosis(y_game)).mean()
    """, notes="The Student-t model passes this check. It fails the spread-ratio check in Section 5. One passing "
               "check certifies one feature. Choose test statistics that probe the part of the story you doubt."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · A probability a coach can use
    From `idata_story`, compute the posterior probability that Josh Allen's true level is higher than
    Patrick Mahomes's (`"J.Allen"` and `"P.Mahomes"` on the `qb` coordinate).
    """)
    return


@app.cell
def _():
    # TODO: a probability between 0 and 1
    ex4_prob_allen_over_mahomes = None
    return (ex4_prob_allen_over_mahomes,)


@app.cell(hide_code=True)
def _(ck, ex4_prob_allen_over_mahomes, mo, np, qb_names, theta_draws):
    def allen_mahomes_truth():
        allen = theta_draws[int(np.flatnonzero(qb_names == "J.Allen")[0])]
        mahomes = theta_draws[int(np.flatnonzero(qb_names == "P.Mahomes")[0])]
        return float((allen > mahomes).mean())

    mo.vstack([
        ck.check.number(ex4_prob_allen_over_mahomes, allen_mahomes_truth(), tol=0.02, label="Exercise 4:"),
        ck.check.hint("`theta = idata_story['posterior']['theta']`, then `theta.sel(qb='J.Allen')`. "
                      "Compare draw by draw; do not compare two posterior means."),
        ck.check.solution("""
    theta = idata_story["posterior"]["theta"]
    ex4_prob_allen_over_mahomes = float((theta.sel(qb="J.Allen") > theta.sel(qb="P.Mahomes")).mean())
    """, notes="Three seasons, 1,700 to 1,900 dropbacks each, and the model still cannot call it with confidence. "
               "Remember what the number is: a statement about EPA per dropback in the situations each QB was in. "
               "It is not a statement about who is the better quarterback in the same situation."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · Is there anything left for the Student-t to do?
    Fit the story model with a Student-t likelihood: `build_qb_model("story_student")`, then
    `fit_qb_model(...)`. Store the posterior mean of `nu`. Before you run it, predict: will $\nu$ be
    near 10 (as it was with one σ), or much larger?
    """)
    return


@app.cell
def _():
    # TODO: posterior mean of nu from the 'story_student' model
    ex5_nu_mean = None
    return (ex5_nu_mean,)


@app.cell(hide_code=True)
def _(ck, ex5_nu_mean, mo):
    mo.vstack([
        ck.check.passed(None if ex5_nu_mean is None else bool(20 < ex5_nu_mean < 80), label="Exercise 5:",
                        ok="ν is large: with the right variance structure the Student-t has collapsed to a Normal.",
                        fail="Expected ν between 20 and 80. Check that you used `likelihood='story_student'`."),
        ck.check.hint("`idata_ex5 = fit_qb_model(build_qb_model('story_student'))`, then "
                      "`float(idata_ex5['posterior']['nu'].mean())`."),
        ck.check.solution("""
    idata_ex5 = fit_qb_model(build_qb_model("story_student"))
    ex5_nu_mean = float(idata_ex5["posterior"]["nu"].mean())   # about 40
    """, notes="With one σ the model needed ν near 10 to cope with short games. Once the scale is σ/√n the "
               "posterior for ν moves to about 40 and is mostly prior: the data has no heavy tails left to explain. "
               "Run `az.compare` on this fit and `idata_story` and you will find no gain."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 6 · What does the fit license?
    The `Story + defense` model passes every check in this notebook. Which of these questions can it
    answer without further assumptions? Give the letter.

    - **A.** If Brock Purdy had played behind a league-average offensive line, what would his EPA/play have been?
    - **B.** Next week the same quarterbacks face the same kind of opponents with the same teammates. Whose EPA/play do we expect to be higher?
    - **C.** How much of the 49ers' passing EPA is caused by Kyle Shanahan's play-calling?
    - **D.** If we sign this free-agent quarterback, how many points per game will our offense gain?
    """)
    return


@app.cell
def _():
    # TODO: "A", "B", "C" or "D"
    ex6_licensed_question = None
    return (ex6_licensed_question,)


@app.cell(hide_code=True)
def _(ck, ex6_licensed_question, mo):
    mo.vstack([
        ck.check.choice(ex6_licensed_question, "B", label="Exercise 6:",
                        why="B is a prediction under the conditions that generated the data. A, C and D each change "
                            "something (the line, the play-caller, the team) and so need a causal model."),
        ck.check.solution("""
    ex6_licensed_question = "B"
    """, notes="A is a counterfactual about one unit (rung 3). C asks for a share of credit between causes that the "
               "data never varies independently. D is an intervention (rung 2) that moves the QB to a new cast. "
               "A posterior with a tight interval is a precise answer to B and no answer to the other three."),
    ])
    return


@app.cell(hide_code=True)
def _(ck, mo, np, qb_names, shrink_table, theta_draws):
    def brief_numbers():
        mullens = int(np.flatnonzero(qb_names == "N.Mullens")[0]); cousins = int(np.flatnonzero(qb_names == "K.Cousins")[0])
        diff = theta_draws[mullens] - theta_draws[cousins]
        return {
            "m_raw": shrink_table.loc[mullens, "raw_mean"], "m_n": shrink_table.loc[mullens, "dropbacks"],
            "c_raw": shrink_table.loc[cousins, "raw_mean"], "c_n": shrink_table.loc[cousins, "dropbacks"],
            "m_pool": shrink_table.loc[mullens, "pooled_mean"], "c_pool": shrink_table.loc[cousins, "pooled_mean"],
            "p": float((diff > 0).mean()), "lo": 35 * float(np.quantile(diff, 0.055)), "hi": 35 * float(np.quantile(diff, 0.945)),
        }

    bn = brief_numbers()
    mo.vstack([
        ck.check.brief("The head coach wants to keep the hot hand", f"""
    A head coach is reading the three-season table. Nick Mullens, a career backup who started a few games for
    Minnesota when Kirk Cousins was hurt in 2023, has averaged **{bn['m_raw']:+.2f} EPA per dropback on
    {bn['m_n']:,} dropbacks**. Cousins is at **{bn['c_raw']:+.2f} on {bn['c_n']:,}**. The coach: *"The numbers say
    Mullens is the better quarterback, by a mile. Why does anyone pay Cousins?"*

    Write the half-page reply. It should (1) give the partially pooled estimate for each and the probability that
    Mullens's true level is higher, (2) explain in one paragraph, without the word "prior", why the two raw numbers
    deserve different amounts of trust, (3) state the gap in points per game with an interval, and (4) name two
    reasons, from the DAG in Section 9, why even the pooled comparison does not answer the coach's question.

    Work in new cells below. Compare with the reference after.
    """),
        mo.accordion({"Reference answer": mo.md(f"""
    **Estimates.** After partial pooling, Mullens is at {bn['m_pool']:+.3f} EPA/play and Cousins at {bn['c_pool']:+.3f}.
    The probability that Mullens's true level is higher is {bn['p']:.0%}. That is a coin flip.

    **Why the raw numbers are not comparable.** One dropback is worth anything from minus seven to plus seven points, so
    averages over a few games bounce around a great deal. We have watched 89 quarterbacks over three years, and their
    long-run levels sit within about a tenth of a point per play of each other. When a quarterback with
    {bn['m_n']} dropbacks shows up well outside that range, the likeliest explanation is that he is a decent quarterback
    who had some good bounces. Cousins's number comes from {bn['c_n']:,} dropbacks and has had time to settle.

    **Gap in points.** Over a 35-dropback game the expected difference, Mullens minus Cousins, has an 89% interval of
    {bn['lo']:+.1f} to {bn['hi']:+.1f} points. Zero is well inside it.

    **Why this still is not the answer.** (1) The comparison is confounded by situation. Most of Mullens's dropbacks came in one
    stretch of one season, with one set of receivers and one play-caller's game plans for a backup. Cousins's span three seasons and
    two teams. The model credits all of that to the quarterback. (2) The coach is asking a rung-2 question: what would
    each produce **next year, here**? The estimate describes what each produced where he was. To get closer I would add
    measured stand-ins for the line and receivers and look only at dropbacks with the same personnel, and I would say
    plainly that with one backup and one stretch of games the data cannot separate him from his circumstances.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - Write the generative story first. Here it told us, before any data, that the noise in a game mean
      scales with $1/\sqrt{n}$, and that one line was worth more than a robust likelihood.
    - The loop is: prior predictive, fit, diagnostics gate, posterior predictive, then read parameters.
      Expand one piece at a time and compare with LOO.
    - A posterior predictive check certifies the feature you tested and nothing else. Pick statistics that
      attack the part of the story you doubt.
    - LOO ranks predictions. When two models tie on LOO and disagree about who gets the credit, the
      disagreement is causal and no predictive score will settle it.
    - Parameterization is empirical. Check ESS under both forms when groups are data-rich.

    **Make it yours.** Take a leaderboard you already publish (rep win rates, CSM renewal rates, strokes
    gained by player). Write its generative story in five lines, including what sets the sample size for
    each row. Then ask which arrows into the outcome the leaderboard silently credits to the person.

    **Next:** Module 3 picks the causal thread back up. Keep `build_qb_model` in mind: every causal
    model later in the course is a generative story like this one with a DAG attached.
    """)
    return


if __name__ == "__main__":
    app.run()

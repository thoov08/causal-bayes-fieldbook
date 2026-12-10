import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="06 · Hierarchical models for skill")


@app.cell
def _():
    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd
    import pymc as pm
    import pytensor.tensor as pt
    import scipy.stats as st

    import coursekit as ck
    return az, ck, mo, np, nx, pd, plt, pm, pt, st


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 6 · Hierarchical models for skill: strokes gained and crossed effects

    **Cases:** (a) how good is each PGA Tour player at each part of the game, and who wins next week?
    Round-level strokes gained, **simulated** with a known answer key. (b) How much of a quarterback's
    production belongs to the quarterback and how much to his head coach? **Real** NFL play-by-play, 2022 to 2024.
    **Time:** about 2 hours. **You need:** Module 1 (DAGs, colliders) and Module 2 (the workflow, shrinkage).

    By the end you can:

    1. Model skill as a vector with an LKJ prior on its correlation, and say how much to regress a player with few rounds.
    2. Add varying slopes (course fit) and a curve (aging) to a skill model without breaking the sampler.
    3. Spot a collider hiding in a sports dataset (the cut) and keep it out of the adjustment set.
    4. Turn a posterior over skills into a matchup probability and a tournament win probability.
    5. Fit crossed effects (quarterback and coach), read what the posterior can and cannot separate, and state
       the causal assumptions a "QB versus coach" claim needs.

    Module 2 ended with a warning: a model that fits is silent about causes. This module builds the richest
    skill models of the course and keeps asking which of their numbers are description and which could be
    read as effects.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m06")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The data: strokes gained by category

    Strokes gained (SG) scores every shot against the field's average from the same position. A round's SG
    splits into four parts: off the tee (`sg_ott`), approach (`sg_app`), around the green (`sg_arg`) and
    putting (`sg_putt`). It is measured **relative to the field that day**, so each round's values sum to zero
    across players.

    There is no free, redistributable strokes-gained feed. `ck.pga.load_rounds()` **simulates** three seasons
    in the shape of a round-level export, and returns the true player skills so that every estimate below can be
    checked. If you have a real export with the same columns (for example from Data Golf), set `DATA_PATH` and the
    notebook runs on it, without the answer key.
    """)
    return


@app.cell
def _(mo):
    # Bring your own data: a CSV or Parquet file with the columns in ck.pga.ROUND_SCHEMA.
    # Optional extra column: distance_premium (course-level, z-scored: how much the course rewards length).
    DATA_PATH = None
    mo.md("`DATA_PATH = None` → using simulated rounds with a known answer key.") if DATA_PATH is None else mo.md(f"Using your data: `{DATA_PATH}`")
    return (DATA_PATH,)


@app.cell
def _(DATA_PATH, ck, mo, np):
    all_rounds, truth = ck.pga.load_rounds(DATA_PATH)
    has_truth = truth is not None
    SG = ck.pga.SG
    CATS = [c[3:] for c in SG]

    def thin_schedule(df, seed=6):
        """The simulator gives nearly everyone a full schedule. Real tours have rookies and part-timers,
        so we keep a random subset of each player's events: 3 to 25% for about a third of players, 60% for the rest."""
        rng = np.random.default_rng(seed)
        names = np.sort(df["player"].unique())
        part_timer = rng.uniform(size=len(names)) < 0.35
        keep_share = dict(zip(names, np.where(part_timer, rng.uniform(0.03, 0.25, len(names)), 0.6)))
        entries = df[["player", "event_id"]].drop_duplicates()
        entries = entries[rng.uniform(size=len(entries)) < entries["player"].map(keep_share)]
        return df.merge(entries, on=["player", "event_id"])

    rounds = thin_schedule(all_rounds) if has_truth else all_rounds
    if "distance_premium" not in rounds.columns:
        if has_truth:
            rounds = rounds.merge(truth["courses"], on="course")
        else:
            rounds = rounds.assign(distance_premium=0.0)
    rounds_per_player = rounds.groupby("player").size()
    mo.vstack([
        mo.hstack([
            mo.stat(f"{len(rounds):,}", label="Player-rounds used"),
            mo.stat(f"{rounds['player'].nunique()}", label="Players"),
            mo.stat(f"{int(rounds_per_player.min())} to {int(rounds_per_player.max())}", label="Rounds per player"),
            mo.stat(f"{int((rounds_per_player < 30).sum())}", label="Players with under 30 rounds"),
        ], justify="start", gap=2),
        rounds.head(6),
    ])
    return CATS, SG, all_rounds, has_truth, rounds, rounds_per_player, truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two things were done to the simulated data, and you should know both.

    - **Thinned schedules.** The simulator gives nearly every player 80 to 300 rounds. With that much data
      pooling hardly matters. We keep a random subset of each player's events so that about a third of the
      players are part-timers with a handful of starts. Thinning is random, so it biases nothing.
    - **A course covariate.** `distance_premium` says how much a course rewards length off the tee (z-scored).
      In the simulation it comes from the answer key. With real data you would build it from yardage or
      from how strongly driving distance has predicted scoring at the course. If your own file lacks
      the column it is set to zero and the course-fit slopes in Section 6 will return their prior.

    ### The generative story

    1. Each player has a skill in each category. Skills are correlated: good drivers tend to be good iron players.
    2. A round's SG in a category is the player's skill, minus the field's average that day, plus noise. The noise
       is large. Putting is close to a lottery over one round.
    3. After two rounds the bottom half of the field is cut. Only players who scored well in rounds 1 and 2 play
       rounds 3 and 4, and "the field" on the weekend is that stronger group.
    4. Skill drifts with age. Some players' games suit some courses.

    Steps 1 and 2 are the first model. Step 3 is a trap (Section 5). Step 4 is the expansion (Section 6).
    """)
    return


@app.cell
def _(CATS, SG, has_truth, np, pd, rounds, truth):
    def make_rows(df):
        """One row per player, event and half (weekday = rounds 1-2, weekend = rounds 3-4): the mean SG in
        each category and the number of rounds behind it. For a Normal likelihood this loses nothing."""
        df = df.assign(weekend=(df["round_num"] > 2).astype(float))
        out = (df.groupby(["player", "event_id", "course", "season", "weekend"], as_index=False)
               .agg(n=("sg_total", "size"), age=("age", "first"), distance_premium=("distance_premium", "first"),
                    **{c: (c, "mean") for c in SG}))
        return out

    rows = make_rows(rounds)
    player_idx, player_names = pd.factorize(rows["player"], sort=True)
    n_players = len(player_names)
    y_rows = rows[SG].to_numpy()
    inv_sqrt_n = 1 / np.sqrt(rows["n"].to_numpy())[:, None]
    age_decades = ((rows["age"] - 33) / 10).to_numpy()          # age in decades from 33
    row_weight = rows["n"].to_numpy()
    player_rounds = np.bincount(player_idx, weights=row_weight)

    def player_mean(values):
        """Rounds-weighted mean of a row-level array per player. Works on (row,) or (row, k) arrays."""
        values = np.asarray(values, dtype=float)
        weighted = values * (row_weight if values.ndim == 1 else row_weight[:, None])
        sums = np.zeros((n_players,) + values.shape[1:])
        np.add.at(sums, player_idx, weighted)
        return sums / (player_rounds if values.ndim == 1 else player_rounds[:, None])

    age1_player = player_mean(age_decades)
    age2_player = player_mean(age_decades**2)
    raw_player_mean = player_mean(y_rows)

    def make_truth_tables():
        """True current ability per category: skill plus the age effect at the ages we observed.
        The age-curve constants are copied from coursekit/pga.py (they are not in the truth dict)."""
        if not has_truth:
            return None, None
        players = truth["players"].loc[player_names]
        ott_age = player_mean(-0.0022 * (rows["age"].to_numpy() - 31.0) ** 2)
        putt_age = player_mean(-0.0011 * np.clip(rows["age"].to_numpy() - 36, 0, None) ** 2)
        ability = pd.DataFrame({
            "ott": players["skill_ott"].to_numpy() + ott_age, "app": players["skill_app"].to_numpy(),
            "arg": players["skill_arg"].to_numpy(), "putt": players["skill_putt"].to_numpy() + putt_age,
        }, index=player_names)[CATS]
        fit = pd.Series(truth["fit_coef"] * players["distance"].to_numpy(), index=player_names)
        return ability, fit

    true_ability, true_fit = make_truth_tables()
    return (age1_player, age2_player, age_decades, inv_sqrt_n, n_players, player_idx, player_mean, player_names,
            player_rounds, raw_player_mean, rows, true_ability, true_fit, y_rows)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Priors for a vector of skills

    Skill is a vector $\boldsymbol\theta_p = (\theta^{\text{ott}}_p, \theta^{\text{app}}_p, \theta^{\text{arg}}_p, \theta^{\text{putt}}_p)$:

    $$
    \boldsymbol\theta_p \sim \text{MvNormal}(\boldsymbol\beta_0,\ \Sigma), \qquad
    \Sigma = \text{diag}(\boldsymbol\tau)\ \Omega\ \text{diag}(\boldsymbol\tau), \qquad
    \Omega \sim \text{LKJ}(\eta), \quad \tau_k \sim \text{HalfNormal}(0.5).
    $$

    $\Omega$ is the correlation matrix between categories. The LKJ prior has one knob. $\eta = 1$ is uniform over
    correlation matrices; larger $\eta$ pulls correlations toward zero. For a $d \times d$ matrix each correlation has
    the marginal prior $(r+1)/2 \sim \text{Beta}(\eta - 1 + d/2,\ \eta - 1 + d/2)$, so you can see the prior without
    sampling. Why bother with correlations? Because a rookie with eight great rounds off the tee has also told
    you something about his approach play.
    """)
    return


@app.cell
def _(mo):
    lkj_eta = mo.ui.slider(0.5, 10, 0.5, value=2.0, label="LKJ η", show_value=True)
    skill_prior_sd = mo.ui.slider(0.1, 3.0, 0.1, value=0.5, label="Scale of τ (strokes per round, per category)", show_value=True)
    mo.hstack([lkj_eta, skill_prior_sd], justify="start", gap=2)
    return lkj_eta, skill_prior_sd


@app.cell
def _(lkj_eta, mo, np, plt, skill_prior_sd, st):
    def skill_prior_plot(eta, tau_scale, d=4, seed=1):
        rng = np.random.default_rng(seed)
        shape = eta - 1 + d / 2
        r_grid = np.linspace(-0.999, 0.999, 400)
        density = st.beta.pdf((r_grid + 1) / 2, shape, shape) / 2
        p_extreme = 2 * st.beta.cdf((1 - 0.8) / 2, shape, shape)
        # implied spread of total skill between players, ignoring correlation (it is centred on zero)
        tau = np.abs(rng.normal(0, tau_scale, size=(4000, d)))
        total_sd = np.sqrt((tau**2).sum(axis=1))
        best_of_150 = 2.5 * total_sd   # roughly the best player in a field of 150
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3))
        axes[0].plot(r_grid, density, color="#2f6fde", lw=2)
        axes[0].set_xlabel("Correlation between two categories"); axes[0].set_yticks([])
        axes[0].set_title(f"Prior P(|r| > 0.8) = {p_extreme:.1%}", fontsize=10, loc="left")
        axes[1].hist(np.clip(best_of_150, 0, 15), bins=60, color="#2f6fde")
        axes[1].axvspan(1.5, 3.0, color="#667085", alpha=0.2)
        axes[1].set_xlabel("Implied edge of the best player in a field (strokes per round)"); axes[1].set_yticks([])
        axes[1].set_title(f"Prior median: {np.median(best_of_150):.1f} strokes", fontsize=10, loc="left")
        fig.tight_layout()
        return fig

    mo.vstack([skill_prior_plot(lkj_eta.value, skill_prior_sd.value), mo.md(
        "Grey band: the best players in the world gain roughly 1.5 to 3 strokes per round on a tour field. "
        "A scale of 0.5 per category puts the prior median inside the band. Try a scale of 3: the prior then "
        "expects the best player to beat the field by fifteen strokes a round. We use η = 2, which mildly "
        "discourages correlations near ±1 and has little to say otherwise.")])
    return


@app.cell
def _(CATS, age1_player, age2_player, age_decades, inv_sqrt_n, n_players, np, player_idx, player_names, pm, pt, rows, y_rows):
    def build_skill_model(full=False):
        """full=False: correlated skills only. full=True: adds the weekend field offset, a quadratic age
        curve per category, and a per-player course-fit slope that joins the correlation matrix."""
        coords = {"player": player_names, "cat": CATS, "row": np.arange(len(rows))}
        n_effects = 5 if full else 4
        with pm.Model(coords=coords) as model:
            sd_dist = pm.HalfNormal.dist(sigma=np.array([0.5] * 4 + [0.2] * (n_effects - 4)), shape=n_effects)
            chol, corr, sds = pm.LKJCholeskyCov("chol", n=n_effects, eta=2.0, sd_dist=sd_dist, compute_corr=True)
            level = pm.Normal("level", 0, 0.5, dims="cat")
            if not full:
                effects = pm.MvNormal("effects", mu=level, chol=chol, shape=(n_players, 4))
                ability = pm.Deterministic("ability", effects, dims=("player", "cat"))
                mu = ability[player_idx]
            else:
                age_lin = pm.Normal("age_lin", 0, 0.3, dims="cat")
                age_quad = pm.Normal("age_quad", 0, 0.3, dims="cat")
                fit_mean = pm.Normal("fit_mean", 0, 0.1)
                # Hierarchical centering: the prior mean of a player's ability already contains the
                # age curve at his average age, so the sampler does not have to trade one against the other.
                ability_mean = level + age_lin * age1_player[:, None] + age_quad * age2_player[:, None]
                effects_mean = pt.concatenate([ability_mean, fit_mean * pt.ones((n_players, 1))], axis=1)
                effects = pm.MvNormal("effects", mu=effects_mean, chol=chol, shape=(n_players, 5))
                ability = pm.Deterministic("ability", effects[:, :4], dims=("player", "cat"))
                fit_slope = pm.Deterministic("fit_slope", effects[:, 4], dims="player")
                weekend = pm.Normal("weekend", 0, 0.5, dims="cat")
                within_age = (age_lin * (age_decades - age1_player[player_idx])[:, None]
                              + age_quad * (age_decades**2 - age2_player[player_idx])[:, None])
                mu = ability[player_idx] + weekend * rows["weekend"].to_numpy()[:, None] + within_age
                mu = pt.set_subtensor(mu[:, 0], mu[:, 0] + fit_slope[player_idx] * rows["distance_premium"].to_numpy())
            sigma = pm.HalfNormal("sigma", 1.5, dims="cat")
            pm.Normal("y", mu, sigma * inv_sqrt_n, observed=y_rows, dims=("row", "cat"))
        return model

    def fit_skill_model(model, seed=3):
        with model:
            idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=seed, progressbar=False)
            # 500 replicated datasets are plenty for the checks below and keep memory small.
            idata.update(pm.sample_posterior_predictive(idata.isel(draw=slice(None, None, 8)), random_seed=seed,
                                                        progressbar=False))
        return idata

    return build_skill_model, fit_skill_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The likelihood is the story's step 2 applied to a mean of $n$ rounds, as in Module 2:
    $\bar y_{pek} \sim \text{Normal}(\theta_{pk},\ \sigma_k/\sqrt{n})$.

    **A note on parameterization.** Module 2 showed that data-rich groups sample better centered. Most
    players here have dozens of rounds, so `effects` is a centered `MvNormal` with the Cholesky factor from
    `LKJCholeskyCov`. The non-centered version, `z @ chol.T` with `z ~ Normal(0, 1)`, is the usual advice and is
    the right default when every group is small. On this data it gave $\hat R$ of 1.03 and bulk ESS under 200 for
    the category means, because the intercept and 159 well-estimated player effects trade off. Putting the
    intercept inside the `MvNormal` mean removes that ridge.

    ### Prior predictive check
    """)
    return


@app.cell
def _(build_skill_model, mo, np, plt, pm, raw_player_mean):
    model_skill = build_skill_model(full=False)
    with model_skill:
        prior_skill = pm.sample_prior_predictive(draws=300, random_seed=1)

    def prior_skill_plot():
        ability = prior_skill["prior"]["ability"].values[0]               # (draw, player, cat)
        total_spread = ability.sum(axis=2).std(axis=1)
        observed_spread = raw_player_mean.sum(axis=1).std()
        corr = prior_skill["prior"]["chol_corr"].values[0][:, 0, 1]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.8))
        axes[0].hist(total_spread, bins=40, color="#2f6fde")
        axes[0].axvline(observed_spread, color="#101828", lw=1.5)
        axes[0].set_xlabel("SD of total ability across players (line: SD of raw player means)"); axes[0].set_yticks([])
        axes[1].hist(corr, bins=40, color="#2f6fde")
        axes[1].set_xlabel("Prior correlation, off the tee with approach"); axes[1].set_yticks([])
        fig.tight_layout()
        return fig, float(np.median(total_spread)), float(observed_spread)

    prior_skill_fig, prior_skill_median, prior_skill_observed = prior_skill_plot()
    mo.vstack([prior_skill_fig, mo.md(
        f"The prior expects players to differ by about {prior_skill_median:.2f} strokes per round in total "
        f"(median SD), and covers the {prior_skill_observed:.2f} seen in the raw player means without being "
        "tuned to it. Correlations are spread over the whole range with a mild pull to zero.")])
    return (model_skill,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Model 1: correlated skills
    """)
    return


@app.cell
def _(fit_skill_model, model_skill):
    idata_skill = fit_skill_model(model_skill)
    return (idata_skill,)


@app.cell
def _(CATS, ck, idata_skill, mo, n_players, np, pd, player_idx, player_rounds, rows, y_rows):
    def ppc_matrices():
        """Linear maps from row-level data to per-player statistics, so that replicated datasets can be
        summarised with one matrix product each."""
        weight = rows["n"].to_numpy()
        mean_map = np.zeros((n_players, len(rows)))
        mean_map[player_idx, np.arange(len(rows))] = weight / player_rounds[player_idx]
        premium = rows["distance_premium"].to_numpy()
        slope_map = np.zeros((n_players, len(rows)))
        enough = np.zeros(n_players, dtype=bool)
        for p in range(n_players):
            mask = player_idx == p
            centred = premium[mask] - np.average(premium[mask], weights=weight[mask])
            denom = (weight[mask] * centred**2).sum()
            if mask.sum() >= 20 and denom > 0:
                slope_map[p, mask] = weight[mask] * centred / denom
                enough[p] = True
        return mean_map, slope_map[enough]

    ppc_mean_map, ppc_slope_map = ppc_matrices()

    def ppc_statistics(y):
        """y: (row, cat) or (row, cat, sample). Returns a dict of statistics, each of shape (sample,)."""
        y = y[:, :, None] if y.ndim == 2 else y
        means = np.einsum("pr,rks->pks", ppc_mean_map, y)
        out = {f"SD of player means, {c}": means[:, k].std(axis=0) for k, c in enumerate(CATS)}
        centred = means - means.mean(axis=0)
        out["Correlation of player means, ott with app"] = (
            (centred[:, 0] * centred[:, 1]).mean(axis=0) / (means[:, 0].std(axis=0) * means[:, 1].std(axis=0)))
        if len(ppc_slope_map):
            out["SD across players of the ott-on-premium slope"] = (ppc_slope_map @ y[:, 0]).std(axis=0)
        return out

    def ppc_table(idata):
        replicated = idata["posterior_predictive"]["y"].stack(sample=("chain", "draw")).transpose("row", "cat", "sample").values
        rep, obs = ppc_statistics(replicated), ppc_statistics(y_rows)
        return pd.DataFrame([{
            "statistic": name, "observed": float(obs[name][0]),
            "replicated 5%": float(np.quantile(rep[name], 0.05)), "replicated 95%": float(np.quantile(rep[name], 0.95)),
            "p-value": float((rep[name] >= obs[name][0]).mean()),
        } for name in rep]).round(3)

    ppc_skill = ppc_table(idata_skill)
    mo.vstack([
        mo.hstack([mo.vstack([mo.md("**Model 1: gate**"), ck.check.diagnostics(idata_skill)])], justify="start"),
        mo.md("**Posterior predictive check.** Each statistic is computed on the data and on 500 replicated datasets."),
        ppc_skill,
    ])
    return ppc_skill, ppc_table


@app.cell
def _(mo, ppc_skill):
    def ppc_skill_text():
        slope_rows = ppc_skill[ppc_skill["statistic"].str.contains("slope")]
        if slope_rows.empty or slope_rows["observed"].iloc[0] == 0:
            return ("The model reproduces the spread of player averages in every category and the correlation "
                    "between driving and approach play.")
        slope = slope_rows.iloc[0]
        return (
            "The model reproduces the spread of player averages in every category and the correlation between "
            "driving and approach play. It fails the last row. Regress each player's off-the-tee SG on the "
            f"course's distance premium and the slopes differ across players with an SD of {slope['observed']:.3f}. "
            f"Model 1 expects {slope['replicated 5%']:.3f} to {slope['replicated 95%']:.3f} from noise alone "
            f"(p = {slope['p-value']:.3f}). Some players gain at long courses and others lose, and this model has "
            "no way to say so. That is the course-fit term of Section 6. We read Model 1's skills first, since "
            "the failed check concerns how ability moves across courses and not its average level.")

    mo.md(ppc_skill_text())
    return


@app.cell
def _(CATS, has_truth, idata_skill, mo, np, pd, plt, true_ability):
    def correlation_summary(idata, k=4):
        corr = idata["posterior"]["chol_corr"].values.reshape(-1, idata["posterior"]["chol_corr"].shape[-2],
                                                               idata["posterior"]["chol_corr"].shape[-1])
        records = []
        for i in range(k):
            for j in range(i + 1, k):
                records.append({"pair": f"{CATS[i]} · {CATS[j]}", "mean": corr[:, i, j].mean(),
                                "lo": np.quantile(corr[:, i, j], 0.055), "hi": np.quantile(corr[:, i, j], 0.945),
                                "truth (these players)": np.corrcoef(true_ability[CATS[i]], true_ability[CATS[j]])[0, 1] if has_truth else np.nan})
        return pd.DataFrame(records)

    def correlation_plot(table):
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ypos = np.arange(len(table))
        ax.errorbar(table["mean"], ypos, xerr=[table["mean"] - table["lo"], table["hi"] - table["mean"]], fmt="o",
                    color="#2f6fde", capsize=3, label="Posterior mean, 89% interval")
        if has_truth:
            ax.scatter(table["truth (these players)"], ypos, marker="x", color="#101828", zorder=3, label="Truth")
        ax.axvline(0, color="#667085", lw=1, ls=":")
        ax.set_yticks(ypos); ax.set_yticklabels(table["pair"]); ax.invert_yaxis()
        ax.set_xlabel("Correlation between category skills"); ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        return fig

    corr_skill = correlation_summary(idata_skill)
    mo.vstack([mo.md("### What the posterior says\n\n**Skill correlations.**"),
               mo.hstack([correlation_plot(corr_skill), corr_skill.round(2)], justify="start", gap=2)])
    return (correlation_summary,)


@app.cell
def _(CATS, has_truth, idata_skill, mo, np, plt, player_rounds, raw_player_mean, true_ability):
    ability_skill = idata_skill["posterior"]["ability"].mean(("chain", "draw")).values     # (player, cat)

    def centred(values):
        return values - values.mean(axis=0)

    def recovery_plot(estimate, title):
        fig, axes = plt.subplots(1, 4, figsize=(11.5, 3))
        stats = []
        for k, c in enumerate(CATS):
            ax = axes[k]
            if has_truth:
                true_k = centred(true_ability[c].to_numpy())
                ax.scatter(true_k, centred(raw_player_mean[:, k]), s=10, color="#d9822b", alpha=0.6, label="Raw mean")
                ax.scatter(true_k, centred(estimate[:, k]), s=10, color="#2f6fde", alpha=0.8, label="Posterior mean")
                lim = np.abs(centred(raw_player_mean[:, k])).max() * 1.05
                ax.plot([-lim, lim], [-lim, lim], color="#667085", lw=1, ls=":")
                ax.set_xlabel("True ability (centred)")
                rmse_raw = np.sqrt(np.mean((centred(raw_player_mean[:, k]) - true_k) ** 2))
                rmse_model = np.sqrt(np.mean((centred(estimate[:, k]) - true_k) ** 2))
                stats.append((c, rmse_raw, rmse_model))
            else:
                ax.scatter(player_rounds, raw_player_mean[:, k], s=10, color="#d9822b", alpha=0.6, label="Raw mean")
                ax.scatter(player_rounds, estimate[:, k], s=10, color="#2f6fde", alpha=0.8, label="Posterior mean")
                ax.set_xscale("log"); ax.set_xlabel("Rounds")
            ax.set_title(f"{title}: {c}", fontsize=10, loc="left")
        axes[0].legend(fontsize=7, frameon=False); axes[0].set_ylabel("Estimate (centred)")
        fig.tight_layout()
        return fig, stats

    recovery_fig, recovery_stats = recovery_plot(ability_skill, "Model 1")
    mo.vstack([recovery_fig, mo.md(
        "**Recovery against the answer key.** RMSE in strokes per round, raw mean then model: "
        + "; ".join(f"{c} {a:.3f} → {b:.3f}" for c, a, b in recovery_stats)
        + ". SG is relative to the field, so levels are identified only up to a constant and both axes are centred. "
          "The orange points that fly far from the diagonal are part-timers; the model pulls them in."
        if has_truth else "No answer key for your data. The panels show raw and pooled estimates against rounds played.")])
    return ability_skill, centred, recovery_plot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. How much to regress a player

    For one category the posterior mean of a player with $n$ rounds is approximately

    $$ \hat\theta = \bar\theta + w\,(\bar y - \bar\theta), \qquad w = \frac{\tau^2}{\tau^2 + \sigma^2/n}, $$

    so "regress him $1 - w$ of the way to the tour average" is the whole rule. The categories differ a lot in
    $\tau$ (how much players really differ) and $\sigma$ (how noisy one round is), so the rule differs a lot by category.
    """)
    return


@app.cell
def _(mo, player_names, player_rounds):
    regress_rounds = mo.ui.slider(1, 200, 1, value=12, label="Rounds played", show_value=True)
    part_timers = [str(name) for name in player_names[player_rounds.argsort()[:15]]]
    rookie_pick = mo.ui.dropdown(part_timers, value=part_timers[2], label="A player with few rounds")
    mo.hstack([regress_rounds, rookie_pick], justify="start", gap=2)
    return regress_rounds, rookie_pick


@app.cell
def _(CATS, ability_skill, has_truth, idata_skill, mo, np, pd, player_names, player_rounds, plt, raw_player_mean,
      regress_rounds, rookie_pick, true_ability):
    tau_skill = idata_skill["posterior"]["chol_stds"].mean(("chain", "draw")).values
    sigma_skill = idata_skill["posterior"]["sigma"].mean(("chain", "draw")).values

    def regress_plot(n):
        weight = tau_skill**2 / (tau_skill**2 + sigma_skill**2 / n)
        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        ax.barh(CATS, 1 - weight, color="#2f6fde")
        for k in range(4):
            ax.text(1 - weight[k] + 0.01, k, f"{1 - weight[k]:.0%}", va="center", fontsize=9)
        ax.set_xlim(0, 1.1); ax.invert_yaxis()
        ax.set_xlabel(f"Share to regress toward the tour mean after {n} rounds")
        fig.tight_layout()
        return fig

    def rookie_table(name):
        p = int(np.flatnonzero(player_names == name)[0])
        table = pd.DataFrame({"category": CATS, "raw mean": raw_player_mean[p], "posterior mean": ability_skill[p]})
        if has_truth:
            offset = true_ability.to_numpy().mean(axis=0) - ability_skill.mean(axis=0)
            table["truth (same scale)"] = true_ability.loc[name].to_numpy() - offset
        return mo.vstack([mo.md(f"**{name}**: {int(player_rounds[p])} rounds"), table.round(2)])

    mo.hstack([regress_plot(regress_rounds.value), rookie_table(rookie_pick.value)], justify="start", gap=2)
    return sigma_skill, tau_skill


@app.cell
def _(CATS, mo, sigma_skill, tau_skill):
    mo.md(
        "Posterior means: τ = (" + ", ".join(f"{c} {t:.2f}" for c, t in zip(CATS, tau_skill)) + "), σ = ("
        + ", ".join(f"{c} {s:.2f}" for c, s in zip(CATS, sigma_skill)) + "). "
        "Half-weight points σ²/τ², in rounds: " + ", ".join(f"{c} {(s / t) ** 2:.0f}" for c, t, s in zip(CATS, tau_skill, sigma_skill)) + ". "
        "A hot putting week is mostly noise; a hot week off the tee is information. The multivariate model moves the "
        "posterior a little further than this one-category formula, because a strong driver is also a slightly better bet "
        "on approach."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. A collider in the data: the cut

    `made_cut` is a column in the export and it predicts scoring very well. It is tempting to "control for it".
    Draw step 3 of the story first.
    """)
    return


@app.cell
def _(ck):
    CUT_DAG = [("skill", "score_r1_r2"), ("luck_r1_r2", "score_r1_r2"), ("score_r1_r2", "made_cut"),
               ("made_cut", "plays_weekend"), ("skill", "score_r3_r4")]
    ck.dags.draw(CUT_DAG, latent=["skill", "luck_r1_r2"], adjusted=["made_cut"], figsize=(8.5, 3.6))
    return (CUT_DAG,)


@app.cell
def _(CUT_DAG, all_rounds, ck, has_truth, mo, np, plt, truth):
    def cut_demo():
        weekday = all_rounds[all_rounds["round_num"] <= 2]
        per_event = weekday.groupby(["player", "event_id"], as_index=False).agg(sg=("sg_total", "mean"), made_cut=("made_cut", "first"))
        all_events = per_event.groupby("player")["sg"].mean()
        cut_only = per_event[per_event["made_cut"] == 1].groupby("player")["sg"].mean().reindex(all_events.index)
        within = per_event.assign(sg_dev=per_event["sg"] - per_event.groupby("player")["sg"].transform("mean"),
                                  cut_dev=per_event["made_cut"] - per_event.groupby("player")["made_cut"].transform("mean"))
        cut_coef = (within["sg_dev"] * within["cut_dev"]).sum() / (within["cut_dev"] ** 2).sum()
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        if has_truth:
            x = truth["players"]["skill_total"].reindex(all_events.index)
            x = x - x.mean()
            ax.plot([x.min(), x.max()], [x.min(), x.max()], color="#667085", lw=1, ls=":")
            ax.set_xlabel("True total skill (centred)")
        else:
            x = all_events
            ax.set_xlabel("Mean SG, rounds 1-2, all events")
        ax.scatter(x, all_events, s=10, color="#2f6fde", label="All events")
        ax.scatter(x, cut_only, s=10, color="#d9822b", label="Only events where he made the cut")
        ax.set_ylabel("Mean SG per round, rounds 1-2"); ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        return fig, float(cut_coef), float((cut_only - all_events).mean()), float(np.nanmax(cut_only - all_events))

    cut_fig, cut_coef, cut_bias_mean, cut_bias_max = cut_demo()
    mo.hstack([cut_fig, mo.vstack([
        mo.stat(f"{cut_coef:+.2f}", label="'Effect' of made_cut on rounds 1-2 SG, within player",
                caption="A regression coefficient with no causal meaning"),
        mo.stat(f"{cut_bias_mean:+.2f}", label="Average inflation from keeping made-cut events only",
                caption=f"Up to {cut_bias_max:+.2f} strokes per round for the weakest players"),
        mo.md(f"`skill` and `luck_r1_r2` d-separated? **{ck.dags.dsep(CUT_DAG, 'skill', 'luck_r1_r2')}**. "
              f"Given `made_cut`? **{ck.dags.dsep(CUT_DAG, 'skill', 'luck_r1_r2', ['made_cut'])}**."),
    ])], justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `made_cut` is a descendant of the outcome. Conditioning on it, by adding it to a regression or by keeping
    only made-cut events, opens `skill → score ← luck`: among players who made the cut, the weak ones needed
    luck to get there. Every weak player looks better than he is, and the gap between good and bad players shrinks.
    This is the same structure as `tickets` in Module 1, in a dataset where the collider is printed on the leaderboard.

    What is safe:

    - **Use every round, and do not condition on the cut.** Weekend rounds are missing for players who missed
      the cut, but whether they are missing depends only on rounds 1 and 2, which we observe. A likelihood over
      all observed rounds handles that correctly.
    - **A weekend indicator is fine.** Whether a *round* is round 3 or 4 is a property of the schedule. It marks
      the stronger weekend field that SG is measured against. That is why `rows` keeps weekday and weekend means
      as separate rows: the offset applies to the weekend rows only.
    - **A weekend share per event is not fine.** Average all of a player's rounds in an event into one row and
      add "share of rounds played on the weekend" as a covariate, and you have rebuilt `made_cut` under another name.
      When this notebook was built that version returned a weekend "effect" of about $+1$ stroke on approach play
      with the wrong sign, and visibly worse skill estimates.

    ## 6. Model 2: weekend field, aging and course fit

    Three additions, each from the story:

    $$
    \begin{aligned}
    \bar y_{pek} &\sim \text{Normal}\big(\theta_{pk} + \delta_k\,\text{weekend}_e + f_k(\text{age}_{pe}) + \mathbb{1}[k=\text{ott}]\;\gamma_p\,\text{premium}_{c[e]},\ \ \sigma_k/\sqrt{n}\big)\\
    f_k(\text{age}) &= a_k\,t + b_k\,t^2, \qquad t = (\text{age} - 33)/10\\
    (\theta_{p,\text{ott}}, \theta_{p,\text{app}}, \theta_{p,\text{arg}}, \theta_{p,\text{putt}}, \gamma_p) &\sim \text{MvNormal}(\cdot,\ \Sigma_{5\times5})
    \end{aligned}
    $$

    - $\delta_k$: the weekend field is stronger, so the same golf earns less SG.
    - $f_k$: a quadratic in age per category. A spline would be more flexible; with players spread over ages 22 to 46
      and three seasons each, a quadratic is what the data can support.
    - $\gamma_p$: a **varying slope**. Player $p$ gains $\gamma_p$ strokes off the tee per unit of the course's distance
      premium. It joins the skill vector, so the model can learn that long-course specialists are also good drivers in general.

    In the code the `ability` parameter is the player's level at his average observed age, and the age curve enters
    its prior mean. That is the same model as the formula, re-centred so that it samples well.

    The prior on the age curve is the one to look at before fitting.
    """)
    return


@app.cell
def _(mo):
    age_prior_sd = mo.ui.slider(0.05, 2.0, 0.05, value=0.3, label="Prior SD of the age coefficients (strokes per decade, per decade²)", show_value=True)
    age_prior_sd
    return (age_prior_sd,)


@app.cell
def _(age_prior_sd, mo, np, plt):
    def age_prior_plot(scale, seed=2):
        rng = np.random.default_rng(seed)
        ages = np.linspace(22, 46, 60); t = (ages - 33) / 10
        lin, quad = rng.normal(0, scale, 60), rng.normal(0, scale, 60)
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        for a, b in zip(lin, quad):
            ax.plot(ages, a * t + b * t**2, color="#2f6fde", lw=0.7, alpha=0.5)
        ax.axhspan(-0.5, 0.5, color="#667085", alpha=0.15)
        ax.set_ylim(-3, 3); ax.set_xlabel("Age"); ax.set_ylabel("Age effect on one category (strokes)")
        ax.set_title("60 curves from the prior", fontsize=10, loc="left")
        fig.tight_layout()
        return fig

    mo.vstack([age_prior_plot(age_prior_sd.value), mo.md(
        "Grey band: ±0.5 strokes per round in a single category, which is already the gap between an average tour "
        "player and an elite one. With SD 0.3 most prior curves stay inside the band through a player's thirties and within about a stroke at 45. With SD 2 "
        "the prior expects 45-year-olds to gain or lose several strokes a round from age alone.")])
    return


@app.cell
def _(build_skill_model, fit_skill_model, pm):
    model_full = build_skill_model(full=True)
    with model_full:
        prior_full = pm.sample_prior_predictive(draws=200, random_seed=1)
    idata_full = fit_skill_model(model_full)
    return idata_full, prior_full


@app.cell
def _(ck, idata_full, mo, np, ppc_skill, ppc_table, prior_full, y_rows):
    ppc_full = ppc_table(idata_full)

    def full_checks_text():
        prior_sd = prior_full["prior_predictive"]["y"].values[0].std(axis=(1, 2))
        text = (f"**Prior predictive.** The SD of a simulated dataset's row means has prior median {np.median(prior_sd):.2f} "
                f"(5% to 95%: {np.quantile(prior_sd, 0.05):.2f} to {np.quantile(prior_sd, 0.95):.2f}); the observed value is {y_rows.std():.2f}. "
                "The prior is generous about round-to-round noise, so the data sits at its low end. With this many rounds "
                "the noise scale is settled by the data at once; a HalfNormal(1) on σ would be a defensible tightening.")
        slope_before = ppc_skill[ppc_skill["statistic"].str.contains("slope")]
        slope_after = ppc_full[ppc_full["statistic"].str.contains("slope")]
        if not slope_after.empty and slope_after["observed"].iloc[0] != 0:
            text += (f"\n\n**Posterior predictive.** The statistic Model 1 failed now passes: p = {slope_after['p-value'].iloc[0]:.2f} "
                     f"(it was {slope_before['p-value'].iloc[0]:.3f}).")
        return text

    mo.vstack([
        mo.hstack([mo.vstack([mo.md("**Model 2: gate**"), ck.check.diagnostics(idata_full)])], justify="start"),
        mo.md(full_checks_text()),
        ppc_full,
    ])
    return


@app.cell
def _(CATS, has_truth, idata_full, mo, np, pd, plt, true_fit):
    def age_curve_plot():
        post = idata_full["posterior"]
        ages = np.linspace(22, 46, 80); t = (ages - 33) / 10
        fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.8), sharey=True)
        truth_curves = {"ott": -0.0022 * (ages - 31) ** 2, "app": 0 * ages, "arg": 0 * ages,
                        "putt": -0.0011 * np.clip(ages - 36, 0, None) ** 2}
        for k, c in enumerate(CATS):
            lin = post["age_lin"].sel(cat=c).values.ravel(); quad = post["age_quad"].sel(cat=c).values.ravel()
            curves = lin[:, None] * t + quad[:, None] * t**2
            curves = curves - curves[:, [np.argmin(np.abs(ages - 31))]]          # relative to age 31
            axes[k].fill_between(ages, np.quantile(curves, 0.055, axis=0), np.quantile(curves, 0.945, axis=0), color="#2f6fde", alpha=0.3)
            axes[k].plot(ages, curves.mean(axis=0), color="#2f6fde", lw=1.8)
            if has_truth:
                true_curve = truth_curves[c] - truth_curves[c][np.argmin(np.abs(ages - 31))]
                axes[k].plot(ages, true_curve, color="#101828", lw=1.2, ls="--")
            axes[k].axhline(0, color="#667085", lw=0.8, ls=":")
            axes[k].set_title(c, fontsize=10, loc="left"); axes[k].set_xlabel("Age")
        axes[0].set_ylabel("Strokes per round vs age 31")
        fig.tight_layout()
        return fig

    def age_numbers():
        post = idata_full["posterior"]
        lin = post["age_lin"].sel(cat="ott").values.ravel(); quad = post["age_quad"].sel(cat="ott").values.ravel()
        peak = 33 - 10 * lin / (2 * quad)
        loss = lin * (0.8 - (-0.2)) + quad * (0.8**2 - 0.2**2)      # age 41 minus age 31
        return peak, loss

    ott_peak_draws, ott_loss_draws = age_numbers()
    weekend_table = pd.DataFrame({
        "category": CATS,
        "weekend offset": idata_full["posterior"]["weekend"].mean(("chain", "draw")).values,
        "lo": idata_full["posterior"]["weekend"].quantile(0.055, ("chain", "draw")).values,
        "hi": idata_full["posterior"]["weekend"].quantile(0.945, ("chain", "draw")).values,
    }).round(3)
    mo.vstack([
        mo.md("### What the posterior says\n\n**Aging.** Band: 89% interval. Dashed: the simulator's true curve." if has_truth
              else "### What the posterior says\n\n**Aging.** Band: 89% interval."),
        age_curve_plot(),
        mo.md(f"Off the tee, the posterior puts the peak at age {np.median(ott_peak_draws):.1f} "
              f"(89% interval {np.quantile(ott_peak_draws, 0.055):.1f} to {np.quantile(ott_peak_draws, 0.945):.1f}) and the loss "
              f"between 31 and 41 at {ott_loss_draws.mean():.2f} strokes per round "
              f"({np.quantile(ott_loss_draws, 0.055):.2f} to {np.quantile(ott_loss_draws, 0.945):.2f})."
              + (" The simulator's values are a peak at 31 and a loss of 0.22." if has_truth else "")
              + " Approach and short game are flat. Putting declines late in the simulator, with a kink at 36 that a "
                "quadratic can only approximate."),
        mo.md("**Weekend field.** All four offsets are negative, as the story said: the same golf earns less SG against the players who made the cut."),
        weekend_table,
    ])
    return ott_loss_draws, ott_peak_draws


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How far to trust the age curve.** It is identified from two sources: older and younger players differ on
    average, and each player ages two years inside the sample. In the simulation both are clean, because skill is
    drawn independently of age. On real tour data the between-player part is biased by survival: the 45-year-olds
    still on tour are the ones who were exceptional at 35. That is selection on the outcome again, at the scale of
    careers. A within-player curve (player effects plus age, more seasons) is the defensible version.
    """)
    return


@app.cell
def _(CATS, correlation_summary, has_truth, idata_full, mo, np, plt, player_names, true_fit):
    fit_draws = idata_full["posterior"]["fit_slope"].stack(sample=("chain", "draw")).values      # (player, sample)
    fit_mean = fit_draws.mean(axis=1)
    longest_fit_player = str(player_names[int(np.argmax(fit_mean))])

    def fit_plot():
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        order = np.argsort(fit_mean)
        if has_truth:
            ax.errorbar(true_fit.to_numpy(), fit_mean, yerr=[fit_mean - np.quantile(fit_draws, 0.055, axis=1),
                                                             np.quantile(fit_draws, 0.945, axis=1) - fit_mean],
                        fmt="o", ms=3, color="#2f6fde", ecolor="#98a2b3", elinewidth=0.6)
            lim = np.abs(true_fit).max() * 1.1
            ax.plot([-lim, lim], [-lim, lim], color="#667085", lw=1, ls=":")
            ax.set_xlabel("True slope (0.12 × the player's distance)")
        else:
            ax.errorbar(np.arange(len(order)), fit_mean[order], yerr=[(fit_mean - np.quantile(fit_draws, 0.055, axis=1))[order],
                                                                      (np.quantile(fit_draws, 0.945, axis=1) - fit_mean)[order]],
                        fmt="o", ms=3, color="#2f6fde", ecolor="#98a2b3", elinewidth=0.6)
            ax.set_xlabel("Players, sorted")
        ax.set_ylabel("Posterior course-fit slope γ (strokes per unit premium)")
        fig.tight_layout()
        return fig

    def fit_text():
        corr = idata_full["posterior"]["chol_corr"].values[:, :, 0, 4].ravel()
        sd = idata_full["posterior"]["chol_stds"].values[:, :, 4].ravel()
        text = (f"**Course fit.** The slopes vary across players with SD {sd.mean():.3f} "
                f"(89% interval {np.quantile(sd, 0.055):.3f} to {np.quantile(sd, 0.945):.3f}). ")
        if has_truth:
            text += (f"The true SD is {true_fit.std():.3f}, and the posterior means correlate {np.corrcoef(fit_mean, true_fit)[0, 1]:.2f} with the true slopes. ")
        text += (f"The correlation between the slope and off-the-tee ability is {corr.mean():.2f} "
                 f"({np.quantile(corr, 0.055):.2f} to {np.quantile(corr, 0.945):.2f}): players who are good off the tee tend "
                 "to gain more at courses that reward length. A slope of 0.1 is worth 0.1 strokes per round, 0.4 per "
                 "tournament, at a course one SD above average in distance premium, and costs the same at a course one SD below.")
        return text

    corr_full = correlation_summary(idata_full)
    mo.vstack([mo.hstack([fit_plot(), mo.md(fit_text())], justify="start", gap=2, widths=[1, 1.2])])
    return corr_full, fit_draws, longest_fit_player


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. From posterior to prediction

    A skill model earns its keep when it prices a bet. Everything needed is in the posterior: each player's
    ability vector, his course-fit slope, and the round-to-round noise.

    For a matchup over $R$ rounds, with total ability $A_p = \sum_k \theta_{pk} + \gamma_p \cdot \text{premium}$
    and per-round noise $S = \sqrt{\sum_k \sigma_k^2}$,

    $$ P(\text{A beats B}) = E_{\text{posterior}}\left[\Phi\!\left(\frac{R\,(A_A - A_B)}{S\sqrt{2R}}\right)\right]. $$

    The expectation over the posterior matters. Plugging in posterior means gives an overconfident price for a
    player with few rounds.
    """)
    return


@app.cell
def _(idata_full, mo, np, player_names):
    ability_draws = idata_full["posterior"]["ability"].stack(sample=("chain", "draw")).values      # (player, cat, sample)
    sigma_draws = idata_full["posterior"]["sigma"].stack(sample=("chain", "draw")).values          # (cat, sample)
    round_noise_draws = np.sqrt((sigma_draws**2).sum(axis=0))
    ranked_players = [str(name) for name in player_names[np.argsort(-ability_draws.sum(axis=1).mean(axis=1))]]
    matchup_a = mo.ui.dropdown(ranked_players, value=ranked_players[0], label="Player A")
    matchup_b = mo.ui.dropdown(ranked_players, value=ranked_players[1], label="Player B")
    matchup_premium = mo.ui.slider(-2, 2, 0.25, value=0.0, label="Course distance premium (SD units)", show_value=True)
    matchup_rounds = mo.ui.radio({"One round": 1, "72 holes": 4}, value="One round", label="Length", inline=True)
    mo.hstack([matchup_a, matchup_b, matchup_premium, matchup_rounds], justify="start", gap=2)
    return ability_draws, matchup_a, matchup_b, matchup_premium, matchup_rounds, ranked_players, round_noise_draws


@app.cell
def _(SG, ability_draws, fit_draws, has_truth, matchup_a, matchup_b, matchup_premium, matchup_rounds, mo, np,
      player_names, player_rounds, round_noise_draws, st, true_ability, true_fit, truth):
    true_round_noise = float(np.sqrt(sum(truth["noise_sd"][c] ** 2 for c in SG))) if has_truth else None

    def matchup_probability(name_a, name_b, premium=0.0, n_rounds=1):
        a = int(np.flatnonzero(player_names == name_a)[0]); b = int(np.flatnonzero(player_names == name_b)[0])
        gap = (ability_draws[a].sum(axis=0) - ability_draws[b].sum(axis=0)) + (fit_draws[a] - fit_draws[b]) * premium
        return float(st.norm.cdf(n_rounds * gap / (round_noise_draws * np.sqrt(2 * n_rounds))).mean()), gap

    def true_matchup_probability(name_a, name_b, premium=0.0, n_rounds=1):
        if not has_truth:
            return None
        gap = (true_ability.loc[name_a].sum() - true_ability.loc[name_b].sum()) + (true_fit[name_a] - true_fit[name_b]) * premium
        return float(st.norm.cdf(n_rounds * gap / (true_round_noise * np.sqrt(2 * n_rounds))))

    def matchup_card():
        name_a, name_b = matchup_a.value, matchup_b.value
        prob, gap = matchup_probability(name_a, name_b, matchup_premium.value, matchup_rounds.value)
        true_prob = true_matchup_probability(name_a, name_b, matchup_premium.value, matchup_rounds.value)
        plug_in = float(st.norm.cdf(matchup_rounds.value * gap.mean() / (round_noise_draws.mean() * np.sqrt(2 * matchup_rounds.value))))
        rounds_a = int(player_rounds[np.flatnonzero(player_names == name_a)[0]]); rounds_b = int(player_rounds[np.flatnonzero(player_names == name_b)[0]])
        return mo.hstack([
            mo.stat(f"{prob:.1%}", label=f"P({name_a} beats {name_b})", caption=f"Fair decimal odds {1 / max(prob, 1e-6):.2f}"),
            mo.stat(f"{plug_in:.1%}", label="Plug-in (posterior means only)", caption="Ignores uncertainty about skill"),
            mo.stat(f"{true_prob:.1%}" if true_prob is not None else "unknown", label="True probability", caption="From the simulator's answer key"),
            mo.stat(f"{gap.mean():+.2f}", label="Ability gap, strokes per round",
                    caption=f"89%: {np.quantile(gap, 0.055):+.2f} to {np.quantile(gap, 0.945):+.2f} · rounds: {rounds_a} vs {rounds_b}"),
        ], justify="start", gap=2)

    matchup_card()
    return matchup_probability, true_matchup_probability, true_round_noise


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Even the best player on the board beats the second best barely more than half the time over one round.
    Set Player B to someone far down the list and the single-round number still sits well short of certainty:
    golf's noise is large next to its skill gaps. Slide the distance premium and watch a matchup between a long-course
    specialist and a short-course specialist change sides.

    ### A tournament

    Simulate 72 holes for a field many times, each time with a fresh draw of every player's ability from the
    posterior, and count wins. No cut is simulated; all players play four rounds.
    """)
    return


@app.cell
def _(mo):
    field_size = mo.ui.slider(20, 150, 10, value=60, label="Field: top N players by posterior ability", show_value=True)
    field_premium = mo.ui.slider(-2, 2, 0.25, value=1.0, label="Course distance premium", show_value=True)
    mo.hstack([field_size, field_premium], justify="start", gap=2)
    return field_premium, field_size


@app.cell
def _(SG, ability_draws, field_premium, field_size, fit_draws, has_truth, mo, np, pd, player_names, ranked_players,
      round_noise_draws, true_ability, true_fit, true_round_noise):
    def simulate_tournament(n_field, premium, n_sims=4000, seed=7):
        rng = np.random.default_rng(seed)
        field = np.array([int(np.flatnonzero(player_names == name)[0]) for name in ranked_players[:n_field]])
        draw = rng.integers(ability_draws.shape[-1], size=n_sims)
        ability = ability_draws[field].sum(axis=1)[:, draw] + fit_draws[field][:, draw] * premium        # (field, sim)
        score = 4 * ability + 2 * round_noise_draws[draw] * rng.normal(size=ability.shape)
        rank = (-score).argsort(axis=0).argsort(axis=0)
        table = pd.DataFrame({"player": player_names[field], "win": (rank == 0).mean(axis=1), "top 5": (rank < 5).mean(axis=1)})
        if has_truth:
            true_total = (true_ability.to_numpy().sum(axis=1) + true_fit.to_numpy() * premium)[field]
            true_score = 4 * true_total[:, None] + 2 * true_round_noise * rng.normal(size=ability.shape)
            true_rank = (-true_score).argsort(axis=0).argsort(axis=0)
            table["true win"] = (true_rank == 0).mean(axis=1)
            table["true top 5"] = (true_rank < 5).mean(axis=1)
        return table.sort_values("win", ascending=False).reset_index(drop=True)

    tournament_table = simulate_tournament(field_size.value, field_premium.value)
    mo.vstack([
        tournament_table.head(10).round(3),
        mo.md(f"The model's favourite wins {tournament_table['win'].iloc[0]:.1%} of simulated tournaments"
              + (f" (true value {tournament_table['true win'].iloc[0]:.1%})" if has_truth else "")
              + f", and the top ten together win {tournament_table['win'].head(10).sum():.0%}. "
              + (f"Across the field the model's win probabilities correlate {np.corrcoef(tournament_table['win'], tournament_table['true win'])[0, 1]:.2f} with the true ones. " if has_truth else "")
              + "Fair decimal odds are one over the win probability."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Everything in Sections 1 to 7 is prediction. "Skill" is a summary of what a player has done in the conditions
    he has played in. For golf that reads almost like a causal quantity, because the player hits every shot alone
    and tee times are close to random. The next case has neither property.

    ## 8. Crossed effects on real data: quarterback and head coach

    **Query.** A front office asks: *how much of our passing offense is the quarterback, and how much is the head coach?*
    The decision behind it is real money: pay the quarterback, or keep the coach and draft a replacement.

    The data is real: every regular-season dropback from 2022 to 2024 for quarterbacks with at least 150 dropbacks
    (`ck.nfl.qb_dropbacks`), aggregated to QB-games as in Module 2. `coach` is the head coach of the offense, who is
    not always the play-caller.

    The model adds one crossed term to Module 2's:

    $$
    \bar y_g \sim \text{Normal}\big(\mu + q_{j[g]} + c_{h[g]} + d_{k[g]},\ \sigma/\sqrt{n_g}\big), \quad
    q_j \sim \text{Normal}(0, \tau_q),\ c_h \sim \text{Normal}(0, \tau_c),\ d_k \sim \text{Normal}(0, \tau_d).
    $$

    Quarterbacks and coaches are **crossed**, not nested: a QB can play for several coaches and a coach can have
    several QBs. Whether the data can tell $q$ from $c$ depends entirely on how often that happens.
    """)
    return


@app.cell
def _(ck, mo, np, nx, pd, plt):
    def load_nfl_games():
        plays = ck.nfl.qb_dropbacks([2022, 2023, 2024], min_dropbacks=150)
        g = (plays.groupby(["passer_player_id", "passer_player_name", "game_id", "season", "posteam", "defteam", "coach"], as_index=False)
             .agg(epa_mean=("epa", "mean"), n=("epa", "size")).rename(columns={"passer_player_name": "qb"}))
        return g[g["n"] >= 5].reset_index(drop=True)

    nfl_games = load_nfl_games()
    nfl_pairs = nfl_games.groupby(["qb", "coach"], as_index=False).agg(dropbacks=("n", "sum"), games=("n", "size"))
    coaches_per_qb = nfl_pairs.groupby("qb")["coach"].nunique()
    qbs_per_coach = nfl_pairs.groupby("coach")["qb"].nunique()
    main_coach = nfl_pairs.sort_values("dropbacks").groupby("qb").tail(1).set_index("qb")["coach"]

    def pairing_graph():
        graph = nx.Graph()
        graph.add_nodes_from([("qb:" + q) for q in coaches_per_qb.index], kind="qb")
        graph.add_nodes_from([("coach:" + c) for c in qbs_per_coach.index], kind="coach")
        graph.add_edges_from([("qb:" + q, "coach:" + c) for q, c in zip(nfl_pairs["qb"], nfl_pairs["coach"])])
        components = sorted(nx.connected_components(graph), key=len, reverse=True)
        pos = nx.spring_layout(graph, seed=3, k=0.35)
        fig, ax = plt.subplots(figsize=(8.5, 5))
        nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#98a2b3", width=0.8)
        qb_nodes = [n for n in graph if n.startswith("qb:")]
        nx.draw_networkx_nodes(graph, pos, nodelist=qb_nodes, node_size=28, ax=ax,
                               node_color=["#2f6fde" if coaches_per_qb[n[3:]] > 1 else "#b9d0f7" for n in qb_nodes])
        nx.draw_networkx_nodes(graph, pos, nodelist=[n for n in graph if n.startswith("coach:")], node_size=40,
                               node_color="#d9822b", node_shape="s", ax=ax)
        ax.set_title("Who played for whom. Squares: head coaches. Dark blue: QBs with 2+ coaches. Pale blue: one coach only.",
                     fontsize=9, loc="left")
        ax.axis("off"); fig.tight_layout()
        return fig, [len(c) for c in components], components

    pairing_fig, component_sizes, pairing_components = pairing_graph()
    isolated_pairs = [sorted(n.split(":", 1)[1] for n in comp) for comp in pairing_components if len(comp) == 2]
    mo.vstack([
        mo.hstack([
            mo.stat(f"{len(coaches_per_qb)}", label="Quarterbacks"),
            mo.stat(f"{len(qbs_per_coach)}", label="Head coaches"),
            mo.stat(f"{int((coaches_per_qb == 1).sum())}", label="QBs seen under one coach only"),
            mo.stat(f"{len(component_sizes)}", label="Connected components", caption=f"Sizes: {component_sizes}"),
        ], justify="start", gap=2),
        pairing_fig,
    ])
    return coaches_per_qb, isolated_pairs, main_coach, nfl_games, qbs_per_coach


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model, then identify

    Before estimating anything, ask the Module 1 question of each quantity the front office wants. Take the head
    coach's effect on EPA. Here is a minimal DAG for how a QB-game's EPA comes about.
    """)
    return


@app.cell
def _(ck, mo):
    NFL_DAG = [("front_office", "qb"), ("front_office", "coach"), ("front_office", "roster"), ("coach", "qb"),
               ("qb", "epa"), ("coach", "epa"), ("roster", "epa"), ("defense", "epa")]
    NFL_LATENT = ["front_office", "roster"]

    def identification_table():
        lines = ["| Target | Adjust for | Backdoor criterion |", "|---|---|---|"]
        for treatment, adjust in [("coach", []), ("coach", ["qb"]), ("coach", ["defense"]), ("qb", ["coach"]), ("qb", ["coach", "defense"])]:
            valid = ck.dags.is_valid_backdoor_set(NFL_DAG, treatment, "epa", adjust)
            lines.append(f"| effect of `{treatment}` on `epa` | {', '.join(adjust) or 'nothing'} | {'satisfied' if valid else '**fails**'} |")
        return "\n".join(lines)

    mo.vstack([
        ck.dags.draw(NFL_DAG, latent=NFL_LATENT, treatment="coach", outcome="epa", figsize=(8.5, 4)),
        mo.md(identification_table()),
        mo.md("No set of observed variables satisfies the backdoor criterion for either effect. `front_office` and `roster` "
              "are latent, and `coach ← front_office → roster → epa` stays open whatever we adjust for. Adjusting for `qb` "
              "when the target is the coach also blocks part of the coach's effect, since coaches choose and develop their quarterbacks. "
              "So the honest label for what follows is **Estimate: a descriptive decomposition**. The crossed model will "
              "split EPA into a part that travels with the quarterback and a part that travels with the coach. Reading those parts "
              "as effects needs assumptions the DAG says we cannot check, and Section 9 spells them out."),
    ])
    return


@app.cell
def _(nfl_games, np, pd, pm):
    nfl_qb_idx, nfl_qb_names = pd.factorize(nfl_games["qb"], sort=True)
    nfl_coach_idx, nfl_coach_names = pd.factorize(nfl_games["coach"], sort=True)
    nfl_def_idx, nfl_def_names = pd.factorize(nfl_games["defteam"], sort=True)
    nfl_y = nfl_games["epa_mean"].to_numpy()
    nfl_inv_sqrt_n = 1 / np.sqrt(nfl_games["n"].to_numpy())

    def build_crossed_model(with_coach=True):
        coords = {"qb": nfl_qb_names, "coach": nfl_coach_names, "defense": nfl_def_names, "game": np.arange(len(nfl_games))}
        with pm.Model(coords=coords) as model:
            mu = pm.Normal("mu", 0, 0.2)
            tau_qb = pm.HalfNormal("tau_qb", 0.15)
            qb_effect = pm.Deterministic("qb_effect", tau_qb * pm.Normal("z_qb", 0, 1, dims="qb"), dims="qb")
            tau_def = pm.HalfNormal("tau_def", 0.1)
            defense_effect = pm.Deterministic("defense_effect", tau_def * pm.Normal("z_def", 0, 1, dims="defense"), dims="defense")
            location = mu + qb_effect[nfl_qb_idx] + defense_effect[nfl_def_idx]
            if with_coach:
                tau_coach = pm.HalfNormal("tau_coach", 0.15)
                coach_effect = pm.Deterministic("coach_effect", tau_coach * pm.Normal("z_coach", 0, 1, dims="coach"), dims="coach")
                location = location + coach_effect[nfl_coach_idx]
            sigma_play = pm.HalfNormal("sigma_play", 1.5)
            pm.Normal("y", location, sigma_play * nfl_inv_sqrt_n, observed=nfl_y, dims="game")
        return model

    def fit_crossed_model(model, seed=4):
        with model:
            idata = pm.sample(draws=4000, tune=1500, chains=4, random_seed=seed, progressbar=False, target_accept=0.95)
            idata.update(pm.sample_posterior_predictive(idata.isel(draw=slice(None, None, 4)), random_seed=seed, progressbar=False))
        return idata

    return build_crossed_model, fit_crossed_model, nfl_coach_idx, nfl_coach_names, nfl_qb_names, nfl_y


@app.cell
def _(build_crossed_model, fit_crossed_model, pm):
    model_crossed = build_crossed_model(with_coach=True)
    with model_crossed:
        prior_crossed = pm.sample_prior_predictive(draws=500, random_seed=1)
    idata_qb_only = fit_crossed_model(build_crossed_model(with_coach=False))
    idata_crossed = fit_crossed_model(model_crossed)
    return idata_crossed, idata_qb_only, prior_crossed


@app.cell
def _(ck, idata_crossed, idata_qb_only, mo, nfl_coach_idx, nfl_coach_names, nfl_y, np, pd, prior_crossed, st):
    def crossed_ppc(idata):
        replicated = idata["posterior_predictive"]["y"].stack(sample=("chain", "draw")).values           # (game, sample)
        coach_map = np.zeros((len(nfl_coach_names), len(nfl_y)))
        coach_map[nfl_coach_idx, np.arange(len(nfl_y))] = 1 / np.bincount(nfl_coach_idx)[nfl_coach_idx]
        records = []
        for name, stat in [("Excess kurtosis of game means", lambda y: st.kurtosis(y, axis=0)),
                           ("SD of head-coach averages", lambda y: (coach_map @ y).std(axis=0))]:
            rep, obs = stat(replicated), stat(nfl_y[:, None])[0]
            records.append({"statistic": name, "observed": obs, "replicated 5%": np.quantile(rep, 0.05),
                            "replicated 95%": np.quantile(rep, 0.95), "p-value": (rep >= obs).mean()})
        return pd.DataFrame(records).round(3)

    def crossed_prior_text():
        team = (prior_crossed["prior"]["qb_effect"].values[0][:, :1] + prior_crossed["prior"]["coach_effect"].values[0][:, :1]).ravel()
        return (f"**Prior predictive.** The prior for one QB-plus-coach pairing has SD {team.std():.2f} EPA/play and puts "
                f"{(np.abs(team) > 0.3).mean():.0%} of pairings outside ±0.30, the plausible band from Module 2. "
                "The same scale is used for quarterbacks and coaches, so the prior does not decide who matters more.")

    mo.vstack([
        mo.md(crossed_prior_text()),
        mo.hstack([
            mo.vstack([mo.md("**QB only: gate**"), ck.check.diagnostics(idata_qb_only)]),
            mo.vstack([mo.md("**QB + coach: gate**"), ck.check.diagnostics(idata_crossed)]),
        ], justify="start", gap=1),
        mo.md("**Posterior predictive, QB + coach.**"), crossed_ppc(idata_crossed),
        mo.md("The crossed model needed 4,000 draws per chain and `target_accept=0.95`: τ for coaches is weakly "
              "identified and mixes slowly. Slow mixing on a variance parameter is itself a hint about identification."),
    ])
    return


@app.cell
def _(idata_crossed, idata_qb_only, main_coach, coaches_per_qb, mo, nfl_coach_names, nfl_qb_names, np, pd, qbs_per_coach):
    qb_effect_draws = idata_crossed["posterior"]["qb_effect"].stack(sample=("chain", "draw")).values
    coach_effect_draws = idata_crossed["posterior"]["coach_effect"].stack(sample=("chain", "draw")).values
    qb_only_sd = idata_qb_only["posterior"]["qb_effect"].std(("chain", "draw")).values

    def separation_table():
        records = []
        for i, name in enumerate(nfl_qb_names):
            coach = main_coach[name]; j = int(np.flatnonzero(nfl_coach_names == coach)[0])
            records.append({
                "qb": name, "main coach": coach, "coaches": int(coaches_per_qb[name]), "coach_qbs": int(qbs_per_coach[coach]),
                "qb effect": qb_effect_draws[i].mean(), "coach effect": coach_effect_draws[j].mean(),
                "sd(qb)": qb_effect_draws[i].std(), "sd(qb), QB-only model": qb_only_sd[i],
                "sd(qb + coach)": (qb_effect_draws[i] + coach_effect_draws[j]).std(),
                "corr(qb, coach)": np.corrcoef(qb_effect_draws[i], coach_effect_draws[j])[0, 1],
            })
        return pd.DataFrame(records)

    separation = separation_table()

    def variance_text():
        post = idata_crossed["posterior"]
        tq, tc = post["tau_qb"].values.ravel(), post["tau_coach"].values.ravel()
        tq_only = idata_qb_only["posterior"]["tau_qb"].values.ravel()
        return (f"**Variance components.** QB-only model: τ_qb = {tq_only.mean():.3f}. Crossed model: τ_qb = {tq.mean():.3f} "
                f"(89% interval {np.quantile(tq, 0.055):.3f} to {np.quantile(tq, 0.945):.3f}) and τ_coach = {tc.mean():.3f} "
                f"({np.quantile(tc, 0.055):.3f} to {np.quantile(tc, 0.945):.3f}). The coach interval nearly reaches zero. "
                f"The posterior correlation between the two τ's is {np.corrcoef(tq, tc)[0, 1]:.2f}: variance the model gives "
                "to coaches it takes from quarterbacks.")

    mo.vstack([
        mo.md("### Estimate: what the posterior separates\n\n" + variance_text()),
        mo.md("The table is sorted by the posterior correlation between each QB's effect and his main coach's effect. "
              "Scroll it, then pick a quarterback below."),
        mo.ui.table(separation.sort_values("corr(qb, coach)").round(3), page_size=8, selection=None),
    ])
    return coach_effect_draws, qb_effect_draws, separation


@app.cell
def _(mo, nfl_qb_names):
    crossed_pick = mo.ui.dropdown(sorted(nfl_qb_names.tolist()), value="J.Goff", label="Quarterback")
    crossed_pick
    return (crossed_pick,)


@app.cell
def _(coach_effect_draws, crossed_pick, main_coach, mo, nfl_coach_names, nfl_qb_names, np, plt, qb_effect_draws, separation):
    def joint_plot(name):
        i = int(np.flatnonzero(nfl_qb_names == name)[0]); coach = main_coach[name]
        j = int(np.flatnonzero(nfl_coach_names == coach)[0])
        row = separation.set_index("qb").loc[name]
        qb_draws, coach_draws = qb_effect_draws[i], coach_effect_draws[j]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
        axes[0].scatter(qb_draws[::8], coach_draws[::8], s=4, alpha=0.3, color="#2f6fde")
        axes[0].set_xlabel(f"{name} effect (EPA/play)"); axes[0].set_ylabel(f"{coach} effect (EPA/play)")
        axes[0].set_title(f"Joint posterior, correlation {row['corr(qb, coach)']:.2f}", fontsize=10, loc="left")
        bins = np.linspace(-0.25, 0.35, 70)
        axes[1].hist(qb_draws, bins=bins, alpha=0.6, color="#2f6fde", density=True, label="QB effect")
        axes[1].hist(coach_draws, bins=bins, alpha=0.6, color="#d9822b", density=True, label="Coach effect")
        axes[1].hist(qb_draws + coach_draws, bins=bins, histtype="step", color="#101828", lw=1.6, density=True, label="QB + coach")
        axes[1].set_yticks([]); axes[1].set_xlabel("EPA/play"); axes[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        return mo.hstack([fig, mo.vstack([
            mo.stat(f"{row['sd(qb + coach)']:.3f}", label="Posterior SD of the pairing (QB + coach)"),
            mo.stat(f"{row['sd(qb)']:.3f}", label="Posterior SD of the QB effect alone",
                    caption=f"Was {row['sd(qb), QB-only model']:.3f} in the QB-only model"),
            mo.stat(f"{int(row['coaches'])} and {int(row['coach_qbs'])}", label="Coaches he played for, and QBs his main coach used"),
        ])], justify="start", gap=2)

    joint_plot(crossed_pick.value)
    return


@app.cell
def _(idata_crossed, isolated_pairs, mo, np, separation):
    def separation_text():
        post = idata_crossed["posterior"]
        tq, tc = post["tau_qb"].values.ravel(), post["tau_coach"].values.ravel()
        prior_share = float((tq**2 / (tq**2 + tc**2)).mean())
        one = separation[separation["coaches"] == 1]; many = separation[separation["coaches"] > 1]
        lines = [
            f"- Quarterbacks seen under **one** coach: average posterior correlation with that coach's effect "
            f"{one['corr(qb, coach)'].mean():.2f}; SD of the QB effect {one['sd(qb)'].mean():.3f}, against "
            f"{one['sd(qb), QB-only model'].mean():.3f} in the QB-only model.",
            f"- Quarterbacks seen under **two or more**: average correlation {many['corr(qb, coach)'].mean():.2f}; SD of the QB effect "
            f"{many['sd(qb)'].mean():.3f}, against {many['sd(qb), QB-only model'].mean():.3f}.",
        ]
        text = ("Three patterns.\n\n**The pairing is estimated well; the split is not.** For the default pick the posterior SD of QB + coach "
                "is clearly smaller than the SD of either part, and the joint posterior is a tilted ridge: every point on it "
                "predicts the same games. By mover status:\n\n" + "\n".join(lines))
        if isolated_pairs:
            coach_name, qb_name = [n for n in isolated_pairs[0] if n not in set(separation["qb"])][0], [n for n in isolated_pairs[0] if n in set(separation["qb"])][0]
            row = separation.set_index("qb").loc[qb_name]
            share = row["qb effect"] / (row["qb effect"] + row["coach effect"])
            text += (f"\n\n**Where does the split come from when the data has none?** {qb_name} and {coach_name} form a component "
                     f"of their own: he has played for no one else in these seasons and {coach_name} has started no one else with 150 dropbacks. "
                     f"Nothing in the data can divide their joint success. The model divides it anyway: {share:.0%} to the quarterback. "
                     f"That number is $\\tau_q^2 / (\\tau_q^2 + \\tau_c^2)$, whose posterior mean is {prior_share:.0%}. It is the league-wide ratio of "
                     "QB to coach variance, learned from *other* pairings and applied here by the exchangeability assumption in the prior. "
                     "It is a reasonable default and it is not evidence about this pair.")
        text += ("\n\n**Adding the coach made the estimates for one-coach quarterbacks less certain, and that is correct.** The QB-only model was "
                 "confident because it assumed the coach contributes nothing. Its narrower intervals answered an easier question.")
        return text

    mo.md(separation_text())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Refute: what would it take for the split to be right?

    There is no answer key for real coaches. So simulate a league where there is one, fit the same additive model,
    and vary the two things the DAG says matter: how often quarterbacks change coaches, and how strongly good
    quarterbacks end up with good coaches (the `front_office` arrow). Movers go to a random new coach. The estimator
    is given the true variance components, so any failure is one of identification, not of estimation.
    """)
    return


@app.cell
def _(mo):
    sim_move_share = mo.ui.slider(0.0, 1.0, 0.05, value=0.55, label="Share of QBs who play for two coaches", show_value=True)
    sim_matching = mo.ui.slider(0.0, 0.9, 0.1, value=0.0, label="Assortative matching (good QBs with good coaches)", show_value=True)
    mo.hstack([sim_move_share, sim_matching], justify="start", gap=2)
    return sim_matching, sim_move_share


@app.cell
def _(mo, np, plt, sim_matching, sim_move_share):
    def simulate_mobility(move_share, matching, n_qb=64, n_coach=32, games=34, tau_q=0.08, tau_c=0.045, game_sd=0.24, n_seeds=8):
        results = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            q = rng.normal(0, tau_q, n_qb); c = rng.normal(0, tau_c, n_coach)
            qb_order = np.argsort(matching * q / tau_q + np.sqrt(1 - matching**2) * rng.normal(size=n_qb))
            home = np.empty(n_qb, dtype=int); home[qb_order] = np.repeat(np.argsort(c), n_qb // n_coach)
            mover = rng.uniform(size=n_qb) < move_share
            second = (home + 1 + rng.integers(n_coach - 1, size=n_qb)) % n_coach
            qi = np.r_[np.arange(n_qb), np.flatnonzero(mover)]
            cj = np.r_[home, second[mover]]
            g = np.r_[np.where(mover, games / 2, games), np.full(mover.sum(), games / 2)]
            y = q[qi] + c[cj] + rng.normal(0, game_sd / np.sqrt(g))
            design = np.zeros((len(qi), n_qb + n_coach))
            design[np.arange(len(qi)), qi] = 1; design[np.arange(len(qi)), n_qb + cj] = 1
            weight = g / game_sd**2
            precision = design.T @ (design * weight[:, None]) + np.diag(np.r_[np.full(n_qb, tau_q**-2), np.full(n_coach, tau_c**-2)])
            estimate = np.linalg.solve(precision, design.T @ (weight * y))
            q_hat, c_hat = estimate[:n_qb], estimate[n_qb:]
            home_qb_skill = np.array([q[home == k].mean() for k in range(n_coach)])
            results.append([np.corrcoef(q_hat, q)[0, 1], np.corrcoef(c_hat, c)[0, 1], np.corrcoef(c_hat, home_qb_skill)[0, 1],
                            np.sqrt(np.mean((c_hat - c) ** 2)) / tau_c])
        return np.mean(results, axis=0)

    def mobility_plot():
        qb_corr, coach_corr, contamination, coach_rmse = simulate_mobility(sim_move_share.value, sim_matching.value)
        fig, ax = plt.subplots(figsize=(7, 2.6))
        labels = ["QB estimate vs true QB effect", "Coach estimate vs true coach effect", "Coach estimate vs his QBs' true skill"]
        ax.barh(labels, [qb_corr, coach_corr, contamination], color=["#2f6fde", "#d9822b", "#101828"])
        ax.set_xlim(-0.2, 1); ax.axvline(0, color="#667085", lw=0.8); ax.invert_yaxis(); ax.set_xlabel("Correlation (mean of 8 simulated leagues)")
        fig.tight_layout()
        return mo.hstack([fig, mo.stat(f"{coach_rmse:.2f}", label="Coach RMSE, in units of the true coach SD",
                                       caption="1.00 is what you get by guessing zero for every coach")], justify="start", gap=2)

    mobility_plot()
    return (simulate_mobility,)


@app.cell
def _(mo, simulate_mobility):
    def mobility_text():
        none = simulate_mobility(0.0, 0.0); real = simulate_mobility(0.55, 0.0); everyone = simulate_mobility(1.0, 0.0)
        matched = simulate_mobility(0.55, 0.6)
        return rf"""
    Read the black bar first. It asks whether the *coach* estimate is tracking the skill of the quarterbacks he happened to have.

    | Setting | Coach est. vs true coach | Coach est. vs his QBs' skill | Coach RMSE / true SD |
    |---|---|---|---|
    | No QB ever changes coach, no matching | {none[1]:.2f} | {none[2]:.2f} | {none[3]:.2f} |
    | 55% change coach (about the NFL sample), no matching | {real[1]:.2f} | {real[2]:.2f} | {real[3]:.2f} |
    | Every QB plays for two coaches, no matching | {everyone[1]:.2f} | {everyone[2]:.2f} | {everyone[3]:.2f} |
    | 55% change coach, matching 0.6 | {matched[1]:.2f} | {matched[2]:.2f} | {matched[3]:.2f} |

    With no movement the coach estimate tracks his quarterbacks' skill ({none[2]:.2f}) more closely than it tracks his own
    effect ({none[1]:.2f}). Movement helps: at about the NFL's rate over three seasons the contamination falls to {real[2]:.2f},
    and it does not reach zero even when every quarterback plays for two coaches.
    Matching does something worse than add noise. Under matching the coach estimates look *more* accurate,
    because good coaches really do have good quarterbacks. The black bar is back where it was with no movement at all,
    and the model cannot say whether a coach's number reflects him or the talent he was handed, or what either would do
    with a different partner. And this simulation is kind: movers go to a random coach, effects are additive,
    and nothing else changes when a quarterback moves.
    """

    mo.md(mobility_text())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. What "separating QB from coach" can and cannot mean

    | Reading | Claim | What it needs | Status here |
    |---|---|---|---|
    | Description | "EPA that travelled with Goff across his games was +x; with Campbell, +y." | The model fits. | Supported for the **pairing**. The split is prior-driven for anyone who has not moved. |
    | Prediction | "A new pairing of QB $j$ with coach $h$ will produce $q_j + c_h$." | Additivity (no QB-coach interaction), stable effects. | Plausible as a first guess. Untested: few pairings are ever observed twice. |
    | Causal | "Replacing the coach would change this QB's EPA by $c_{h'} - c_h$." | All of the above, **plus** moves that are unrelated to anything else that drives EPA. | Not identified (Section 8). |

    The causal row is where sports arguments live, so be exact about the assumption. In the econometrics of worker and
    firm effects it is called **exogenous mobility**: who moves, and where, must be independent of the unexplained part
    of the outcome. In the NFL:

    - Quarterbacks move **because** of performance: they are benched, traded after a decline, or signed after a breakout.
      A QB who moves after a lucky season regresses under the next coach, and the model bills the new coach for it.
    - Coaches are fired after bad quarterback play. The replacement inherits a team bad enough to fire a coach, and usually a new quarterback.
    - The roster moves with both. A new coach brings coordinators and a scheme; a new QB often arrives with a rebuilt line.
      Those are the latent `roster` and `front_office` nodes, and the model has nowhere to put them except $q$ and $c$.
    - The pairing graph has several components. A comparison of two coaches in different components is not informed by any data.

    None of this says the crossed model is useless. It says its outputs are **description unless you defend a causal
    structure**, which was Module 1's rule for regression coefficients, now applied to random effects. A defence would
    look like a design: coaching changes forced by something unrelated to the offense, quarterbacks moved by injury to the
    starter, or measured roster quality with a DAG that justifies adjusting for it. The quasi-experimental modules build
    those designs, and Module 12 shows how to say how wrong the split could be.

    ## 10. Exercises

    ### Exercise 1 · Regress a hot putter
    A rookie has gained 1.2 strokes per round putting over his first **12 rounds**. Using the posterior means of
    τ and σ for putting from `idata_skill` (`chol_stds` and `sigma`), what share of that should you regress toward the tour mean?
    """)
    return


@app.cell
def _():
    # TODO: a share between 0 and 1 (1 = regress all the way to the mean)
    ex1_putt_regress_share = None
    return (ex1_putt_regress_share,)


@app.cell(hide_code=True)
def _(ck, ex1_putt_regress_share, has_truth, mo, truth):
    def ex1_truth():
        if not has_truth:
            return None
        tau, sigma = truth["skill_sd"]["sg_putt"], truth["noise_sd"]["sg_putt"]
        return 1 - tau**2 / (tau**2 + sigma**2 / 12)

    mo.vstack([
        ck.check.number(ex1_putt_regress_share, ex1_truth(), tol=0.06, label="Exercise 1:"),
        ck.check.hint("Putting is the fourth category. `w = tau**2 / (tau**2 + sigma**2 / 12)` is the weight on his own rounds; the answer is `1 - w`."),
        ck.check.solution("""
    tau_putt = float(idata_skill["posterior"]["chol_stds"].mean(("chain", "draw"))[3])
    sigma_putt = float(idata_skill["posterior"]["sigma"].sel(cat="putt").mean())
    ex1_putt_regress_share = 1 - tau_putt**2 / (tau_putt**2 + sigma_putt**2 / 12)
    """, notes="Close to 60%: expect about +0.5 from him, not +1.2. The checker compares with the share implied by the "
               "simulator's true τ and σ. Repeat for off the tee and the share drops to about 30%, which is why "
               "driving numbers stabilise first."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Are good drivers good iron players?
    From `idata_full`, give the 89% interval for the correlation between off-the-tee and approach ability.
    The correlation matrix is `idata_full["posterior"]["chol_corr"]`; off the tee is index 0 and approach is index 1.
    """)
    return


@app.cell
def _():
    # TODO: lower and upper end of the 89% interval
    ex2_corr_lo, ex2_corr_hi = None, None
    return ex2_corr_hi, ex2_corr_lo


@app.cell(hide_code=True)
def _(ck, ex2_corr_hi, ex2_corr_lo, has_truth, mo, np, true_ability):
    mo.vstack([
        ck.check.interval(ex2_corr_lo, ex2_corr_hi, float(np.corrcoef(true_ability["ott"], true_ability["app"])[0, 1]) if has_truth else None,
                          label="Exercise 2:", max_width=0.4),
        ck.check.hint("`r = idata_full['posterior']['chol_corr'].values[:, :, 0, 1].ravel()`, then `np.quantile(r, [0.055, 0.945])`."),
        ck.check.solution("""
    r_ott_app = idata_full["posterior"]["chol_corr"].values[:, :, 0, 1].ravel()
    ex2_corr_lo, ex2_corr_hi = np.quantile(r_ott_app, [0.055, 0.945])
    """, notes="The checker uses the correlation of true abilities among the players in the model, which differs a little "
               "from the 0.45 the simulator draws skills with (that is a population value, and age effects are part of ability). "
               "With about 160 players a correlation is known to roughly ±0.13 however many rounds each one plays: the sample "
               "size for a between-player correlation is the number of players."),
    ])
    return


@app.cell
def _(mo, ranked_players):
    mo.md(rf"""
    ### Exercise 3 · Price a matchup
    Over **one round** at a neutral course (distance premium 0), what is the probability that **{ranked_players[0]}**
    beats **{ranked_players[4]}**? They are first and fifth in `ranked_players`. Average the probability over the posterior
    draws; `matchup_probability(name_a, name_b, premium, n_rounds)` returns `(probability, gap_draws)` if you want to check your own code against it.
    """)
    return


@app.cell
def _():
    # TODO: a probability between 0 and 1
    ex3_matchup_prob = None
    return (ex3_matchup_prob,)


@app.cell(hide_code=True)
def _(ck, ex3_matchup_prob, has_truth, matchup_probability, mo, ranked_players, true_matchup_probability):
    mo.vstack([
        ck.check.number(ex3_matchup_prob, true_matchup_probability(ranked_players[0], ranked_players[4]) if has_truth else None,
                        tol=0.04, label="Exercise 3:"),
        mo.md(f"The notebook's own model answer is `{matchup_probability(ranked_players[0], ranked_players[4])[0]:.3f}`. The checker compares with the simulator's truth."),
        ck.check.hint("Total ability per draw: `ability_draws[p].sum(axis=0)`. Per-round noise per draw: `round_noise_draws`. "
                      "The difference of two rounds has SD `sqrt(2) * noise`."),
        ck.check.solution("""
    a = int(np.flatnonzero(player_names == ranked_players[0])[0])
    b = int(np.flatnonzero(player_names == ranked_players[4])[0])
    gap = ability_draws[a].sum(axis=0) - ability_draws[b].sum(axis=0)
    ex3_matchup_prob = st.norm.cdf(gap / (round_noise_draws * np.sqrt(2))).mean()
    """, notes="The model's favourite is a favourite, and the price is still close to a coin flip. Selecting the top-ranked player "
               "by posterior mean and then asking how good he is invites a winner's curse; partial pooling is what keeps the "
               "answer near the truth. Try the same calculation with raw means for two part-timers."),
    ])
    return


@app.cell
def _(longest_fit_player, mo):
    mo.md(rf"""
    ### Exercise 4 · Course fit in strokes
    **{longest_fit_player}** has the largest posterior course-fit slope (`longest_fit_player`). Give the 89% interval for how many
    strokes **per round** he gains off the tee at a course with distance premium $+1$ compared with a course at $-1$.
    """)
    return


@app.cell
def _():
    # TODO: lower and upper end of the 89% interval, in strokes per round
    ex4_fit_lo, ex4_fit_hi = None, None
    return ex4_fit_hi, ex4_fit_lo


@app.cell(hide_code=True)
def _(ck, ex4_fit_hi, ex4_fit_lo, has_truth, longest_fit_player, mo, true_fit):
    mo.vstack([
        ck.check.interval(ex4_fit_lo, ex4_fit_hi, float(2 * true_fit[longest_fit_player]) if has_truth else None,
                          label="Exercise 4:", max_width=0.6),
        ck.check.hint("The premium changes by 2, so the gain is `2 * fit_slope`. Select the player with `.sel(player=longest_fit_player)`."),
        ck.check.solution("""
    slope = idata_full["posterior"]["fit_slope"].sel(player=longest_fit_player).values.ravel()
    ex4_fit_lo, ex4_fit_hi = np.quantile(2 * slope, [0.055, 0.945])
    """, notes="Around half a stroke per round, two strokes per tournament, from course choice alone. He was picked for having the "
               "largest estimate, and the interval still covers the truth: the hierarchical prior has already shrunk the extreme. "
               "Rank players by raw per-player regression slopes instead and the top name's slope would be badly overstated."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · What does a decade cost off the tee?
    Using `age_lin` and `age_quad` for `cat="ott"` in `idata_full`, give the 89% interval for the change in off-the-tee
    strokes gained per round between **age 31 and age 41**. Age enters the model as $t = (\text{age} - 33)/10$.
    """)
    return


@app.cell
def _():
    # TODO: lower and upper end of the 89% interval (a loss is negative)
    ex5_age_lo, ex5_age_hi = None, None
    return ex5_age_hi, ex5_age_lo


@app.cell(hide_code=True)
def _(ck, ex5_age_hi, ex5_age_lo, has_truth, mo):
    mo.vstack([
        ck.check.interval(ex5_age_lo, ex5_age_hi, -0.22 if has_truth else None, label="Exercise 5:", max_width=0.3),
        ck.check.hint("$f(41) - f(31) = a\\,(0.8 - (-0.2)) + b\\,(0.8^2 - (-0.2)^2)$. Compute it for every draw, then take quantiles."),
        ck.check.solution("""
    post = idata_full["posterior"]
    a = post["age_lin"].sel(cat="ott").values.ravel()
    b = post["age_quad"].sel(cat="ott").values.ravel()
    loss = a * (0.8 - (-0.2)) + b * (0.8**2 - (-0.2) ** 2)
    ex5_age_lo, ex5_age_hi = np.quantile(loss, [0.055, 0.945])
    """, notes="The simulator's answer is 0.0022 × 10² = 0.22 strokes per round. The two coefficients are individually less well "
               "determined than this contrast: their errors are negatively correlated, so compute the quantity you care about "
               "draw by draw rather than combining two marginal summaries."),
    ])
    return


@app.cell
def _(isolated_pairs, mo):
    mo.md(rf"""
    ### Exercise 6 · How entangled are they?
    Real NFL data, so there is no answer key; the checker compares with the value computed from `idata_crossed`.
    Compute the posterior correlation between the effect of **J.Goff** and the effect of **Dan Campbell**
    (`qb_effect` and `coach_effect` in `idata_crossed["posterior"]`). {"They form their own component in the pairing graph." if isolated_pairs else ""}
    """)
    return


@app.cell
def _():
    # TODO: a correlation between -1 and 1
    ex6_goff_campbell_corr = None
    return (ex6_goff_campbell_corr,)


@app.cell(hide_code=True)
def _(ck, ex6_goff_campbell_corr, mo, separation):
    mo.vstack([
        ck.check.number(ex6_goff_campbell_corr, float(separation.set_index("qb").loc["J.Goff", "corr(qb, coach)"]), tol=0.03, label="Exercise 6:"),
        ck.check.hint("Flatten chains and draws for each: `post['qb_effect'].sel(qb='J.Goff').values.ravel()`, then `np.corrcoef`."),
        ck.check.solution("""
    post = idata_crossed["posterior"]
    goff = post["qb_effect"].sel(qb="J.Goff").values.ravel()
    campbell = post["coach_effect"].sel(coach="Dan Campbell").values.ravel()
    ex6_goff_campbell_corr = np.corrcoef(goff, campbell)[0, 1]
    """, notes="Strongly negative. Each draw that gives Goff more gives Campbell less, because only the sum is constrained by "
               "the data. If you report the two marginal intervals side by side you hide that. Report the pairing, or report the "
               "split together with this correlation and the sentence 'the split comes from the prior'."),
    ])
    return


@app.cell(hide_code=True)
def _(ck, mo, np, separation):
    def brief_numbers():
        row = separation.set_index("qb").loc["B.Purdy"]
        return {"qb": row["qb effect"], "coach": row["coach effect"], "corr": row["corr(qb, coach)"], "coach_name": row["main coach"],
                "sd_pair": row["sd(qb + coach)"], "sd_qb": row["sd(qb)"], "coach_qbs": int(row["coach_qbs"]),
                "pair_points": 35 * (row["qb effect"] + row["coach effect"])}

    brief = brief_numbers()
    mo.vstack([
        ck.check.brief("The general manager has a contract to decide", f"""
    The 49ers' GM has your crossed-effects table open. It says Brock Purdy's effect is **{brief['qb']:+.3f} EPA per dropback** and
    {brief['coach_name']}'s is **{brief['coach']:+.3f}**. His read: *"So about two thirds of it is the kid and a third is the coach.
    If I pay Purdy and the coach leaves, I keep two thirds of the offense. If I let Purdy walk and keep the coach, I keep a third.
    Pay the quarterback."*

    Write the half-page reply. It should (1) say what the model estimates well and give that number in points per game,
    (2) explain where the two-thirds split comes from, using the posterior correlation between the two effects,
    (3) place the GM's two "if" statements on the causal ladder and name the assumptions each needs, with one football reason
    each might fail, and (4) say what evidence would move you, including evidence already in this dataset.

    Work in new cells below. Compare with the reference after.
    """),
        mo.accordion({"Reference answer": mo.md(f"""
    **What is estimated well.** The pairing. Purdy under {brief['coach_name']} has been worth about {brief['pair_points']:+.1f} points per
    35 dropbacks relative to an average QB and coach against an average defense, with a posterior SD of
    {35 * brief['sd_pair']:.1f} points. That number is solid.

    **Where the split comes from.** The posterior correlation between Purdy's effect and his coach's is {brief['corr']:.2f}. Draws that
    credit Purdy more credit the coach less, and the data is nearly indifferent among them. Purdy has played for one head coach.
    The split in the table is the league-wide ratio of quarterback variance to coach variance, applied to this pair by assumption.
    It would have come out about the same for any successful one-coach quarterback.

    **The two "ifs" are interventions.** "Pay Purdy and the coach leaves" and "keep the coach and replace Purdy" are rung-2 claims.
    To read them off the table you need additivity (Purdy is worth the same under any coach) and moves that are unrelated to everything
    else that drives EPA. Football reasons to doubt each: this offense is built on timing throws and yards after the catch, so a
    quarterback-scheme interaction is plausible, which breaks additivity. And when a coach leaves, the play-caller, the scheme and
    often the skill players change with him, so "the coach leaves" is not one change.

    **Evidence that would move me.** Inside this data: {brief['coach_name']} has used {brief['coach_qbs']} quarterbacks with 150 or more dropbacks
    in three seasons. How the offense performed with the others, on the same roster, is the closest thing to a controlled comparison we
    have, and it is a handful of games. Outside it: Purdy's numbers on plays where the scheme does least of the work (third and long,
    out of structure, pressured), and measured line and receiver quality so that the roster stops being latent. Without those I would
    tell the GM that the model supports "this pairing is elite" and is silent on which half to pay.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - Skill is a vector. An LKJ prior on its correlation lets a few rounds in one category inform the others, and
      $w = \tau^2/(\tau^2 + \sigma^2/n)$ per category tells you how much to regress: little off the tee, a lot on the greens.
    - Varying slopes and curves go into the same hierarchy. When the sampler struggles, re-centre the model before you reach for more draws.
    - The cut is a collider. Use all rounds, mark the weekend field, and never condition on having made the cut.
    - Predictions should average over the posterior. Plug-in means overprice players with little data.
    - Crossed effects estimate pairings well and splits poorly unless units move, and a split is description unless the
      moves are as good as random. A negative posterior correlation between two effects is the model telling you so.

    **Make it yours.** At work the same structure is rep and territory, CSM and segment, or model and analyst. Pick one,
    draw the pairing graph, and count how many people have ever worked two territories. For golf: get a real round-level
    export, set `DATA_PATH`, add a `distance_premium` column from course yardage, and see whether the course-fit SD survives contact with real data.

    **Next:** Module 7 leaves cross-sectional adjustment for designs that use time: difference-in-differences and synthetic control.
    """)
    return


if __name__ == "__main__":
    app.run()

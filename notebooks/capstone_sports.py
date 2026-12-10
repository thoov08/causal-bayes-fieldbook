import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Capstone B · A causal question in sports")


@app.cell
def _():
    import warnings

    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import statsmodels.formula.api as smf

    import coursekit as ck

    warnings.filterwarnings("ignore")
    return az, ck, mo, np, pd, plt, pm, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Capstone B · A causal question in sports

    **What this is:** an open project on real NFL play-by-play (nflverse, seasons 2022 to 2024,
    cached locally) or on the simulated PGA strokes-gained rounds. Pick one of three scoped
    projects. Each gives you the query, a draft DAG with latent variables, the identification
    argument and its weakest link, and a **working baseline estimate that you are expected to
    improve**. The baselines are honest first attempts with known flaws, and the flaws are
    listed. **Time:** a weekend. **You need:** Modules 1 to 12.

    Sports data has two properties that make it good practice. The assignment mechanism is a
    person making choices you can watch (a play-caller, an owner, a tee-sheet), so you can reason
    about what they saw. And there is no answer key for the NFL projects, so the rubric at the
    end grades the argument and the checks, not the number.

    Only the cells of the selected project run. Switch project with the dropdown.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("capstone_sports")
    return


@app.cell
def _(mo):
    P_PASS = "1 · NFL: does passing on early downs cause more EPA?"
    P_COACH = "2 · NFL: did a head-coach change improve the offence? (synthetic control)"
    P_WAVE = "3 · PGA: the tee-time wave, and what a pre-tournament model should do with it"
    project = mo.ui.dropdown([P_PASS, P_COACH, P_WAVE], value=P_PASS, label="Project")
    project
    return P_COACH, P_PASS, P_WAVE, project


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | Project | Rung | Design | Data | Where the difficulty is |
    |---|---|---|---|---|
    | 1 · Early-down passing | 2 | Backdoor adjustment, hierarchical | Real, about 44,000 plays | Unobserved defensive looks; what "pass more" means as an intervention |
    | 2 · Head-coach change | 2, one treated unit | Synthetic control | Real, 32 teams × 32 games | One unit, noisy outcome, other things changed at the same time |
    | 3 · Tee-time wave | 2, randomised | Hierarchical model of a natural experiment | Simulated, truth known | The effect is identified; the hard part is what a forecast should do with it |

    Whichever you choose, follow the five steps and write each one down:
    **Query → Model → Identify → Estimate → Refute**, then a claim or decision with its uncertainty.
    """)
    return


# ----------------------------------------------------------------------------------------
# Project 1: early-down passing
# ----------------------------------------------------------------------------------------
@app.cell
def _(P_PASS, mo, project):
    mo.stop(project.value != P_PASS)
    mo.md(r"""
    ## Project 1 · Does passing on early downs cause more EPA?

    Analysts have said for years that teams run too much on first and second down. The
    evidence offered is usually a gap in average EPA between passes and runs. A sceptic's
    reply: good offences with good quarterbacks pass more, so the gap is about who passes.

    **Query.** For first- and second-down plays in neutral game situations, the average
    difference in EPA if the offence calls a pass versus a run, holding the situation fixed:
    $E[\text{EPA}_{\text{call}=\text{pass}} - \text{EPA}_{\text{call}=\text{run}}]$. This is a
    per-play, marginal effect under the defences teams faced. It does not tell you what would
    happen if a team passed on every early down, because defences would respond. Say so in your claim.

    **Treatment.** `qb_dropback`, the call, and not `pass_attempt`. Sacks and scrambles are outcomes
    of a called pass. Defining treatment by what happened after the snap conditions on a consequence.

    **Data.** Real plays, 2022 to 2024 regular seasons, downs 1 and 2, win probability between 20%
    and 80%, more than two minutes left in the half. The Bayesian baseline uses a random subsample
    of 12,000 plays to keep the notebook fast.
    """)
    return


@app.cell
def _(P_PASS, ck, mo, project):
    mo.stop(project.value != P_PASS)

    def load_early_downs():
        pbp = ck.nfl.load_pbp([2022, 2023, 2024])
        keep = ((pbp["season_type"] == "REG") & pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()
                & pbp["down"].isin([1, 2]) & pbp["wp"].between(0.2, 0.8) & (pbp["half_seconds_remaining"] > 120)
                & pbp["qb_dropback"].notna())
        plays = pbp.loc[keep, ["game_id", "season", "week", "posteam", "defteam", "down", "ydstogo", "yardline_100",
                               "score_differential", "half_seconds_remaining", "qtr", "qb_dropback", "epa", "success"]].copy()
        plays["dropback"] = plays["qb_dropback"].astype(int)
        plays["offense"] = plays["posteam"] + " " + plays["season"].astype(str)
        plays["defense"] = plays["defteam"] + " " + plays["season"].astype(str)
        return plays.reset_index(drop=True)

    p1_plays = load_early_downs()
    mo.vstack([mo.md(f"**{len(p1_plays):,} plays**, {p1_plays['dropback'].mean():.0%} of them dropbacks."), p1_plays.head(5)])
    return (p1_plays,)


@app.cell
def _(P_PASS, ck, mo, project):
    mo.stop(project.value != P_PASS)
    P1_DAG = [
        ("situation", "dropback"), ("situation", "epa"),
        ("offense_quality", "dropback"), ("offense_quality", "epa"),
        ("defense_quality", "dropback"), ("defense_quality", "epa"),
        ("defensive_look", "dropback"), ("defensive_look", "epa"),
        ("game_plan", "dropback"), ("game_plan", "defensive_look"),
        ("personnel_on_field", "dropback"), ("personnel_on_field", "defensive_look"), ("personnel_on_field", "epa"),
        ("dropback", "epa"),
    ]
    P1_LATENT = ["offense_quality", "defense_quality", "defensive_look", "game_plan", "personnel_on_field"]
    mo.vstack([
        ck.dags.draw(P1_DAG, latent=P1_LATENT, treatment="dropback", outcome="epa", adjusted=("situation",), figsize=(9.5, 4.8)),
        mo.md(r"""
    **Draft DAG.** `situation` stands for down, distance, field position, score and clock, all
    observed. `offense_quality` and `defense_quality` are latent, and team-season effects are a
    proxy for them. `defensive_look` (box count, coverage shell) and `personnel_on_field` are seen
    by the quarterback and the play-caller and are not in this extract.

    **Identification argument.** Adjust for situation and for offence and defence team-season
    effects. That blocks the sceptic's path, `dropback ← offense_quality → epa`, to the extent
    that quality is constant within a team-season.

    **Weakest link.** `dropback ← defensive_look → epa` stays open. Offences pass more into light
    coverage and check to runs against light boxes. Both calls are chosen when they are expected
    to work, so the sign of the bias is not obvious. The backdoor criterion fails on this DAG:
    """),
        mo.md(f"`is_valid_backdoor_set(P1_DAG, 'dropback', 'epa', ['situation', 'offense_quality', 'defense_quality'])` → "
              f"**{ck.dags.is_valid_backdoor_set(P1_DAG, 'dropback', 'epa', ['situation', 'offense_quality', 'defense_quality'])}**. "
              "The baseline below is therefore an adjusted association. Part of your job is to say how far from causal it is."),
    ])
    return


@app.cell
def _(P_PASS, mo, p1_plays, pd, project, smf):
    mo.stop(project.value != P_PASS)

    def p1_ladder():
        situation = "C(down) + ydstogo + yardline_100 + score_differential + half_seconds_remaining"
        specs = {
            "Raw gap (the analyst's chart)": "epa ~ dropback",
            "+ situation": f"epa ~ dropback + {situation}",
            "+ offence and defence team-season effects": f"epa ~ dropback + {situation} + C(offense) + C(defense)",
        }
        rows = []
        for label, formula in specs.items():
            fit = smf.ols(formula, data=p1_plays).fit()
            rows.append({"adjusting for": label, "dropback premium (EPA per play)": fit.params["dropback"], "s.e.": fit.bse["dropback"]})
        by_offense = p1_plays.groupby("offense").agg(pass_rate=("dropback", "mean"), epa=("epa", "mean"))
        return pd.DataFrame(rows).round(3), float(by_offense["pass_rate"].corr(by_offense["epa"]))

    p1_ladder_table, p1_rate_epa_corr = p1_ladder()
    mo.vstack([
        p1_ladder_table,
        mo.md(f"Across the 96 offence-seasons, the correlation between early-down pass rate and EPA per play is "
              f"`{p1_rate_epa_corr:+.2f}`. Good offences do pass a little more, and the premium does not shrink when team "
              "effects are added. The sceptic's specific story explains little of the gap. That is not the same as the gap being causal."),
    ])
    return (p1_ladder_table,)


@app.cell
def _(P_PASS, ck, mo, np, p1_plays, pm, project):
    mo.stop(project.value != P_PASS)

    def p1_fit_baseline(n=12_000, seed=0):
        sample = p1_plays.sample(n, random_state=seed).reset_index(drop=True)
        offense_codes, offenses = sample["offense"].factorize(sort=True)
        cols = ["ydstogo", "yardline_100", "score_differential", "half_seconds_remaining"]
        situ = ((sample[cols] - sample[cols].mean()) / sample[cols].std()).assign(second_down=(sample["down"] == 2).astype(float))
        with pm.Model(coords={"offense": offenses, "situation": list(situ.columns)}) as model:
            mu_off = pm.Normal("mu_off", 0, 0.5)
            sd_off = pm.HalfNormal("sd_off", 0.2)
            z_off = pm.Normal("z_off", 0, 1, dims="offense")
            a_off = pm.Deterministic("a_off", mu_off + sd_off * z_off, dims="offense")
            premium = pm.Normal("premium", 0, 0.5)
            b_situ = pm.Normal("b_situ", 0, 0.5, dims="situation")
            sigma = pm.HalfNormal("sigma", 2)
            mu = a_off[offense_codes] + premium * sample["dropback"].to_numpy() + pm.math.dot(situ.to_numpy(), b_situ)
            pm.Normal("epa", mu, sigma, observed=sample["epa"].to_numpy())
            prior = pm.sample_prior_predictive(draws=300, random_seed=seed)
            idata = pm.sample(draws=1000, chains=4, random_seed=seed, progressbar=False)
            idata.update(pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False))
        return sample, prior, idata

    p1_sample, p1_prior, p1_idata = p1_fit_baseline()
    p1_premium = p1_idata["posterior"]["premium"].values.ravel()
    mo.vstack([
        mo.md("**Baseline model.** EPA is normal around an offence-season intercept (partially pooled), a single dropback premium "
              "and linear situation terms. Diagnostics (the 96 raw offence offsets `z_off` are included):"),
        ck.check.diagnostics(p1_idata, var_names=["~a_off"]),
        mo.hstack([
            mo.stat(f"{p1_premium.mean():+.3f}", label="Dropback premium, EPA per play", caption="posterior mean"),
            mo.stat(f"[{np.percentile(p1_premium, 5):.3f}, {np.percentile(p1_premium, 95):.3f}]", label="90% interval"),
            mo.stat(f"{p1_premium.mean() * 30:+.1f}", label="EPA per game", caption="if 30 early-down plays all gained the premium"),
        ], justify="start", gap=2),
    ])
    return p1_idata, p1_premium, p1_prior, p1_sample


@app.cell
def _(P_PASS, mo, np, p1_idata, p1_prior, p1_sample, plt, project):
    mo.stop(project.value != P_PASS)

    def p1_checks():
        y = p1_sample["epa"].to_numpy()
        prior_sd = p1_prior["prior_predictive"]["epa"].values.reshape(-1, len(y)).std(axis=1)
        post = p1_idata["posterior_predictive"]["epa"].values.reshape(-1, len(y))[::20]
        fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
        axes[0].hist(prior_sd, bins=40, color="#98a2b3")
        axes[0].axvline(y.std(), color="#d92d20")
        axes[0].set_title("Prior predictive: sd of EPA (red: observed)", fontsize=9, loc="left")
        grid = np.linspace(-6, 6, 80)
        for row in post[:40]:
            axes[1].hist(row, bins=grid, histtype="step", color="#2f6fde", alpha=0.15, density=True)
        axes[1].hist(y, bins=grid, histtype="step", color="#101828", density=True)
        axes[1].set_title("Posterior predictive: EPA distribution (black: observed)", fontsize=9, loc="left")
        tail = lambda v: (np.abs(v) > 3).mean(axis=-1)
        axes[2].hist(tail(post), bins=30, color="#2f6fde", alpha=0.6)
        axes[2].axvline(tail(y), color="#d92d20")
        axes[2].set_title("Share of plays with |EPA| > 3 (red: observed)", fontsize=9, loc="left")
        fig.tight_layout()
        return fig

    mo.vstack([p1_checks(), mo.md(r"""
    **The posterior predictive check fails, on purpose.** Real EPA has a sharp peak near zero and
    long tails (turnovers, explosive plays). A normal likelihood gets the spread right and the
    shape wrong. The mean premium is fairly robust to this, the interval less so. Fixing the
    likelihood is the first improvement.
    """)])
    return


@app.cell
def _(P_PASS, mo, project):
    mo.stop(project.value != P_PASS)
    mo.md(r"""
    ### What to improve, in rough order of value

    1. **Likelihood.** Student-t or a mixture for EPA. Or model `success` (binary) alongside EPA: passes may win on
       mean and lose on variance. Which matters for a coach depends on the game state.
    2. **Varying effects.** Let the premium vary by offence-season (partial pooling) and by defence. Is the premium
       larger for good passing offences? That is the sceptic's claim in its strongest form, and it is a CATE question (Module 9).
    3. **The open backdoor path.** You have no box count. Options: (a) restrict to situations where the call is
       nearly forced by tendency and compare (first-and-10 after a touchback); (b) use a pre-snap proxy if you can
       join one (nflverse participation data has `defenders_in_box` and personnel for most seasons);
       (c) a sensitivity analysis: how strong would `defensive_look` have to be to erase the premium? Benchmark against
       the strongest observed situation variable (Module 12).
    4. **Negative control.** Does "dropback on this play" predict EPA on the *previous* play of the drive, after
       adjustment? It cannot cause it. A non-zero estimate measures residual confounding by drive-level quality.
    5. **The intervention.** State what policy your estimate supports. "Shift 5 points of early-down run rate to pass,
       against current defences" is supportable. "Always pass" is not: defences adapt, and the estimate is silent on equilibrium.

    Store your improved estimate of the premium (EPA per play) and its 90% interval below.
    """)
    return


@app.cell
def _():
    # TODO (project 1): your improved estimate and 90% interval, in EPA per play
    p1_improved, p1_improved_lo, p1_improved_hi = None, None, None
    return p1_improved, p1_improved_hi, p1_improved_lo


@app.cell(hide_code=True)
def _(P_PASS, ck, mo, p1_improved, p1_improved_hi, p1_improved_lo, p1_premium, project):
    mo.stop(project.value != P_PASS)
    mo.vstack([
        ck.check.passed(None if p1_improved is None else bool(p1_improved_lo < p1_improved < p1_improved_hi and -0.3 < p1_improved < 0.5),
                        label="Project 1:",
                        ok=f"Recorded. Baseline was {p1_premium.mean():+.3f}. There is no answer key: defend the difference, in either direction, in your write-up.",
                        fail="The interval should contain the estimate, and a premium outside -0.3 to +0.5 EPA per play would be extraordinary. Check units."),
        ck.check.hint("A fast first improvement: swap `pm.Normal('epa', ...)` for `pm.StudentT('epa', nu=nu, ...)` with `nu = pm.Gamma('nu', 2, 0.1)`, "
                      "and add `premium_off = pm.Normal(..., dims='offense')` around a population mean."),
    ])
    return


# ----------------------------------------------------------------------------------------
# Project 2: head-coach change
# ----------------------------------------------------------------------------------------
@app.cell
def _(P_COACH, mo, project):
    mo.stop(project.value != P_COACH)
    mo.md(r"""
    ## Project 2 · Did a head-coach change improve the offence?

    Denver fired Nathaniel Hackett during the 2022 season and hired Sean Payton for 2023. The
    quarterback, Russell Wilson, was the same in both seasons, which removes the most obvious
    competing explanation. Did the change improve the offence?

    **Query.** For one unit: the average difference, over the 2023 season, between Denver's
    actual offensive EPA per play and what it would have been had the 2022 regime continued.
    This is an effect on the treated unit in the treated period, and nothing more general.
    It says nothing about coach changes on average.

    **Design.** Synthetic control (Module 7): build a weighted average of other offences that
    tracks Denver before the change and read the post-change gap. The donor pool is the 25 teams
    with no head-coach change in 2022 or 2023.

    **Data.** Real. Offensive EPA per play by game, first 16 games of each season (one 2022 game
    was cancelled, so 16 keeps the panel balanced). "Time" is each team's game number, 1 to 32.
    You can change the treated team: the table below lists every change in the data.
    """)
    return


@app.cell
def _(P_COACH, ck, mo, pd, project):
    mo.stop(project.value != P_COACH)
    P2_TREATED = "DEN"
    P2_EXCLUDE = ["ARI", "CAR", "DEN", "HOU", "IND", "LV", "LAC"]   # any coach change in 2022 or 2023
    P2_N_PRE = 16

    def build_panel():
        pbp = ck.nfl.load_pbp([2022, 2023])
        plays = pbp[(pbp["season_type"] == "REG") & pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()]
        games = plays.groupby(["posteam", "season", "week"], as_index=False)["epa"].mean()
        games["game_no"] = games.groupby(["posteam", "season"])["week"].rank().astype(int)
        games = games[games["game_no"] <= 16]
        games = games.assign(t=(games["season"] - 2022) * 16 + games["game_no"])
        panel = games.pivot(index="t", columns="posteam", values="epa")
        coaches = (pbp[pbp["season_type"] == "REG"].groupby(["posteam", "season"])["coach"]
                   .agg(lambda s: " → ".join(pd.unique(s.dropna()))).unstack())
        changed = coaches[(coaches[2022] != coaches[2023]) | coaches[2022].str.contains("→") | coaches[2023].str.contains("→")]
        return panel, changed

    p2_panel, p2_changes = build_panel()
    p2_donors = [team for team in p2_panel.columns if team not in P2_EXCLUDE]
    mo.vstack([mo.md(f"Panel: {p2_panel.shape[0]} games × {p2_panel.shape[1]} teams. Donor pool: {len(p2_donors)} teams. "
                     "Teams with a head-coach change in 2022 or 2023 (excluded from the donors):"), p2_changes])
    return P2_N_PRE, P2_TREATED, p2_donors, p2_panel


@app.cell
def _(P_COACH, ck, mo, project):
    mo.stop(project.value != P_COACH)
    P2_DAG = [
        ("team_decline", "coach_change"), ("team_decline", "offense_epa"),
        ("roster_talent", "team_decline"), ("roster_talent", "offense_epa"),
        ("coach_change", "scheme"), ("scheme", "offense_epa"),
        ("coach_change", "roster_moves"), ("roster_moves", "offense_epa"),
        ("front_office", "coach_change"), ("front_office", "roster_moves"),
        ("opponents", "offense_epa"), ("luck", "offense_epa"), ("luck", "team_decline"),
    ]
    P2_LATENT = ["team_decline", "roster_talent", "scheme", "roster_moves", "front_office", "luck"]
    mo.vstack([
        ck.dags.draw(P2_DAG, latent=P2_LATENT, treatment="coach_change", outcome="offense_epa", figsize=(9.5, 4.8)),
        mo.md(r"""
    **Draft DAG.** Coaches are fired because the team got worse (`team_decline`), which has causes
    that persist (`roster_talent`) and causes that do not (`luck`: injuries, turnover variance).
    A new coach changes the `scheme`, and usually arrives with `roster_moves` made by the same
    `front_office`.

    **Identification argument.** Synthetic control replaces "adjust for the confounders" with
    "match the pre-period path". If a weighted mix of donors reproduces Denver's 2022 game by
    game, and whatever drove those games continues to act on donors and on Denver alike, the mix
    is the counterfactual for 2023.

    **Weakest links, three of them.**
    1. *Regression to the mean.* `luck → team_decline → coach_change`: teams change coaches after
       unlucky seasons, and luck does not repeat. A fired coach's team improves on average with
       no effect at all. A synthetic control that fits the pre-period level handles part of this.
    2. *Bundled treatment.* `roster_moves` arrive with the coach. The estimate is the effect of
       the regime change as a package, and you should name it that way.
    3. *The design's own assumption.* Game-level EPA is mostly noise and matchup. There is little
       common week-to-week movement across teams for the weights to latch onto, and 16 pre-period
       points for 25 weights. Check the pre-period fit before you read anything else.
    """),
    ])
    return


@app.cell
def _(P2_N_PRE, P2_TREATED, P_COACH, ck, mo, np, p2_donors, p2_panel, pm, project):
    mo.stop(project.value != P_COACH)

    def p2_fit_synthetic(treated, donors, seed=0):
        y = p2_panel[treated].to_numpy()
        x = p2_panel[donors].to_numpy()
        with pm.Model(coords={"donor": donors, "game": p2_panel.index.to_numpy()}) as model:
            weights = pm.Dirichlet("weights", np.ones(len(donors)), dims="donor")
            sigma = pm.HalfNormal("sigma", 0.3)
            synthetic = pm.Deterministic("synthetic", pm.math.dot(x, weights), dims="game")
            pm.Normal("epa_pre", synthetic[:P2_N_PRE], sigma, observed=y[:P2_N_PRE])
            prior = pm.sample_prior_predictive(draws=300, random_seed=seed)
            idata = pm.sample(draws=1000, chains=4, random_seed=seed, progressbar=False)
            idata.update(pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False))
        return prior, idata

    p2_prior, p2_idata = p2_fit_synthetic(P2_TREATED, p2_donors)
    mo.vstack([
        mo.md("**Baseline model.** Denver's pre-period games are normal around a Dirichlet-weighted average of the donors' games. "
              "Uniform Dirichlet prior on the weights. Diagnostics:"),
        ck.check.diagnostics(p2_idata, var_names=["weights", "sigma"]),
    ])
    return p2_idata, p2_prior


@app.cell
def _(P2_N_PRE, P2_TREATED, P_COACH, mo, np, p2_idata, p2_panel, p2_prior, plt, project):
    mo.stop(project.value != P_COACH)

    def p2_results():
        y = p2_panel[P2_TREATED].to_numpy()
        t = p2_panel.index.to_numpy()
        synth = p2_idata["posterior"]["synthetic"].values.reshape(-1, len(y))
        sigma = float(p2_idata["posterior"]["sigma"].mean())
        effect = (y[P2_N_PRE:] - synth[:, P2_N_PRE:]).mean(axis=1)
        pre_gap = float((y[:P2_N_PRE] - synth[:, :P2_N_PRE].mean(axis=0)).mean())
        pre_rmse = float(np.sqrt(((y[:P2_N_PRE] - synth[:, :P2_N_PRE].mean(axis=0)) ** 2).mean()))
        weights = p2_idata["posterior"]["weights"].mean(dim=("chain", "draw")).to_series().sort_values(ascending=False)
        prior_means = p2_prior["prior_predictive"]["epa_pre"].values.reshape(-1, P2_N_PRE).mean(axis=1)
        post_means = p2_idata["posterior_predictive"]["epa_pre"].values.reshape(-1, P2_N_PRE).mean(axis=1)

        fig, axes = plt.subplots(1, 3, figsize=(11, 3), gridspec_kw={"width_ratios": [2.2, 1, 1]})
        axes[0].fill_between(t, *np.percentile(synth, [5, 95], axis=0), color="#2f6fde", alpha=0.25)
        axes[0].plot(t, synth.mean(axis=0), color="#2f6fde", label="synthetic")
        axes[0].plot(t, y, "o-", color="#101828", ms=3, lw=0.8, label=P2_TREATED)
        axes[0].axvline(P2_N_PRE + 0.5, color="#d92d20", ls=":")
        axes[0].set_xlabel("Game number (2022 then 2023)")
        axes[0].set_ylabel("Offensive EPA per play")
        axes[0].legend(fontsize=8, frameon=False)
        axes[1].hist(prior_means, bins=30, color="#98a2b3", alpha=0.7, label="prior pred.")
        axes[1].hist(post_means, bins=30, color="#2f6fde", alpha=0.7, label="posterior pred.")
        axes[1].axvline(y[:P2_N_PRE].mean(), color="#d92d20")
        axes[1].set_title("Pre-period mean (red: observed)", fontsize=9, loc="left")
        axes[1].legend(fontsize=7, frameon=False)
        axes[2].hist(effect, bins=40, color="#2f6fde")
        axes[2].axvline(0, color="#101828", lw=1)
        axes[2].set_title("Baseline 'effect', EPA per play", fontsize=9, loc="left")
        fig.tight_layout()
        return fig, effect, pre_gap, pre_rmse, sigma, weights

    p2_fig, p2_effect, p2_pre_gap, p2_pre_rmse, p2_sigma, p2_weights = p2_results()
    mo.vstack([
        p2_fig,
        mo.hstack([
            mo.stat(f"{p2_effect.mean():+.3f}", label="Baseline effect, EPA per play",
                    caption=f"90% interval [{np.percentile(p2_effect, 5):.3f}, {np.percentile(p2_effect, 95):.3f}]"),
            mo.stat(f"{p2_pre_gap:+.3f}", label="Pre-period gap, actual minus synthetic", caption="should be near 0"),
            mo.stat(f"{p2_weights.iloc[0]:.2f}", label=f"Largest donor weight ({p2_weights.index[0]})", caption="uniform would be 0.04"),
        ], justify="start", gap=2),
        mo.callout(mo.md(f"""
    **Do not report this number.** The posterior weights are close to uniform, so the synthetic Denver is roughly a
    league-average offence. Denver in 2022 was well below average, and the synthetic series sits above it by
    {abs(p2_pre_gap):.2f} EPA per play before the change. The posterior predictive check shows the same thing: the
    model cannot reproduce the observed pre-period mean. A control that does not match the pre-period is not a
    counterfactual. Denver's raw improvement from 2022 to 2023 was
    {p2_panel[P2_TREATED].iloc[P2_N_PRE:].mean() - p2_panel[P2_TREATED].iloc[:P2_N_PRE].mean():+.3f} EPA per play; the baseline turns
    that into a near-zero or negative 'effect' only because of the bad match. The interval is also too narrow: it reflects uncertainty in
    the weights and ignores game-to-game noise (sd about {p2_sigma:.2f}) in the 16 post-period games.
    """), kind="warn"),
    ])
    return (p2_effect,)


@app.cell
def _(P_COACH, mo, project):
    mo.stop(project.value != P_COACH)
    mo.md(r"""
    ### What to improve, in rough order of value

    1. **Fix the level.** Add an intercept (the treated unit may sit a constant below its donors), which turns the
       design into a weighted difference-in-differences. Or shrink the donor pool to offences that were also poor in 2022.
       Recheck the pre-period fit and the posterior predictive check.
    2. **Propagate outcome noise.** The effect over 16 games should include the sampling noise of 16 games. Use the
       posterior predictive for the post-period, not only the synthetic mean.
    3. **Placebo in space (the refutation).** Refit with each donor as the pretend-treated team. Where does Denver's
       effect fall in that distribution of 25 placebo effects? With one treated unit, this is your only honest
       measure of uncertainty. Expect it to be humbling.
    4. **Reduce noise in the outcome.** Adjust each game for the opposing defence (Module 6 crossed effects), or use
       4-game blocks. A longer pre-period helps most: `ck.nfl.load_pbp([2020, 2021, ...])` downloads more seasons.
    5. **Regression to the mean.** Simulate first: give 32 teams a fixed quality plus season luck, fire the coaches of
       the bottom five, change nothing else, and run your estimator. Whatever "effect" it finds is the bias to beat.
    6. **Other units.** Houston 2023 changed coach *and* quarterback. Run it, and explain why the design cannot separate them.

    Store your improved estimate (EPA per play, 2023 average) and an interval you would defend. An interval that
    includes zero is an acceptable answer if you can show it is the right width.
    """)
    return


@app.cell
def _():
    # TODO (project 2): your improved estimate and interval, in EPA per play
    p2_improved, p2_improved_lo, p2_improved_hi = None, None, None
    return p2_improved, p2_improved_hi, p2_improved_lo


@app.cell(hide_code=True)
def _(P_COACH, ck, mo, np, p2_effect, p2_improved, p2_improved_hi, p2_improved_lo, project):
    mo.stop(project.value != P_COACH)
    baseline_width = float(np.percentile(p2_effect, 95) - np.percentile(p2_effect, 5))
    mo.vstack([
        ck.check.passed(None if p2_improved is None else bool(p2_improved_lo < p2_improved < p2_improved_hi
                                                              and (p2_improved_hi - p2_improved_lo) > baseline_width),
                        label="Project 2:",
                        ok="Recorded, and your interval is wider than the baseline's, as it should be once game noise and placebo variation are counted.",
                        fail=f"Your interval should contain the estimate and be wider than the baseline's ({baseline_width:.3f}), which ignored game-to-game noise."),
        ck.check.hint("For the placebo-in-space loop, a least-squares synthetic control is fast enough: "
                      "`scipy.optimize.minimize` with bounds (0, 1) and a sum-to-one constraint, once per donor."),
    ])
    return


# ----------------------------------------------------------------------------------------
# Project 3: tee-time wave
# ----------------------------------------------------------------------------------------
@app.cell
def _(P_WAVE, mo, project):
    mo.stop(project.value != P_WAVE)
    mo.md(r"""
    ## Project 3 · The tee-time wave

    In rounds 1 and 2 of a tournament half the field plays in the morning and half in the
    afternoon, and the halves swap for round 2. Weather differs between waves. Some weeks the
    afternoon wave gets calm greens and the morning wave gets wind, and some weeks the reverse.

    **This data is simulated** (`ck.pga.load_rounds`), in the shape of a round-level strokes-gained
    export, so the true wave effect in every event-round is known and your estimates can be checked.
    In the simulation the draw is random. On the real tour it is close to random with exceptions
    (featured groups), which is a point for your write-up.

    **Queries.** There are two, and keeping them apart is the project.

    1. *Causal, per event-round:* $\Delta_{e,r} = E[\text{SG}_{\text{PM}} - \text{SG}_{\text{AM}}]$ in event $e$, round $r$.
       Identified by randomisation of the draw.
    2. *Predictive, before the tournament:* how should a pre-tournament forecast use the wave? The answer depends
       on what is known at forecast time, and it is a question about the model, not about the effect.
    """)
    return


@app.cell
def _(P_WAVE, ck, mo, project):
    mo.stop(project.value != P_WAVE)
    # Bring your own export: pass a path with the columns in ck.pga.ROUND_SCHEMA. Truth is then None.
    P3_DATA_PATH = None
    p3_rounds_all, p3_truth = ck.pga.load_rounds(P3_DATA_PATH)
    p3_rounds = p3_rounds_all[p3_rounds_all["round_num"] <= 2].dropna(subset=["tee_wave"]).reset_index(drop=True)
    p3_rounds["pm"] = (p3_rounds["tee_wave"] == "PM").astype(float)
    p3_rounds["event_round"] = p3_rounds["event_id"].astype(str) + "-R" + p3_rounds["round_num"].astype(str)
    mo.vstack([mo.md(f"**{len(p3_rounds):,} player-rounds** in {p3_rounds['event_round'].nunique()} event-rounds (rounds 1 and 2 only)."),
               p3_rounds.head(5)])
    return p3_rounds, p3_truth


@app.cell
def _(P_WAVE, ck, mo, project):
    mo.stop(project.value != P_WAVE)
    P3_DAG = [
        ("draw", "tee_wave"), ("weather", "wave_conditions"), ("tee_wave", "wave_conditions"),
        ("wave_conditions", "sg_total"), ("skill", "sg_total"), ("course_fit", "sg_total"),
        ("field_strength", "sg_total"), ("sg_total", "made_cut"), ("tee_wave", "made_cut"),
    ]
    P3_LATENT = ["weather", "wave_conditions", "skill", "course_fit", "draw"]
    mo.vstack([
        ck.dags.draw(P3_DAG, latent=P3_LATENT, treatment="tee_wave", outcome="sg_total", figsize=(9.5, 4.4)),
        mo.md(r"""
    **Draft DAG.** The `draw` is the only arrow into `tee_wave`, and it is random. Nothing else
    causes the wave, so there is no backdoor path and the difference in means within an
    event-round is the causal effect. `weather` does not confound anything. It is an **effect
    modifier**: it decides the sign and size of the wave effect that day.

    **Identification argument.** Randomisation. `ck.dags.backdoor_paths(P3_DAG, 'tee_wave', 'sg_total')`
    returns an empty list.

    **Weakest links.**
    1. *The outcome is relative.* Strokes gained is measured against the field average that day. If the afternoon
       wave gains, the morning wave loses by construction. The effect is a contrast between waves, and there is
       no "effect of playing in the afternoon" for one player holding the others fixed. This is interference built into the metric.
    2. *Real draws are not fully random.* Stars are placed in featured groups. If skill influences the wave, you need player effects.
    3. *Conditioning on `made_cut`.* Rounds 3 and 4 only exist for players who survived, and survival depends on the
       wave. Any analysis of weekend rounds "by Thursday wave" conditions on a collider.
    """),
        mo.md(f"Backdoor paths: `{ck.dags.backdoor_paths(P3_DAG, 'tee_wave', 'sg_total')}`"),
    ])
    return


@app.cell
def _(P_WAVE, ck, mo, np, p3_rounds, pm, project):
    mo.stop(project.value != P_WAVE)

    def p3_fit_waves(seed=0):
        codes, labels = p3_rounds["event_round"].factorize()
        centred = p3_rounds["pm"].to_numpy() - 0.5
        with pm.Model(coords={"event_round": labels}) as model:
            sd_wave = pm.HalfNormal("sd_wave", 1.0)
            z_wave = pm.Normal("z_wave", 0, 1, dims="event_round")
            wave = pm.Deterministic("wave", sd_wave * z_wave, dims="event_round")    # PM minus AM, strokes
            mean_wave = pm.Normal("mean_wave", 0, 0.5)
            sigma = pm.HalfNormal("sigma", 3)
            pm.Normal("sg_total", (mean_wave + wave[codes]) * centred, sigma, observed=p3_rounds["sg_total"].to_numpy())
            prior = pm.sample_prior_predictive(draws=300, random_seed=seed)
            idata = pm.sample(draws=1000, chains=4, random_seed=seed, progressbar=False)
            idata.update(pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False))
        return labels, prior, idata

    p3_labels, p3_prior, p3_idata = p3_fit_waves()
    p3_sd_wave = p3_idata["posterior"]["sd_wave"].values.ravel()
    p3_mean_wave = p3_idata["posterior"]["mean_wave"].values.ravel()
    mo.vstack([
        mo.md("**Baseline model.** Each event-round has its own PM-minus-AM effect, partially pooled around a tour-wide mean. "
              "No player effects yet. Diagnostics:"),
        ck.check.diagnostics(p3_idata, var_names=["sd_wave", "mean_wave", "sigma", "z_wave"]),
        mo.hstack([
            mo.stat(f"{p3_mean_wave.mean():+.3f}", label="Average PM advantage, strokes",
                    caption=f"90% interval [{np.percentile(p3_mean_wave, 5):.2f}, {np.percentile(p3_mean_wave, 95):.2f}]"),
            mo.stat(f"{p3_sd_wave.mean():.2f}", label="SD of the wave effect across event-rounds",
                    caption=f"90% interval [{np.percentile(p3_sd_wave, 5):.2f}, {np.percentile(p3_sd_wave, 95):.2f}]"),
        ], justify="start", gap=2),
    ])
    return p3_idata, p3_labels, p3_prior, p3_sd_wave


@app.cell
def _(P_WAVE, mo, np, p3_idata, p3_labels, p3_prior, p3_rounds, p3_truth, plt, project):
    mo.stop(project.value != P_WAVE)

    def p3_checks():
        raw_diff = p3_rounds.groupby(["event_round", "tee_wave"])["sg_total"].mean().unstack()
        raw_diff = (raw_diff["PM"] - raw_diff["AM"]).reindex(p3_labels).to_numpy()
        wave = p3_idata["posterior"]["wave"].values.reshape(-1, len(p3_labels)) + p3_idata["posterior"]["mean_wave"].values.reshape(-1, 1)
        y = p3_rounds["sg_total"].to_numpy()
        pm_mask = p3_rounds["pm"].to_numpy() == 1
        codes = p3_rounds["event_round"].factorize()[0]
        gap_sd = lambda sims: np.array([np.std([row[(codes == k) & pm_mask].mean() - row[(codes == k) & ~pm_mask].mean()
                                                for k in range(len(p3_labels))]) for row in sims])
        prior_gap = gap_sd(p3_prior["prior_predictive"]["sg_total"].values.reshape(-1, len(y))[:40])
        post_gap = gap_sd(p3_idata["posterior_predictive"]["sg_total"].values.reshape(-1, len(y))[::100])
        fig, axes = plt.subplots(1, 3, figsize=(11, 3))
        axes[0].hist(prior_gap, bins=20, color="#98a2b3", alpha=0.7, label="prior pred.")
        axes[0].hist(post_gap, bins=20, color="#2f6fde", alpha=0.7, label="posterior pred.")
        axes[0].axvline(np.std(raw_diff), color="#d92d20")
        axes[0].set_title("SD across event-rounds of the raw PM−AM gap\n(red: observed)", fontsize=9, loc="left")
        axes[0].legend(fontsize=7, frameon=False)
        axes[1].scatter(raw_diff, wave.mean(axis=0), s=10, color="#2f6fde")
        axes[1].plot([-2, 2], [-2, 2], color="#98a2b3", lw=0.8)
        axes[1].set_xlabel("Raw difference in means")
        axes[1].set_ylabel("Posterior mean")
        axes[1].set_title("Partial pooling shrinks noisy weeks", fontsize=9, loc="left")
        coverage = None
        if p3_truth is not None:
            true_wave = (p3_truth["waves"].assign(event_round=lambda d: d["event_id"].astype(str) + "-R" + d["round_num"].astype(str))
                         .set_index("event_round")["pm_advantage"].reindex(p3_labels).to_numpy())
            lo, hi = np.percentile(wave, [5, 95], axis=0)
            coverage = float(((lo <= true_wave) & (true_wave <= hi)).mean())
            axes[2].errorbar(true_wave, wave.mean(axis=0), yerr=[wave.mean(axis=0) - lo, hi - wave.mean(axis=0)], fmt="o", ms=3,
                             color="#2f6fde", ecolor="#98a2b3", elinewidth=0.6)
            axes[2].plot([-2, 2], [-2, 2], color="#101828", lw=0.8)
            axes[2].set_xlabel("True wave effect (simulation)")
            axes[2].set_title("Recovery of the truth", fontsize=9, loc="left")
        else:
            axes[2].axis("off")
        fig.tight_layout()
        return fig, coverage

    p3_fig, p3_coverage = p3_checks()
    mo.vstack([
        p3_fig,
        mo.md(f"90% intervals cover the true event-round effect in **{p3_coverage:.0%}** of event-rounds (simulation only)."
              if p3_coverage is not None else "No answer key for your own export."),
    ])
    return


@app.cell
def _(P_WAVE, mo, p3_sd_wave, project):
    mo.stop(project.value != P_WAVE)
    mo.md(f"""
    ### What the baseline says, and the forecasting question

    The average afternoon advantage is about zero and the spread across event-rounds is about
    {p3_sd_wave.mean():.2f} strokes. So the wave matters a great deal in a given round and not at all on average.
    Over rounds 1 and 2 a player gets one of each, and what they keep is half the difference between the two
    days' effects: the "good side of the draw".

    **How a pre-tournament model should and should not use it.** Work through these and take a position on each:

    - *Should the forecast include a wave term for this week?* Before the draw and the weather forecast, the
      expected effect is zero, so a fixed term adds nothing to the mean. Is that also true for the variance of a
      player's finish? For the correlation between two players in the same wave? Which betting markets care?
    - *Should past rounds be adjusted for the wave they were played in?* A player's history contains wave luck.
      A skill estimate that ignores it is noisier than it needs to be. Is it biased? For whom? (Think about who misses cuts.)
    - *What changes once the draw and a weather forecast are published?* Then the wave is a known assignment with a
      forecastable modifier. That is a different model, used at a different time.

    ### What to improve, in rough order of value

    1. **Add player skill.** Player intercepts (Module 6) remove part of the outcome variance and tighten every wave estimate. Compare interval widths.
    2. **Use it for skill estimation.** Fit skill with and without wave adjustment and compare against `p3_truth["players"]`. How much does adjustment help, in strokes of RMSE?
    3. **Draw advantage and the cut.** Compute each player's two-round draw advantage and estimate its effect on `made_cut`. Then show the collider: among players who made the cut, how does Thursday's wave relate to true skill?
    4. **Refute.** Placebo: permute `tee_wave` within event-round and refit; the spread should collapse toward zero. Negative control: the wave cannot affect rounds 3 and 4 directly, but selection through the cut can produce an association. Predict its sign before you look.
    5. **Forecast evaluation.** Build two pre-tournament forecasts of 36-hole score, with and without wave-adjusted skill, and compare out-of-sample log score on the last season.

    Store your estimate of the standard deviation of the wave effect across event-rounds, from a model with player effects.
    """)
    return


@app.cell
def _():
    # TODO (project 3): posterior mean of the wave-effect SD from your improved model, in strokes
    p3_improved_sd = None
    return (p3_improved_sd,)


@app.cell(hide_code=True)
def _(P_WAVE, ck, mo, p3_improved_sd, p3_truth, project):
    mo.stop(project.value != P_WAVE)
    mo.vstack([
        ck.check.number(p3_improved_sd, p3_truth["wave_sd"] if p3_truth is not None else None, tol=0.08, label="Project 3:", fmt=".2f"),
        ck.check.hint("Add `skill = pm.Normal('skill', 0, sd_skill, dims='player')` (non-centred if it diverges) to the mean. "
                      "The wave SD should barely move; its interval and the event-round intervals should tighten."),
    ])
    return


# ----------------------------------------------------------------------------------------
# Rubric
# ----------------------------------------------------------------------------------------
@app.cell
def _(mo):
    RUBRIC = [
        ("Query stated as an estimand", "Population, the two regimes compared, outcome, time window. Says what the estimate does NOT cover."),
        ("DAG with latent variables", "Drawn before estimating. Includes what the decision-maker saw and the data did not."),
        ("Identification argued", "Names the design and the assumption carrying it, and the weakest link. Says 'not identified' where true."),
        ("Estimator validated on simulated data", "A simulation with the DAG's structure and a known effect, recovered by the same code."),
        ("Diagnostics pass", "No divergences, R-hat < 1.01, ESS > 400, and a posterior predictive check that targets the claim."),
        ("Refutation run", "At least one check that could have failed: placebo, negative control, or sensitivity with a benchmark."),
        ("Decision or claim stated with uncertainty", "One paragraph a coach or a sceptic could act on, with an interval and what would change it."),
    ]
    rubric_scores = mo.ui.array([mo.ui.dropdown(["0 · missing", "1 · partial", "2 · done and defensible"], value="0 · missing", label=name)
                                 for name, _ in RUBRIC])
    mo.vstack([
        mo.md(r"""
    ## Self-grading rubric

    Grade the write-up, not the number. Two points per row only if a sceptical reader could not
    reasonably ask for more.

    | Criterion | What "done" looks like |
    |---|---|
    """ + "\n".join(f"    | **{name}** | {desc} |" for name, desc in RUBRIC)),
        rubric_scores,
    ])
    return RUBRIC, rubric_scores


@app.cell
def _(RUBRIC, mo, rubric_scores):
    def rubric_total():
        points = [int(v[0]) for v in rubric_scores.value]
        total = sum(points)
        gaps = [name for (name, _), p in zip(RUBRIC, points) if p < 2]
        verdict = ("Ready to show someone." if total >= 12 and min(points) >= 1 else
                   "Not ready. A missing row is a missing step, and the later steps do not make up for it.")
        return mo.vstack([
            mo.stat(f"{total} / {2 * len(RUBRIC)}", label="Rubric score", caption=verdict),
            mo.md("**Still open:** " + ("; ".join(gaps) if gaps else "nothing.")),
        ])

    rubric_total()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Where this leaves you

    - The NFL projects end with an estimate you cannot check against truth. What you can check is
      whether each step of the argument would survive a hostile reader. That is the normal
      condition of causal work.
    - The PGA project ends with an effect that is fully identified and a harder question about
      what to do with it. Knowing an effect and knowing how to use it in a forecast or a decision are separate skills.
    - In all three, the baseline looked like an answer. It was a starting point with named
      flaws. Treat the first estimate in your own work the same way.

    **Make it yours.** Write the one-page version for the audience who would care: a head coach
    (project 1), a general manager (project 2), or the sceptic who maintains a rival golf model
    (project 3). Lead with the claim, then the assumption carrying it, then what would change your mind.
    """)
    return


if __name__ == "__main__":
    app.run()

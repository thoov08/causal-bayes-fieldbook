import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="09 · Heterogeneous effects and uplift")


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
    from dowhy import CausalModel
    from econml.dml import CausalForestDML, LinearDML
    from econml.dr import DRLearner
    from econml.inference import BootstrapInference
    from econml.metalearners import SLearner, TLearner, XLearner
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    import coursekit as ck
    from coursekit.scenarios import m09_sales_plays as plays

    warnings.filterwarnings("ignore")
    return (
        BootstrapInference,
        CausalForestDML,
        CausalModel,
        DRLearner,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        LinearDML,
        SLearner,
        TLearner,
        XLearner,
        az,
        ck,
        mo,
        np,
        pd,
        plays,
        plt,
        pm,
        pt,
        smf,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 9 · Heterogeneous effects and uplift: who should get the treatment?

    **Case:** Northwind's sales team has an *executive-sponsor play*. A Northwind VP is assigned to
    an open deal, calls the buyer's economic sponsor and joins the next two meetings. Each use costs
    about \$2,500 of VP time and travel. Reps choose which deals get it. The CRO wants to know which
    deals **should** get it. The data is simulated, so every deal's true effect is known.
    **Time:** about 2 hours. **You need:** backdoor adjustment (Modules 3 to 5), hierarchical models
    (Module 2), a first look at DoWhy (Module 5).

    By the end you can:

    1. State a conditional average treatment effect (CATE) as an estimand and say what identifies it
       in each stratum.
    2. Show why ranking deals by predicted win probability is the wrong ranking, and by how much.
    3. Estimate CATEs with a regularised Bayesian interaction model and a hierarchical model with
       varying treatment effects by segment and by rep.
    4. Estimate CATEs with S, T, X and DR learners and double ML in EconML, alone and through DoWhy.
    5. Evaluate a CATE model without ground truth (uplift curves, calibration by CATE bin) and
       against the simulator's truth.
    6. Turn a CATE posterior into a targeting policy with a dollar value and an honest interval,
       and avoid the subgroup-hunting trap.

    The habit this module builds: **a targeting decision needs the effect of the action on each unit,
    not a prediction of the outcome.**
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m09")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The estimand: a CATE is an ATE with a condition attached

    For a deal with covariates $X = x$, play $T$ and win $Y$:

    $$\tau(x) = E[\,Y_{T=1} - Y_{T=0} \mid X = x\,]$$

    | Quantity | Definition | Rung | Can data ever show it? |
    |---|---|---|---|
    | ATE | $E[Y_1 - Y_0]$ | 2 | Yes, with identification |
    | CATE | $E[Y_1 - Y_0 \mid X = x]$ | 2 | Yes, with identification **inside every stratum $x$** |
    | Individual effect | $Y_{1,i} - Y_{0,i}$ | 3 | No. One deal is never both treated and untreated |

    Three points to hold on to.

    - The ATE answers "should we run the play at all?". The CATE answers "on which deals?". With a
      cost per use, the second question is the one that pays.
    - A CATE is still a rung-2 quantity. Every stratum is its own small causal inference problem. It
      needs the backdoor paths closed within the stratum and it needs both treated and untreated
      deals there (positivity). A flexible model does not supply either.
    - "Uplift" is the marketing name for a CATE. "Individual treatment effect" in software
      documentation almost always means $\tau(x_i)$, the CATE at that unit's covariates.
    """)
    return


@app.cell
def _(mo):
    # Bring your own data: set DATA_PATH to a CSV or Parquet file of closed opportunities with the
    # columns in plays.OPP_SCHEMA. HOLDOUT_PATH is an optional second file with the same columns where
    # the play was assigned at random (or a sample you trust as well adjusted). Leave both as None to
    # use the simulated deals and the answer key.
    DATA_PATH = None
    HOLDOUT_PATH = None
    mo.md("`DATA_PATH = None` → using simulated opportunities with a known answer key.") if DATA_PATH is None else mo.md(f"Using your data: `{DATA_PATH}`")
    return DATA_PATH, HOLDOUT_PATH


@app.cell
def _(DATA_PATH, HOLDOUT_PATH, plays):
    opps, truth = plays.load(DATA_PATH)
    # If you bring observational data but no randomised sample, the simulated holdout is used so the
    # evaluation cells still run. Their numbers then say nothing about your data.
    holdout, holdout_truth = plays.load_holdout(HOLDOUT_PATH)
    has_truth = truth is not None
    has_holdout_truth = holdout_truth is not None and (DATA_PATH is None or HOLDOUT_PATH is not None)
    if not has_holdout_truth:
        holdout_truth = None
    opps.head(8)
    return has_holdout_truth, has_truth, holdout, holdout_truth, opps, truth


@app.cell
def _(has_truth, mo, opps, truth):
    naive_gap = opps.loc[opps.play == 1, "won"].mean() - opps.loc[opps.play == 0, "won"].mean()
    mo.hstack([
        mo.stat(f"{len(opps):,}", label="Closed opportunities", caption=f"{opps.rep_id.nunique()} reps, {opps.play.mean():.0%} got the play"),
        mo.stat(f"{naive_gap:+.1%}", label="Rung 1: win-rate gap, play minus no play", caption="What the dashboard shows"),
        mo.stat(f"{truth['ate_won']:+.1%}" if has_truth else "unknown", label="Rung 2: true average effect",
                caption="Known only because the data is simulated"),
        mo.stat(f"{truth['share_negative']:.0%}" if has_truth else "unknown", label="Deals the play would hurt",
                caption="True effect below zero"),
    ], justify="start", gap=2)
    return (naive_gap,)


@app.cell
def _(has_truth, mo, np, opps, plays, plt, truth):
    def effect_picture():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
        seg_colors = dict(zip(plays.SEGMENTS, ["#2f6fde", "#d9822b", "#101828"]))
        if has_truth:
            tau = truth["latent"]["tau"].to_numpy()
            for seg_name in plays.SEGMENTS:
                axes[0].hist(tau[(opps.segment == seg_name).to_numpy()], bins=np.linspace(-0.4, 0.5, 46), alpha=0.6,
                             color=seg_colors[seg_name], label=seg_name)
            axes[0].axvline(0, color="#667085", lw=1)
            axes[0].axvline(truth["ate_won"], color="#b42318", lw=1.5, ls="--", label="ATE")
            axes[0].set_xlabel("True effect of the play on win probability")
            axes[0].set_ylabel("Deals")
            axes[0].legend(frameon=False, fontsize=8)
            cell = opps.assign(tau=tau).groupby(["segment", "competitor"], observed=True)["tau"].mean().unstack()
            axes[1].set_title("True mean effect by segment and competitor", fontsize=10, loc="left")
        else:
            wins = opps.groupby(["segment", "competitor", "play"], observed=True)["won"].mean().unstack()
            cell = (wins[1] - wins[0]).unstack()
            axes[0].hist(opps.engagement, bins=40, color="#2f6fde")
            axes[0].set_xlabel("engagement")
            axes[1].set_title("NAIVE win-rate gap by segment and competitor", fontsize=10, loc="left")
        xs = np.arange(len(cell))
        axes[1].bar(xs - 0.2, cell[0], 0.4, color="#98a2b3", label="No competitor")
        axes[1].bar(xs + 0.2, cell[1], 0.4, color="#2f6fde", label="Competitor in deal")
        axes[1].axhline(0, color="#101828", lw=1)
        axes[1].set_xticks(xs, cell.index)
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return fig

    mo.vstack([effect_picture(), mo.md(
        "The naive gap is about three times the true average effect, and the average hides the part "
        "that matters. The play wins contested Enterprise deals, does little for deals that were going to "
        "close anyway, and **loses** small uncontested deals, where a VP call adds a stakeholder to a simple purchase."
        if has_truth else "No answer key for your data: the right panel is the naive gap, shown only to orient you.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Model and identify: the same DAG, asked once per stratum

    **Query.** $\tau(x) = E[\text{won}_{\text{play}=1} - \text{won}_{\text{play}=0} \mid X = x]$ for
    $x$ = segment, deal size, competitor presence and engagement, and later for each rep.

    **Model.** Reps spend the VP on deals that look big and look healthy. Senior reps ask more often,
    and senior reps also win more for reasons unrelated to the play (`rep_skill`, latent). `buyer_urgency`
    is latent too, and it affects only the outcome.
    """)
    return


@app.cell
def _(ck, plays):
    ck.dags.draw(plays.OPP_DAG, latent=plays.OPP_LATENT, treatment="play", outcome="won",
                 adjusted=plays.BACKDOOR_SET, figsize=(10, 4.8))
    return


@app.cell
def _(CausalModel, ck, mo, opps, plays):
    def identify():
        valid = ck.dags.is_valid_backdoor_set(plays.OPP_DAG, "play", "won", plays.BACKDOOR_SET)
        without_tenure = ck.dags.is_valid_backdoor_set(plays.OPP_DAG, "play", "won", [c for c in plays.BACKDOOR_SET if c != "rep_tenure_years"])
        with_booked = ck.dags.is_valid_backdoor_set(plays.OPP_DAG, "play", "won", plays.BACKDOOR_SET + ["booked_acv"])
        model = CausalModel(data=opps.assign(segment=opps.segment.cat.codes.astype(float)), treatment="play",
                            outcome="won", graph=ck.dags.to_dot(plays.OPP_DAG))
        estimand = model.identify_effect()
        text = mo.md(f"""
    | Adjustment set | Valid by the backdoor criterion? |
    |---|---|
    | `{plays.BACKDOOR_SET}` | **{valid}** |
    | the same without `rep_tenure_years` | **{without_tenure}** |
    | the same plus `booked_acv` | **{with_booked}** |

    DoWhy agrees. Its backdoor estimand conditions on `{sorted(estimand.get_backdoor_variables())}`.
    """)
        return model, estimand, text

    dowhy_model, dowhy_estimand, identify_text = identify()
    identify_text
    return dowhy_estimand, dowhy_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Identify.** The set that closes every backdoor path for the ATE closes it for every CATE whose
    conditioning variables are pre-treatment. So $\tau(x)$ is identified by

    $$\tau(x) = E[Y \mid T=1, X=x, W] - E[Y \mid T=0, X=x, W] \text{ averaged over } W \mid X = x$$

    where $W$ is the rest of the backdoor set. Two things can still go wrong stratum by stratum.

    - **Conditioning on a post-treatment variable.** `booked_acv` is zero for lost deals, so it is a
      descendant of the outcome. "CATE among deals that booked more than \$50k" is not a CATE. Define
      subgroups with pre-treatment columns only.
    - **Positivity.** The estimand needs treated and untreated deals at each $x$. Reps almost never
      spend the VP on a cold SMB deal. In such a stratum the formula is valid and the data to
      evaluate it is missing. Any model will still return a number there, by extrapolation.

    Use the controls to walk the strata. Watch the count of treated deals and the overlap of the
    estimated propensity scores.
    """)
    return


@app.cell
def _(mo, plays):
    stratum_segment = mo.ui.dropdown(["All"] + plays.SEGMENTS, value="SMB", label="Segment")
    stratum_competitor = mo.ui.dropdown(["Any", "No competitor", "Competitor"], value="Any", label="Competitor")
    stratum_engagement = mo.ui.dropdown(["Any", "Low third", "Middle third", "High third"], value="Low third", label="Engagement")
    mo.hstack([stratum_segment, stratum_competitor, stratum_engagement], justify="start", gap=2)
    return stratum_competitor, stratum_engagement, stratum_segment


@app.cell
def _(opps, smf):
    propensity_fit = smf.logit("play ~ C(segment) + np.log(deal_size) + competitor + engagement + rep_tenure_years",
                               data=opps.assign(segment=opps.segment.astype(str))).fit(disp=0)
    propensity_hat = propensity_fit.predict(opps.assign(segment=opps.segment.astype(str))).to_numpy()
    return (propensity_hat,)


@app.cell
def _(mo, np, opps, plt, propensity_hat, stratum_competitor, stratum_engagement, stratum_segment):
    def stratum_view():
        mask = np.ones(len(opps), dtype=bool)
        if stratum_segment.value != "All":
            mask &= (opps.segment == stratum_segment.value).to_numpy()
        if stratum_competitor.value != "Any":
            mask &= (opps.competitor == int(stratum_competitor.value == "Competitor")).to_numpy()
        if stratum_engagement.value != "Any":
            cuts = np.quantile(opps.engagement, [1 / 3, 2 / 3])
            band = np.digitize(opps.engagement, cuts)
            mask &= band == ["Low third", "Middle third", "High third"].index(stratum_engagement.value)
        treated = mask & (opps.play == 1).to_numpy()
        control = mask & (opps.play == 0).to_numpy()
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        bins = np.linspace(0, 1, 41)
        ax.hist(propensity_hat[control], bins=bins, alpha=0.6, color="#98a2b3", label="No play")
        ax.hist(propensity_hat[treated], bins=bins, alpha=0.6, color="#2f6fde", label="Play")
        ax.set_xlabel("Estimated probability the rep uses the play")
        ax.set_ylabel("Deals")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        n_t, n_c = int(treated.sum()), int(control.sum())
        thin = min(n_t, n_c) < 100
        verdict = (f"Only **{min(n_t, n_c)}** deals in the smaller arm. A CATE here leans on the model's functional form more than on data."
                   if thin else f"Both arms have at least {min(n_t, n_c)} deals. The data can speak for this stratum.")
        return mo.vstack([
            mo.hstack([mo.stat(f"{n_t:,}", label="Treated deals in stratum"), mo.stat(f"{n_c:,}", label="Untreated deals in stratum"),
                       mo.stat(f"{(n_t / max(n_t + n_c, 1)):.0%}", label="Share treated")], justify="start", gap=2),
            fig, mo.callout(mo.md(verdict), kind="warn" if thin else "success")])

    stratum_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Why ranking by propensity to win is the wrong ranking

    RevOps already has a win-probability score. The tempting policy is to give the play to the
    highest-scored deals. Cross each deal's two potential outcomes and you get four kinds of deal:

    | | Wins **without** the play | Loses **without** the play |
    |---|---|---|
    | **Wins with the play** | Sure thing: effect 0, cost wasted | Persuadable: effect +1, this is the target |
    | **Loses with the play** | Sleeping dog: effect −1, the play does harm | Lost cause: effect 0, cost wasted |

    A win-probability model ranks by $P(Y \mid X)$, a rung-1 quantity. Its top is full of sure things.
    An uplift model ranks by $\tau(x)$, a rung-2 quantity. Those two rankings agree only by accident,
    and here they disagree: the play does most where the deal is contested, and contested deals have
    middling win probabilities.

    The cell below builds both scores from the observational deals. The win score is a gradient
    boosted classifier of `won` on the pre-treatment columns. The uplift score is the simplest
    possible CATE model: one win model for deals that got the play, one for deals that did not, and
    the difference of their predictions (a **T-learner**, written by hand). Both are then applied to a
    separate set of deals where the play was assigned by coin flip.
    """)
    return


@app.cell
def _(HistGradientBoostingClassifier, holdout, np, opps, pd):
    def ml_features(df):
        """Pre-treatment covariates as a numeric matrix. The whole backdoor set is in here."""
        return pd.DataFrame({
            "seg_mid_market": (df.segment == "Mid-Market").astype(float),
            "seg_enterprise": (df.segment == "Enterprise").astype(float),
            "log_deal_size": np.log(df.deal_size.astype(float)),
            "competitor": df.competitor.astype(float),
            "engagement": df.engagement.astype(float),
            "rep_tenure_years": df.rep_tenure_years.astype(float),
        })

    def new_classifier():
        return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)

    def fit_scores():
        X, t, y = ml_features(opps).to_numpy(), opps.play.to_numpy(), opps.won.to_numpy()
        Xh = ml_features(holdout).to_numpy()
        risk = new_classifier().fit(X, y)                       # what RevOps has: P(win | X), play ignored
        arm1 = new_classifier().fit(X[t == 1], y[t == 1])       # T-learner: one outcome model per arm
        arm0 = new_classifier().fit(X[t == 0], y[t == 0])
        return risk.predict_proba(Xh)[:, 1], arm1.predict_proba(Xh)[:, 1] - arm0.predict_proba(Xh)[:, 1]

    X_obs = ml_features(opps).to_numpy()
    X_holdout = ml_features(holdout).to_numpy()
    risk_score_holdout, hand_uplift_holdout = fit_scores()
    return X_holdout, X_obs, hand_uplift_holdout, ml_features, new_classifier, risk_score_holdout


@app.cell
def _(has_holdout_truth, holdout, holdout_truth, np):
    holdout_tau_true = holdout_truth["latent"]["tau"].to_numpy() if has_holdout_truth else None

    def incremental_wins(score, frac, tau=None):
        """Extra wins from giving the play to the top `frac` of holdout deals ranked by `score`.

        With the simulator's truth: the sum of true effects in the selected group. Without it:
        (win rate of treated minus win rate of untreated, within the selected group) x group size,
        which is unbiased because the holdout was randomised.
        """
        k = int(round(frac * len(score)))
        top = np.argsort(-np.asarray(score), kind="stable")[:k]
        if tau is not None:
            return float(tau[top].sum())
        y, t = holdout.won.to_numpy()[top], holdout.play.to_numpy()[top]
        if t.sum() == 0 or (1 - t).sum() == 0:
            return float("nan")
        return float((y[t == 1].mean() - y[t == 0].mean()) * k)

    def uplift_curve(score, tau=None, grid=np.linspace(0.05, 1.0, 20)):
        return grid, np.array([incremental_wins(score, f, tau) for f in grid])
    return holdout_tau_true, incremental_wins, uplift_curve


@app.cell
def _(mo):
    budget_share = mo.ui.slider(5, 100, 5, value=25, label="Share of deals that get the play (%)", show_value=True)
    budget_share
    return (budget_share,)


@app.cell
def _(budget_share, hand_uplift_holdout, has_holdout_truth, holdout, holdout_tau_true, incremental_wins, mo, np, plt,
      risk_score_holdout, uplift_curve):
    def ranking_demo():
        frac = budget_share.value / 100
        rankings = {"Rank by win probability": (risk_score_holdout, "#d9822b"),
                    "Rank by estimated uplift": (hand_uplift_holdout, "#2f6fde")}
        if has_holdout_truth:
            rankings["Oracle: rank by true effect"] = (holdout_tau_true, "#101828")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        total = incremental_wins(np.zeros(len(holdout)), 1.0, holdout_tau_true)
        ax.plot([0, 100], [0, total], color="#98a2b3", ls=":", label="Random selection")
        stats = [mo.stat(f"{total * frac:+.0f}", label="Random selection", caption="extra wins")]
        for name, (score, color) in rankings.items():
            grid, wins = uplift_curve(score, holdout_tau_true)
            ax.plot(np.r_[0, grid * 100], np.r_[0, wins], color=color, label=name)
            stats.append(mo.stat(f"{incremental_wins(score, frac, holdout_tau_true):+.0f}", label=name, caption="extra wins"))
        ax.axvline(budget_share.value, color="#667085", lw=1)
        ax.axhline(0, color="#667085", lw=0.6)
        ax.set_xlabel("Share of deals given the play (%)")
        ax.set_ylabel(f"Incremental wins among {len(holdout):,} deals")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        source = ("Curves use the simulator's true effects." if has_holdout_truth else
                  "No answer key: curves are estimated from the randomised holdout (treated minus untreated win rate in the selected group).")
        return mo.vstack([mo.hstack(stats, justify="start", gap=2), fig, mo.md(source)])

    ranking_demo()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move the slider to 25%. Ranking by win probability does **worse than picking deals at random**, and
    in the simulated data it loses deals outright: the top of the win-probability list is uncontested,
    well-engaged SMB business, which is where the sleeping dogs live. The uplift ranking gets most of
    the oracle's gain from a model that took four lines.

    Every curve ends at the same point, because treating everyone is the same policy whatever the
    ranking. A curve that rises above its end point and comes back down means some deals have negative
    effects, and the peak says where to stop.

    The win-probability model is a fine model. It answers "which deals will close?", which is the right
    question for a forecast. Targeting asks "which deals will close **because of the play**?".

    ## 4. Bayesian CATE models

    The hand-made T-learner gives a ranking and no uncertainty. The decision in section 8 needs
    $P(\tau(x) \cdot \text{value} > \text{cost})$ for each deal, so we want a posterior.

    ### 4a. An interaction model with regularising priors

    $$\text{logit}\,P(\text{won}) = \alpha_{\text{seg}} + z^\top\beta + \text{play}\cdot\big(\delta_{\text{seg}} + m^\top\gamma\big)$$

    $z$ holds the confounders (deal size, competitor, engagement, rep tenure). $m$ holds the effect
    modifiers: competitor, deal size, engagement, and competitor crossed with segment. The play's effect
    on the logit scale for a deal is $\delta_{\text{seg}} + m^\top\gamma$.

    Each interaction is a separate chance to fit noise. The prior on $\delta$ and $\gamma$ is the
    control. Use the slider to see what a prior standard deviation implies for the uplift of a deal
    that would win 40% of the time without the play.
    """)
    return


@app.cell
def _(mo):
    prior_sd_slider = mo.ui.slider(0.1, 3.0, 0.1, value=0.5, label="Prior sd of each play coefficient (logit scale)", show_value=True)
    prior_sd_slider
    return (prior_sd_slider,)


@app.cell
def _(mo, np, plt, prior_sd_slider):
    def prior_uplift_view(sd, n_terms=3, base=0.4, n=20_000):
        rng = np.random.default_rng(0)
        # delta_seg plus the modifier terms that are switched on for a contested deal of typical size and engagement
        effect = rng.normal(0, sd, size=(n, n_terms)).sum(axis=1)
        logit_base = np.log(base / (1 - base))
        uplift = 1 / (1 + np.exp(-(logit_base + effect))) - base
        fig, ax = plt.subplots(figsize=(6.5, 2.4))
        ax.hist(uplift, bins=np.linspace(-base, 1 - base, 61), color="#2f6fde")
        ax.set_xlabel("Prior uplift in win probability for a deal at 40% baseline")
        ax.set_yticks([])
        fig.tight_layout()
        big = np.mean(np.abs(uplift) > 0.25)
        return mo.vstack([fig, mo.md(
            f"With sd = {sd:.1f}, the prior puts **{big:.0%}** of its mass on the play moving this deal's win "
            f"probability by more than 25 points in either direction. Central 89% of prior uplift: "
            f"[{np.quantile(uplift, 0.055):+.2f}, {np.quantile(uplift, 0.945):+.2f}].")])

    prior_uplift_view(prior_sd_slider.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A sales play that moves a typical deal by 25 points would be the best play ever run. A prior sd
    of 0.5 still allows it, at low probability, and treats 5 to 15 points as ordinary. A prior sd of 2.5,
    the default in a lot of code, says that swings of 40 points are routine. We use 0.5.
    """)
    return


@app.cell
def _(holdout, np, opps, pd, plays):
    def make_design_spec(df):
        seg = df.segment.cat.codes.to_numpy()
        log_size = np.log(df.deal_size.to_numpy(float))
        seg_means = np.array([log_size[seg == s].mean() for s in range(3)])
        return {"seg_log_size_mean": seg_means, "log_size_sd": float((log_size - seg_means[seg]).std()),
                "tenure_mean": float(df.rep_tenure_years.mean()), "rep_levels": sorted(df.rep_id.unique())}

    def make_design(df, spec):
        """Arrays for the PyMC models. Scaling constants come from the training data (`spec`)."""
        seg = df.segment.cat.codes.to_numpy()
        size_z = (np.log(df.deal_size.to_numpy(float)) - spec["seg_log_size_mean"][seg]) / spec["log_size_sd"]
        comp = df.competitor.to_numpy(float)
        eng = df.engagement.to_numpy(float)
        return {
            "seg": seg,
            "rep": pd.Categorical(df.rep_id, categories=spec["rep_levels"]).codes,   # -1 for a rep not seen in training
            "Z": np.c_[size_z, comp, eng, df.rep_tenure_years.to_numpy(float) - spec["tenure_mean"]],
            "M": np.c_[comp, size_z, eng, comp * (seg == 1), comp * (seg == 2)],
            "play": df.play.to_numpy(float),
            "won": df.won.to_numpy(int),
        }

    design_spec = make_design_spec(opps)
    design_obs = make_design(opps, design_spec)
    design_holdout = make_design(holdout, design_spec)
    model_coords = {
        "segment": plays.SEGMENTS,
        "covariate": ["size_z", "competitor", "engagement", "rep_tenure"],
        "modifier": ["competitor", "size_z", "engagement", "competitor_x_mid_market", "competitor_x_enterprise"],
        "rep": design_spec["rep_levels"],
    }
    return design_holdout, design_obs, model_coords


@app.cell
def _(model_coords, np, pm, pt):
    def build_cate_model(dz, hierarchical, play_sd=0.5):
        """Logistic outcome model with treatment-by-covariate interactions.

        hierarchical=False: independent regularising priors on every play coefficient.
        hierarchical=True: segment effects partially pooled, plus rep-level varying intercepts and
        varying play effects, all non-centered.
        """
        with pm.Model(coords=model_coords) as model:
            alpha = pm.Normal("alpha", 0, 1.5, dims="segment")
            beta = pm.Normal("beta", 0, 1, dims="covariate")
            gamma = pm.Normal("gamma", 0, play_sd, dims="modifier")
            base = alpha[dz["seg"]] + pt.dot(dz["Z"], beta)
            if hierarchical:
                mu_delta = pm.Normal("mu_delta", 0, play_sd)
                sd_segment = pm.HalfNormal("sd_segment", play_sd)
                z_segment = pm.ZeroSumNormal("z_segment", 1, dims="segment")
                delta = pm.Deterministic("delta", mu_delta + sd_segment * z_segment, dims="segment")
                sd_rep_base = pm.HalfNormal("sd_rep_base", 0.5)
                sd_rep_play = pm.HalfNormal("sd_rep_play", 0.3)
                z_rep_base = pm.Normal("z_rep_base", 0, 1, dims="rep")
                z_rep_play = pm.Normal("z_rep_play", 0, 1, dims="rep")
                rep_base = pm.Deterministic("rep_base", sd_rep_base * z_rep_base, dims="rep")
                rep_play = pm.Deterministic("rep_play", sd_rep_play * z_rep_play, dims="rep")
                base = base + rep_base[dz["rep"]]
                effect = delta[dz["seg"]] + pt.dot(dz["M"], gamma) + rep_play[dz["rep"]]
            else:
                delta = pm.Normal("delta", 0, play_sd, dims="segment")
                effect = delta[dz["seg"]] + pt.dot(dz["M"], gamma)
            pm.Bernoulli("won", logit_p=base + dz["play"] * effect, observed=dz["won"])
        return model

    def cate_draws(draws, dz):
        """g-computation: for each posterior draw and each deal, P(win | play) - P(win | no play).

        `draws` is az.extract(...) output (dims: ..., sample). Returns an array (sample, deal)."""
        base = draws["alpha"].values.T[:, dz["seg"]] + draws["beta"].values.T @ dz["Z"].T
        effect = draws["delta"].values.T[:, dz["seg"]] + draws["gamma"].values.T @ dz["M"].T
        if "rep_play" in draws:
            known = dz["rep"] >= 0   # a rep the model never saw gets the population-average rep effect, zero
            base = base + np.where(known, draws["rep_base"].values.T[:, dz["rep"]], 0.0)
            effect = effect + np.where(known, draws["rep_play"].values.T[:, dz["rep"]], 0.0)
        return 1 / (1 + np.exp(-(base + effect))) - 1 / (1 + np.exp(-base))
    return build_cate_model, cate_draws


@app.cell
def _(az, build_cate_model, cate_draws, design_obs, mo, np, opps, plt, pm):
    interaction_model = build_cate_model(design_obs, hierarchical=False)

    def prior_check(model, title):
        with model:
            prior = pm.sample_prior_predictive(draws=400, random_seed=9)
        win_rate = prior["prior_predictive"]["won"].values.reshape(400, -1).mean(axis=1)
        tau = cate_draws(az.extract(prior, group="prior"), design_obs)
        fig, axes = plt.subplots(1, 3, figsize=(10, 2.5))
        axes[0].hist(win_rate, bins=30, color="#98a2b3")
        axes[0].axvline(opps.won.mean(), color="#b42318", lw=1.5)
        axes[0].set_xlabel("Prior predictive overall win rate\n(red: observed)")
        axes[1].hist(tau.mean(axis=1), bins=30, color="#2f6fde")
        axes[1].set_xlabel("Prior ATE of the play")
        axes[2].hist(tau.std(axis=1), bins=30, color="#d9822b")
        axes[2].set_xlabel("Prior sd of CATE across deals")
        for ax in axes:
            ax.set_yticks([])
        fig.suptitle(title, fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        return fig, float(np.quantile(np.abs(tau.mean(axis=1)), 0.89)), np.quantile(tau.std(axis=1), [0.055, 0.945])

    interaction_prior_fig, interaction_prior_ate89, interaction_prior_spread = prior_check(interaction_model, "Interaction model: prior predictive")
    mo.vstack([interaction_prior_fig, mo.md(
        f"Before seeing data the model allows any overall win rate, keeps 89% of prior ATEs within "
        f"±{interaction_prior_ate89:.2f}, and expects the sd of the CATE across deals to be between "
        f"{interaction_prior_spread[0]:.2f} and {interaction_prior_spread[1]:.2f}. That is a wide and sane starting position for a sales play.")])
    return interaction_model, prior_check


@app.cell
def _(ck, interaction_model, pm):
    with interaction_model:
        interaction_idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=9, progressbar=False)
    ck.check.diagnostics(interaction_idata)
    return (interaction_idata,)


@app.cell
def _(interaction_idata, interaction_model, mo, np, opps, plt, pm):
    def ppc_by_cell(model, idata, group_cols, title, seed=1):
        """Posterior predictive check: win rate in each cell of `group_cols`, observed vs replicated."""
        with model:
            ppc = pm.sample_posterior_predictive(idata["posterior"].isel(draw=slice(None, None, 4)),
                                                 progressbar=False, random_seed=seed)
        rep = ppc["posterior_predictive"]["won"].values.reshape(-1, len(opps))
        keys = opps[group_cols].astype(str).agg(" · ".join, axis=1).to_numpy()
        labels = sorted(set(keys))
        obs = np.array([opps.won.to_numpy()[keys == k].mean() for k in labels])
        sims = np.array([rep[:, keys == k].mean(axis=1) for k in labels])
        lo, hi = np.quantile(sims, [0.055, 0.945], axis=1)
        fig, ax = plt.subplots(figsize=(9, 2.8))
        xs = np.arange(len(labels))
        ax.vlines(xs, lo, hi, color="#2f6fde", lw=5, alpha=0.5, label="89% posterior predictive")
        ax.plot(xs, obs, "o", color="#101828", ms=4, label="Observed")
        ax.set_xticks(xs, labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Win rate")
        ax.set_title(title, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return fig, float(np.mean((obs >= lo) & (obs <= hi)))

    interaction_ppc_fig, interaction_ppc_cover = ppc_by_cell(
        interaction_model, interaction_idata, ["segment", "competitor", "play"],
        "Interaction model: win rate by segment · competitor · play")
    mo.vstack([interaction_ppc_fig, mo.md(
        f"The model reproduces the win rate in {interaction_ppc_cover:.0%} of the twelve cells within its 89% "
        "interval. The cells are the ones the CATE is built from, which makes this check more useful than "
        "an overall win rate.")])
    return (ppc_by_cell,)


@app.cell
def _(az, cate_draws, design_holdout, design_obs, has_truth, interaction_idata, mo, np, opps, pd, plays, truth):
    interaction_draws = az.extract(interaction_idata, num_samples=800, random_seed=9)
    interaction_tau_obs = cate_draws(interaction_draws, design_obs)
    interaction_tau_holdout = cate_draws(interaction_draws, design_holdout)

    def cate_table(tau, label):
        seg = opps.segment.to_numpy()
        rows = [("All deals (ATE)", tau.mean(axis=1), truth["ate_won"] if has_truth else None)]
        rows += [(s, tau[:, seg == s].mean(axis=1), truth["cate_won"][s] if has_truth else None) for s in plays.SEGMENTS]
        dogs = ((opps.segment == "SMB") & (opps.competitor == 0)).to_numpy()
        rows.append(("SMB, no competitor", tau[:, dogs].mean(axis=1), truth["cate_sleeping_dogs"] if has_truth else None))
        return pd.DataFrame({
            "subgroup": [r[0] for r in rows],
            f"{label}: posterior mean": [r[1].mean() for r in rows],
            "89% lower": [np.quantile(r[1], 0.055) for r in rows],
            "89% upper": [np.quantile(r[1], 0.945) for r in rows],
            "P(effect < 0)": [(r[1] < 0).mean() for r in rows],
            "truth": [r[2] if r[2] is not None else np.nan for r in rows],
        }).round(3)

    interaction_cate_table = cate_table(interaction_tau_obs, "interaction model")
    mo.vstack([mo.md("**Effect of the play on win probability, by subgroup** (posterior over the subgroup's mean CATE):"),
               interaction_cate_table])
    return cate_table, interaction_tau_holdout, interaction_tau_obs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each row is computed the same way: for every posterior draw, predict each deal's win probability
    with and without the play, subtract, and average over the deals in the subgroup. This is
    g-computation, and it puts the logit-scale coefficients on the scale the CRO reads.

    The model finds the sign change. The play helps Enterprise and Mid-Market and hurts uncontested SMB
    deals, with posterior probability near 1 that the SMB effect is negative. The ATE interval is wide
    relative to its mean, which is the right reading of this data: the average of large positive and
    negative effects is a small number estimated with noise.

    ### 4b. Hierarchical varying effects: segments and reps

    Forty reps run the play, and some run it better than others. Asking "what is the play's effect for
    rep R17?" is a CATE with forty strata and about 150 deals in each. Estimated one rep at a time the
    answers are mostly noise. A hierarchical model lets each rep's effect deviate from the population
    by an amount whose scale is learned from all reps together:

    $$\delta_{\text{seg}} = \mu_\delta + \sigma_{\text{seg}}\, z_{\text{seg}}, \qquad
    \text{rep effect}_r = \sigma_{\text{rep}}\, z_r, \qquad z \sim N(0, 1)$$

    Both layers are non-centered. With three segments $\sigma_{\text{seg}}$ is weakly identified, so
    $z_{\text{seg}}$ is constrained to sum to zero, which separates the mean effect from the deviations.
    Reps also get a varying intercept, since rep skill moves the baseline win rate.
    """)
    return


@app.cell
def _(build_cate_model, design_obs, mo, prior_check):
    hier_model = build_cate_model(design_obs, hierarchical=True)
    hier_prior_fig, hier_prior_ate89, hier_prior_spread = prior_check(hier_model, "Hierarchical model: prior predictive")
    mo.vstack([hier_prior_fig, mo.md(
        f"The extra layers widen the prior a little (89% of prior ATEs within ±{hier_prior_ate89:.2f}). "
        "It still treats large effects as possible and unusual.")])
    return (hier_model,)


@app.cell
def _(ck, hier_model, pm):
    with hier_model:
        hier_idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=9, target_accept=0.95, progressbar=False)
    ck.check.diagnostics(hier_idata)
    return (hier_idata,)


@app.cell
def _(hier_idata, hier_model, mo, ppc_by_cell):
    hier_ppc_fig, hier_ppc_cover = ppc_by_cell(hier_model, hier_idata, ["rep_id"], "Hierarchical model: win rate by rep", seed=2)
    mo.vstack([hier_ppc_fig, mo.md(f"Observed win rate inside the 89% predictive interval for {hier_ppc_cover:.0%} of reps.")])
    return


@app.cell
def _(az, cate_draws, cate_table, design_holdout, design_obs, hier_idata, mo, np):
    hier_draws = az.extract(hier_idata, num_samples=800, random_seed=9)
    hier_tau_obs = cate_draws(hier_draws, design_obs)
    hier_tau_holdout = cate_draws(hier_draws, design_holdout)
    hier_sd_rep = hier_idata["posterior"]["sd_rep_play"].values.ravel()
    mo.vstack([
        cate_table(hier_tau_obs, "hierarchical model"),
        mo.md(f"Between-rep sd of the play effect on the logit scale: posterior mean **{hier_sd_rep.mean():.2f}**, "
              f"89% interval [{np.quantile(hier_sd_rep, 0.055):.2f}, {np.quantile(hier_sd_rep, 0.945):.2f}] "
              "(the simulator used 0.25). Reps differ, by less than a per-rep table would suggest. Section 9 returns to this."),
    ])
    return hier_tau_holdout, hier_tau_obs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4c. BART as the outcome model (optional, off by default)

    Bayesian additive regression trees replace the hand-written interactions with a sum of small trees
    over `[X, play]`, and the CATE is again the difference of two predictions. It is attractive
    because you do not choose the modifiers. It is off by default here for three reasons that I
    checked on this data and that you should know before using it at work.

    - **Diagnostics.** On a 2,000-deal subsample with 50 trees and 4 × 1,000 draws (about 20 seconds),
      the pointwise R-hat reached 1.4 and the segment-level CATEs had bulk ESS between 100 and 300. That
      fails the standard every other model in this course is held to. Tree samplers mix slowly; this is
      typical and it takes much longer runs to fix.
    - **Shrinkage toward no heterogeneity.** With the treatment as one more column, the BART prior
      splits on it rarely. The fit put the SMB effect at about 0 (truth −0.08) and Enterprise at +0.14
      (truth +0.23). Bayesian causal forests exist to fix this by giving the treatment effect its own
      forest and prior. That model is not in pymc-bart.
    - **No rep hierarchy.** Forty reps as a tree feature is forty noisy splits. Partial pooling is not
      available inside the trees.

    Set `RUN_BART = True` to run it and see for yourself. Read its numbers as a flexible cross-check
    on the parametric models, with the diagnostics above in mind.
    """)
    return


@app.cell
def _():
    RUN_BART = False
    return (RUN_BART,)


@app.cell
def _(RUN_BART, az, has_truth, mo, np, opps, pd, plays, pm, truth, X_obs):
    def run_bart(n_sub=2000, n_trees=50):
        import pymc_bart as pmb
        import xarray as xr

        rng = np.random.default_rng(0)
        rows = np.sort(rng.choice(len(opps), size=min(n_sub, len(opps)), replace=False))
        X = np.c_[X_obs[rows], opps.play.to_numpy(float)[rows]]
        y = opps.won.to_numpy()[rows]
        with pm.Model():
            f = pmb.BART("f", X=X, Y=y, m=n_trees)
            pm.Bernoulli("won", logit_p=f, observed=y)
            idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=9, progressbar=False)
        # pymc-bart keeps the sampled trees on the op. Evaluate every draw at play=1 and play=0.
        sampler = pmb.utils._get_posterior_sampler(f.owner.op)
        every_draw = list(range(sampler.n_draws))

        def predict(play_value):
            X_cf = X.copy()
            X_cf[:, -1] = play_value
            return 1 / (1 + np.exp(-sampler.sample_posterior(np.ascontiguousarray(X_cf), every_draw, None)[:, 0, :]))

        tau = predict(1.0) - predict(0.0)
        seg = opps.segment.to_numpy()[rows]
        groups = {"ATE": np.ones(len(rows), dtype=bool), **{s: seg == s for s in plays.SEGMENTS}}
        functionals = xr.Dataset({k: (("chain", "draw"), tau[:, m].mean(axis=1).reshape(4, -1)) for k, m in groups.items()})
        summary = az.summary(functionals)[["mean", "eti89_lb", "eti89_ub", "ess_bulk", "r_hat"]]
        if has_truth:
            true_tau = truth["latent"]["tau"].to_numpy()[rows]
            summary["truth"] = [true_tau[m].mean() for m in groups.values()]
        f_rhat = float(az.summary(idata, var_names=["f"])["r_hat"].max())
        return mo.vstack([mo.md(f"BART on {len(rows):,} deals. Max pointwise R-hat of `f`: **{f_rhat:.2f}**. Subgroup CATEs:"),
                          pd.DataFrame(summary).round(3)])

    run_bart() if RUN_BART else mo.md("`RUN_BART = False`: skipped.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Meta-learners and double ML with EconML

    A meta-learner is a recipe that turns any supervised learner into a CATE estimator. All of them
    assume the same identification as section 2. They differ in what they regularise.

    | Learner | Recipe | Weak spot |
    |---|---|---|
    | **S** | One model of $Y$ on $(X, T)$. CATE = prediction at $T{=}1$ minus prediction at $T{=}0$ | Can ignore $T$ and shrink every effect toward zero |
    | **T** | One model per arm. CATE = difference | Two models' errors add; noisy where one arm is thin |
    | **X** | T-learner first, then model the imputed individual effects in each arm and blend with the propensity score | Needs a decent propensity model |
    | **DR** | Build a doubly robust pseudo-outcome from outcome and propensity models, regress it on $X$ | Pseudo-outcomes explode when propensities are near 0 or 1 |
    | **Double ML** | Residualise $Y$ and $T$ on $X$ with cross-fitting, regress residual on residual | The final stage imposes a form (here linear in $X$, or a causal forest) |

    All use the same gradient-boosted trees as base learners and the same backdoor set as features.
    """)
    return


@app.cell
def _(CausalForestDML, DRLearner, HistGradientBoostingRegressor, LinearDML, SLearner, TLearner, XLearner, X_holdout,
      X_obs, new_classifier, opps):
    def new_regressor():
        return HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)

    def fit_econml():
        y, t = opps.won.to_numpy(float), opps.play.to_numpy()
        learners = {
            "S-learner": SLearner(overall_model=new_regressor()),
            "T-learner": TLearner(models=new_regressor()),
            "X-learner": XLearner(models=new_regressor(), propensity_model=new_classifier()),
            "DR-learner": DRLearner(model_propensity=new_classifier(), model_regression=new_regressor(),
                                    model_final=new_regressor(), cv=3, min_propensity=0.02, random_state=0),
            "Linear DML": LinearDML(model_y=new_regressor(), model_t=new_classifier(), discrete_treatment=True, cv=3, random_state=0),
            "Causal forest DML": CausalForestDML(model_y=new_regressor(), model_t=new_classifier(), discrete_treatment=True,
                                                 cv=3, n_estimators=200, min_samples_leaf=20, random_state=0),
        }
        for est in learners.values():
            est.fit(y, t, X=X_obs)
        return learners

    econml_learners = fit_econml()
    econml_cate_obs = {name: est.effect(X_obs) for name, est in econml_learners.items()}
    econml_cate_holdout = {name: est.effect(X_holdout) for name, est in econml_learners.items()}
    return econml_cate_holdout, econml_cate_obs, econml_learners, new_regressor


@app.cell
def _(econml_cate_holdout, econml_cate_obs, has_truth, hier_tau_holdout, hier_tau_obs, interaction_tau_holdout,
      interaction_tau_obs, mo, np, pd, truth):
    cate_obs = {**econml_cate_obs, "Bayes: interactions": interaction_tau_obs.mean(axis=0), "Bayes: hierarchical": hier_tau_obs.mean(axis=0)}
    cate_holdout = {**econml_cate_holdout, "Bayes: interactions": interaction_tau_holdout.mean(axis=0),
                    "Bayes: hierarchical": hier_tau_holdout.mean(axis=0)}

    def scoreboard():
        rows = []
        for name, est in cate_obs.items():
            row = {"model": name, "ATE": est.mean(), "sd of CATE across deals": est.std(), "share of deals with CATE < 0": (est < 0).mean()}
            if has_truth:
                tau = truth["latent"]["tau"].to_numpy()
                row["RMSE vs true effect"] = np.sqrt(np.mean((est - tau) ** 2))
                row["correlation with true effect"] = np.corrcoef(est, tau)[0, 1]
            rows.append(row)
        if has_truth:
            tau = truth["latent"]["tau"].to_numpy()
            rows.append({"model": "TRUTH", "ATE": tau.mean(), "sd of CATE across deals": tau.std(), "share of deals with CATE < 0": (tau < 0).mean(),
                         "RMSE vs true effect": 0.0, "correlation with true effect": 1.0})
        return pd.DataFrame(rows).round(3)

    cate_scoreboard = scoreboard()
    mo.vstack([mo.md("**Eight CATE models, one identification strategy** (in-sample, against the simulator's truth where it exists):"), cate_scoreboard])
    return cate_holdout, cate_obs, cate_scoreboard


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table for three things.

    - Every model finds a substantial share of deals with a negative effect and an ATE of a few points.
      They share the adjustment set, so they share the identification. Had the set been wrong they
      would all have been wrong together.
    - The parametric Bayesian models have the lowest error here. That is partly because their
      interaction terms match how the simulator was written. On your data you will not know the form,
      and the tree-based learners are the check on whether a hand-picked set of modifiers missed something.
    - The DR-learner is the noisiest. Its pseudo-outcome divides by the propensity score, and
      section 2 showed strata where that score is small.

    ### Uncertainty in EconML, and the DoWhy route

    Meta-learners return point estimates. Asking for an interval without configuring inference fails:
    """)
    return


@app.cell
def _(BootstrapInference, HistGradientBoostingRegressor, TLearner, X_obs, dowhy_estimand, dowhy_model, econml_learners, mo,
      new_classifier, new_regressor, np, opps):
    def inference_notes():
        try:
            econml_learners["X-learner"].effect_interval(X_obs[:5])
            x_message = "no error"
        except Exception as err:  # the message is the lesson
            x_message = f"{type(err).__name__}: {err}"
        ldml_lo, ldml_hi = econml_learners["Linear DML"].ate_interval(X_obs, alpha=0.11)
        cf_lo, cf_hi = econml_learners["Causal forest DML"].ate_interval(X_obs, alpha=0.11)

        # A bootstrap makes a meta-learner's interval available. It refits the learner on every resample, so this
        # demo keeps it small: 1,500 deals, 20 resamples, a light base learner. `inference="bootstrap"` means 100.
        boot_rows = np.random.default_rng(0).choice(len(opps), size=min(1500, len(opps)), replace=False)
        boot = TLearner(models=HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=0))
        boot.fit(opps.won.to_numpy(float)[boot_rows], opps.play.to_numpy()[boot_rows], X=X_obs[boot_rows],
                 inference=BootstrapInference(n_bootstrap_samples=20, n_jobs=1))
        boot_lo, boot_hi = boot.effect_interval(X_obs[:1], alpha=0.11)

        # Through DoWhy: same estimators, with the graph, the estimand and the refuters attached.
        t_via_dowhy = dowhy_model.estimate_effect(
            dowhy_estimand, method_name="backdoor.econml.metalearners.TLearner",
            method_params={"init_params": {"models": new_regressor()}, "fit_params": {}})
        try:
            dowhy_model.estimate_effect(
                dowhy_estimand, method_name="backdoor.econml.metalearners.TLearner", confidence_intervals=True,
                method_params={"init_params": {"models": new_regressor()}, "fit_params": {}})
            dowhy_ci_message = "no error"
        except Exception as err:
            dowhy_ci_message = f"{type(err).__name__}: {err}"
        dml_via_dowhy = dowhy_model.estimate_effect(
            dowhy_estimand, method_name="backdoor.econml.dml.LinearDML", confidence_intervals=True,
            effect_modifiers=["competitor", "engagement"],
            method_params={"init_params": {"model_y": new_regressor(), "model_t": new_classifier(), "discrete_treatment": True},
                           "fit_params": {}})
        placebo = dowhy_model.refute_estimate(dowhy_estimand, dml_via_dowhy, method_name="placebo_treatment_refuter",
                                              placebo_type="permute", num_simulations=5, random_seed=0)
        return mo.md(f"""
    | What was asked | What came back |
    |---|---|
    | `XLearner.effect_interval(...)` after a plain `fit` | `{x_message}` |
    | `LinearDML.ate_interval(X, alpha=0.11)` | [{ldml_lo:+.3f}, {ldml_hi:+.3f}] (analytic, built in) |
    | `CausalForestDML.ate_interval(X, alpha=0.11)` | [{cf_lo:+.3f}, {cf_hi:+.3f}] (forest-based, built in) |
    | `TLearner.fit(..., inference=BootstrapInference(20))` on 1,500 deals, then `effect_interval` for deal 0 | [{float(boot_lo[0]):+.2f}, {float(boot_hi[0]):+.2f}] (20 refits) |
    | DoWhy → `backdoor.econml.metalearners.TLearner` | ATE {t_via_dowhy.value:+.3f}, per-deal CATEs in `.cate_estimates` |
    | the same with `confidence_intervals=True` | `{dowhy_ci_message}` |
    | DoWhy → `backdoor.econml.dml.LinearDML`, `confidence_intervals=True` | ATE {dml_via_dowhy.value:+.3f}, intervals returned |
    | DoWhy placebo refuter on the DML estimate (play permuted) | new effect {placebo.new_effect:+.3f}, p = {float(placebo.refutation_result['p_value']):.2f} |
    """)

    inference_notes()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rules in this environment (EconML 0.17, DoWhy 0.14):

    - S, T and X learners need `inference="bootstrap"` (100 refits) or a `BootstrapInference(...)` object at
      fit time. Budget for it. The bootstrap interval for one deal is wide, which is honest.
    - `DRLearner` with a non-linear final model has no interval. `LinearDRLearner`, `LinearDML` and
      `CausalForestDML` have built-in ones.
    - DoWhy passes `confidence_intervals=True` straight through, so it fails for the same learners.
    - The causal forest's ATE interval is much wider than linear DML's. The linear final stage buys
      precision with an assumption.
    - The placebo refuter permutes the play and re-estimates. An effect near zero is what a sound
      pipeline returns. It tests the estimator, and it cannot test the adjustment set.

    A Bayesian posterior is not the only route to uncertainty, and for a policy that needs the joint
    uncertainty over thousands of deals at once it is the most direct one. Section 8 uses it.

    ## 6. Is the CATE model any good? Evaluation without ground truth

    No deal shows its own effect, so there is no per-deal error to compute. What you can do is use a
    sample where the play was randomised (or one you trust as well adjusted) and check the model at the
    level of groups it defines.

    - **Uplift (Qini) curve.** Rank holdout deals by predicted CATE. For the top $k$, estimate
      incremental wins as (treated win rate − untreated win rate) × $k$. A good model's curve rises fast
      and sits above the diagonal.
    - **Calibration by CATE bin.** Cut the holdout into bins of predicted CATE. Within each bin the
      randomised difference in win rates should match the mean prediction.

    Both use only observed outcomes. Pick a model and compare what the holdout says with what the
    simulator knows.
    """)
    return


@app.cell
def _(cate_holdout, mo):
    eval_model = mo.ui.dropdown(list(cate_holdout), value="Bayes: hierarchical", label="CATE model to evaluate")
    eval_bins = mo.ui.slider(3, 10, 1, value=5, label="Calibration bins", show_value=True)
    mo.hstack([eval_model, eval_bins], justify="start", gap=2)
    return eval_bins, eval_model


@app.cell
def _(cate_holdout, eval_bins, eval_model, has_holdout_truth, holdout, holdout_tau_true, mo, np, plt, risk_score_holdout,
      uplift_curve):
    def evaluation_view():
        score = cate_holdout[eval_model.value]
        y, t = holdout.won.to_numpy(), holdout.play.to_numpy()
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        grid, est_curve = uplift_curve(score)
        _, risk_curve = uplift_curve(risk_score_holdout)
        axes[0].plot(np.r_[0, grid], np.r_[0, est_curve], color="#2f6fde", label=f"{eval_model.value}, estimated from holdout")
        axes[0].plot(np.r_[0, grid], np.r_[0, risk_curve], color="#d9822b", label="Win-probability ranking, estimated")
        if has_holdout_truth:
            _, true_curve = uplift_curve(score, holdout_tau_true)
            axes[0].plot(np.r_[0, grid], np.r_[0, true_curve], color="#101828", ls="--", label=f"{eval_model.value}, simulator truth")
        axes[0].plot([0, 1], [0, est_curve[-1]], color="#98a2b3", ls=":", label="Random")
        axes[0].set_xlabel("Share of holdout deals treated, best predicted first")
        axes[0].set_ylabel("Incremental wins")
        axes[0].set_title("Uplift curve", fontsize=10, loc="left")
        axes[0].legend(frameon=False, fontsize=7)

        edges = np.quantile(score, np.linspace(0, 1, eval_bins.value + 1))
        which = np.clip(np.digitize(score, edges[1:-1]), 0, eval_bins.value - 1)
        pred, obs, se, true_mean = [], [], [], []
        for b in range(eval_bins.value):
            in_bin = which == b
            y1, y0 = y[in_bin & (t == 1)], y[in_bin & (t == 0)]
            pred.append(score[in_bin].mean())
            obs.append(y1.mean() - y0.mean())
            se.append(np.sqrt(y1.var() / len(y1) + y0.var() / len(y0)))
            true_mean.append(holdout_tau_true[in_bin].mean() if has_holdout_truth else np.nan)
        pred, obs, se = np.array(pred), np.array(obs), np.array(se)
        lims = [min(pred.min(), (obs - 2 * se).min()) - 0.02, max(pred.max(), (obs + 2 * se).max()) + 0.02]
        axes[1].plot(lims, lims, color="#98a2b3", ls=":")
        axes[1].errorbar(pred, obs, yerr=1.96 * se, fmt="o", color="#2f6fde", capsize=3, label="Holdout: treated − untreated win rate")
        if has_holdout_truth:
            axes[1].plot(pred, true_mean, "x", color="#101828", ms=7, label="Simulator: true mean effect in bin")
        axes[1].axhline(0, color="#667085", lw=0.6)
        axes[1].set_xlabel("Mean predicted CATE in bin")
        axes[1].set_ylabel("Effect measured in bin")
        axes[1].set_title("Calibration by CATE bin", fontsize=10, loc="left")
        axes[1].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        slope = np.polyfit(pred, obs, 1, w=1 / se)[0]
        covered = np.mean(np.abs(obs - pred) <= 1.96 * se)
        return mo.vstack([fig, mo.md(
            f"Calibration slope **{slope:.2f}** (1 is ideal; below 1 means the model exaggerates differences between deals). "
            f"The prediction is inside the holdout's 95% interval in {covered:.0%} of bins.")])

    evaluation_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try:

    - **S-learner.** Its predictions are compressed toward zero: the calibration slope is above 1,
      because it under-states how different deals are.
    - **DR-learner and T-learner.** More spread than the holdout supports: slope below 1.
    - **More bins.** With ten bins each has about 400 deals and 200 per arm, so a standard error near
      5 points. The check is itself a set of small experiments. This is why CATE evaluation needs
      far more data than ATE evaluation.
    - The estimated uplift curve tracks the true curve closely enough to rank models. Its end point is
      the holdout's ATE estimate times the sample size, which has its own sampling error.

    Without a randomised sample, the same two plots can be drawn on held-out observational deals with
    inverse-propensity weights or doubly robust scores. Then the evaluation inherits the same
    untestable adjustment set as the model, and a shared hidden confounder would make both look good.
    Say so when you present it, and push for a small randomised holdout. Ten percent of deals for one
    quarter buys the plots above.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Against the simulator's truth

    This view exists only because the data is simulated. Use it to calibrate your trust in the
    holdout-based plots: models that looked good there should look good here.
    """)
    return


@app.cell
def _(cate_obs, eval_model, has_truth, mo, np, opps, plt, truth):
    def truth_scatter():
        if not has_truth:
            return mo.callout(mo.md("No answer key for your data. This is the normal situation: section 6 is all you get."), kind="info")
        tau, est = truth["latent"]["tau"].to_numpy(), cate_obs[eval_model.value]
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        colors = np.array(["#2f6fde", "#d9822b", "#101828"])[opps.segment.cat.codes.to_numpy()]
        ax.scatter(tau, est, s=3, alpha=0.3, c=colors)
        lims = [-0.45, 0.55]
        ax.plot(lims, lims, color="#98a2b3", ls=":")
        ax.axhline(0, color="#667085", lw=0.6)
        ax.axvline(0, color="#667085", lw=0.6)
        ax.set_xlabel("True effect for the deal")
        ax.set_ylabel(f"Estimated CATE: {eval_model.value}")
        fig.tight_layout()
        wrong_sign = np.mean(np.sign(est) != np.sign(tau))
        return mo.hstack([fig, mo.md(
            f"**{eval_model.value}**\n\n- RMSE {np.sqrt(np.mean((est - tau) ** 2)):.3f}\n- correlation {np.corrcoef(est, tau)[0, 1]:.2f}\n"
            f"- wrong sign for {wrong_sign:.0%} of deals\n\nBlue SMB, orange Mid-Market, black Enterprise. The vertical spread around "
            "the diagonal includes `buyer_urgency` and rep effects, which no covariate-based CATE can see. "
            "The true effect varies among deals with identical $x$; $\\tau(x)$ is their average.")], justify="start", gap=2)

    truth_scatter()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. From a CATE posterior to a policy

    The decision for one deal: use the play if the expected gain exceeds the cost.

    $$\text{net}_i = \tau(x_i) \times \text{deal size}_i - \text{cost}$$

    $\tau(x_i)$ is uncertain, so $\text{net}_i$ has a posterior. A policy that respects it:
    **treat deal $i$ if $P(\text{net}_i > 0) \ge$ a threshold you choose.** A threshold of 0.5 is close
    to "treat if the posterior mean is positive". Raise it when a wasted VP week is worse than a missed
    opportunity, for example when VP time is the binding constraint.

    The policy's value is the sum of $\text{net}_i$ over treated deals. Summing draw by draw keeps the
    correlation between deals (they share coefficients), so the interval on the total is honest. Adding
    up per-deal intervals would not be.

    The deals below are the randomised holdout, standing in for next quarter's open pipeline. The
    posterior is the hierarchical model's. Deal value is first-year contract value; swap in margin or
    lifetime value if that is how your CFO counts.
    """)
    return


@app.cell
def _(mo, plays):
    policy_threshold = mo.ui.slider(0.5, 0.95, 0.05, value=0.8, label="Treat if P(net gain > 0) is at least", show_value=True)
    policy_cost = mo.ui.slider(500, 15_000, 500, value=int(plays.PLAY_COST), label="Cost per use of the play ($)", show_value=True)
    mo.hstack([policy_threshold, policy_cost], justify="start", gap=2)
    return policy_cost, policy_threshold


@app.cell
def _(has_holdout_truth, hier_tau_holdout, holdout, holdout_tau_true, mo, np, pd, plt, policy_cost, policy_threshold,
      risk_score_holdout):
    def policy_value(treat, net_draws, true_net):
        draws = net_draws[:, treat].sum(axis=1)
        return {"deals treated": int(treat.sum()), "expected value ($M)": draws.mean() / 1e6,
                "89% lower": np.quantile(draws, 0.055) / 1e6, "89% upper": np.quantile(draws, 0.945) / 1e6,
                "true value ($M)": true_net[treat].sum() / 1e6 if true_net is not None else np.nan}, draws

    def policy_view(threshold, cost):
        size = holdout.deal_size.to_numpy(float)
        net_draws = hier_tau_holdout * size - cost                    # (draw, deal)
        p_positive = (net_draws > 0).mean(axis=0)
        true_net = holdout_tau_true * size - cost if has_holdout_truth else None
        chosen = p_positive >= threshold
        k = int(chosen.sum())
        by_risk = np.zeros(len(holdout), dtype=bool)
        by_risk[np.argsort(-risk_score_holdout)[:k]] = True
        policies = {"Posterior policy": chosen, "Same number of deals, top win probability": by_risk,
                    "Treat every deal": np.ones(len(holdout), dtype=bool)}
        if has_holdout_truth:
            policies["Oracle (true net > 0)"] = true_net > 0
        rows, draws = {}, {}
        for name, treat in policies.items():
            rows[name], draws[name] = policy_value(treat, net_draws, true_net)
        table = pd.DataFrame(rows).T.round(2)
        table["deals treated"] = table["deals treated"].astype(int)
        gain = draws["Posterior policy"] - draws["Treat every deal"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
        axes[0].hist(p_positive, bins=40, color="#2f6fde")
        axes[0].axvline(threshold, color="#b42318", lw=1.5)
        axes[0].set_xlabel("P(net gain > 0) per deal")
        axes[0].set_ylabel("Deals")
        axes[1].hist(draws["Posterior policy"] / 1e6, bins=40, color="#2f6fde", alpha=0.7, label="Posterior policy")
        axes[1].hist(draws["Treat every deal"] / 1e6, bins=40, color="#98a2b3", alpha=0.7, label="Treat every deal")
        if has_holdout_truth:
            axes[1].axvline(rows["Posterior policy"]["true value ($M)"], color="#101828", ls="--", lw=1.2, label="True value of posterior policy")
        axes[1].set_xlabel("Policy value, $M of first-year contract value net of play cost")
        axes[1].set_yticks([])
        axes[1].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        return mo.vstack([
            mo.hstack([mo.stat(f"{k:,}", label="Deals that get the play", caption=f"of {len(holdout):,}"),
                       mo.stat(f"${rows['Posterior policy']['expected value ($M)']:.1f}M", label="Expected policy value",
                               caption=f"89%: {rows['Posterior policy']['89% lower']:.1f} to {rows['Posterior policy']['89% upper']:.1f}"),
                       mo.stat(f"{(gain > 0).mean():.0%}", label="P(beats treating every deal)",
                               caption=f"expected gain ${gain.mean() / 1e6:.1f}M")], justify="start", gap=2),
            fig, table])

    policy_view(policy_threshold.value, policy_cost.value)
    return (policy_value,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What to notice as you move the sliders:

    - At the real cost the posterior policy treats under half of the deals and is worth more than
      treating all of them. The gain comes from **not** treating sleeping dogs and cheap deals, where
      the play costs more than it can return.
    - The win-probability policy, given the same number of plays, is worth a small fraction of that.
      Same budget, different ranking.
    - Raise the cost and the policy concentrates on large contested deals. Raise the threshold and
      fewer deals qualify, the expected value falls a little, and the interval tightens.
    - The dollar interval is wide. Deal sizes are skewed, so a few large Enterprise deals carry most
      of the value and most of the uncertainty. That is a fact about the business that a point
      estimate would hide.
    - The posterior policy's true value sits inside its interval. It does not have to: the interval is
      conditional on the DAG. A hidden confounder moves the whole posterior and the interval with it.

    ## 9. The subgroup-hunting trap

    Section 4b promised a return to the reps. The general problem: estimate an effect in $K$ subgroups
    separately, sort, and present the top and bottom. With enough subgroups the extremes are
    guaranteed to look dramatic, whether or not anything real varies.

    The simulation below has $K$ subgroups with a true mean effect of 5 points. You choose how much the
    true effects really differ. Blue shows separate estimates with 95% intervals. Orange shows the
    partial-pooling estimate, which shrinks each subgroup toward the overall mean by an amount that
    depends on how noisy it is and on how much the subgroups appear to vary as a whole.
    """)
    return


@app.cell
def _(mo):
    trap_k = mo.ui.slider(5, 80, 5, value=40, label="Number of subgroups", show_value=True)
    trap_n = mo.ui.slider(50, 1000, 50, value=150, label="Deals per subgroup", show_value=True)
    trap_sd = mo.ui.slider(0.0, 0.15, 0.01, value=0.0, label="True sd of subgroup effects", show_value=True)
    trap_seed = mo.ui.slider(0, 20, 1, value=0, label="Random seed", show_value=True)
    mo.hstack([trap_k, trap_n, trap_sd, trap_seed], justify="start", gap=1.5)
    return trap_k, trap_n, trap_sd, trap_seed


@app.cell
def _(mo, np, plt, trap_k, trap_n, trap_sd, trap_seed):
    def subgroup_trap(k, n, true_sd, seed):
        rng = np.random.default_rng(seed)
        true = 0.05 + true_sd * rng.normal(size=k)
        se = np.sqrt(2 * 0.24 / (n / 2))            # difference of two win rates near 40%, n/2 deals per arm
        est = true + se * rng.normal(size=k)
        grand = est.mean()
        between = max(est.var(ddof=1) - se**2, 0.0)  # method-of-moments estimate of the true between-group variance
        shrunk = grand + between / (between + se**2) * (est - grand)
        order = np.argsort(est)
        fig, ax = plt.subplots(figsize=(9, 3.2))
        xs = np.arange(k)
        ax.errorbar(xs, est[order], yerr=1.96 * se, fmt="o", ms=3, color="#2f6fde", lw=0.8, label="Separate estimates, 95% interval")
        ax.plot(xs, shrunk[order], "s", ms=3, color="#d9822b", label="Partial pooling")
        ax.plot(xs, true[order], "x", ms=4, color="#101828", label="Truth")
        ax.axhline(0, color="#667085", lw=0.6)
        ax.set_xlabel("Subgroups, sorted by separate estimate")
        ax.set_ylabel("Effect on win probability")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        flagged = int(np.sum(np.abs(est - grand) > 1.96 * se))
        best = order[-1]
        return mo.vstack([
            mo.hstack([mo.stat(f"{flagged}", label="Subgroups 'significantly different' from average", caption="separate estimates, 95% level"),
                       mo.stat(f"{est[best]:+.1%}", label="Best subgroup, separate estimate", caption=f"its truth: {true[best]:+.1%}"),
                       mo.stat(f"{shrunk[best]:+.1%}", label="Best subgroup, partial pooling"),
                       mo.stat(f"{np.sqrt(np.mean((est - true) ** 2)) / max(np.sqrt(np.mean((shrunk - true) ** 2)), 1e-9):.1f}x",
                               label="Error ratio, separate / pooled")], justify="start", gap=1.5),
            fig])

    subgroup_trap(trap_k.value, trap_n.value, trap_sd.value, trap_seed.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the true sd at zero, every subgroup has the same effect, and the separate estimates still
    produce a "best" subgroup far above the truth and a "worst" one that looks harmful. Change the seed:
    a different subgroup wins each time. Partial pooling sees that the spread of estimates is about what
    noise alone would produce and pulls everything to the mean. Raise the true sd to 0.10 and it
    stops shrinking as hard, because now the spread exceeds what noise explains.

    Partial pooling handles multiple comparisons by correcting the estimates. A Bonferroni-style
    procedure leaves the exaggerated estimates in place and widens the intervals. For a ranking or a
    targeting decision you need the estimates to be right.

    Now the real case. For each rep: the effect of the play on that rep's own deals, estimated
    separately (a regression per rep with the confounders) and from the hierarchical model.
    """)
    return


@app.cell
def _(has_truth, hier_tau_obs, mo, np, opps, pd, plt, smf, truth):
    def rep_forest():
        rows = []
        rep_ids = opps.rep_id.to_numpy()
        for rep in sorted(opps.rep_id.unique()):
            mask = rep_ids == rep
            fit = smf.ols("won ~ play + np.log(deal_size) + competitor + engagement", data=opps[mask]).fit()
            pooled = hier_tau_obs[:, mask].mean(axis=1)
            rows.append({"rep": rep, "deals": int(mask.sum()), "separate": fit.params["play"], "separate_se": fit.bse["play"],
                         "pooled": pooled.mean(), "pooled_lo": np.quantile(pooled, 0.055), "pooled_hi": np.quantile(pooled, 0.945),
                         "truth": truth["latent"]["tau"].to_numpy()[mask].mean() if has_truth else np.nan})
        table = pd.DataFrame(rows).sort_values("separate").reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(10, 3.6))
        xs = np.arange(len(table))
        ax.errorbar(xs - 0.15, table.separate, yerr=1.96 * table.separate_se, fmt="o", ms=3, lw=0.8, color="#2f6fde", label="Separate regression per rep, 95%")
        ax.errorbar(xs + 0.15, table.pooled, yerr=[table.pooled - table.pooled_lo, table.pooled_hi - table.pooled], fmt="s", ms=3, lw=0.8,
                    color="#d9822b", label="Hierarchical model, 89%")
        if has_truth:
            ax.plot(xs, table.truth, "x", color="#101828", ms=5, label="Truth")
        ax.axhline(0, color="#667085", lw=0.6)
        ax.set_xticks(xs, table.rep, rotation=90, fontsize=6)
        ax.set_ylabel("Effect of play on the rep's deals")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return table, fig

    rep_table, rep_forest_fig = rep_forest()
    mo.vstack([rep_forest_fig, mo.md(
        (f"RMSE against the true per-rep effect: separate **{np.sqrt(np.mean((rep_table.separate - rep_table.truth) ** 2)):.3f}**, "
         f"hierarchical **{np.sqrt(np.mean((rep_table.pooled - rep_table.truth) ** 2)):.3f}**. "
         f"The top rep by separate estimate, {rep_table.rep.iloc[-1]}, shows {rep_table.separate.iloc[-1]:+.0%}; "
         f"the hierarchical model says {rep_table.pooled.iloc[-1]:+.0%} and the truth is {rep_table.truth.iloc[-1]:+.0%}. "
         if has_truth else "") +
        "Most of the left-to-right slope in the hierarchical estimates is segment: SMB reps on the left, Enterprise reps on "
        "the right. A 'best reps at running the play' slide built from the blue points would mostly be a list of Enterprise "
        "reps who had a lucky sample.")])
    return (rep_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Exercises

    ### Exercise 1 · A CATE on a second dataset
    Go back to the onboarding accounts from Module 1 (`ck.saas.load_accounts()`). Its backdoor set for
    `onboarded → renewed` is `segment` and `usage_pre`. Estimate the effect of onboarding on renewal
    probability **for SMB accounts** with a linear probability model fit to SMB accounts only, and
    store the coefficient. Then do the same for Enterprise and decide where CS should spend its hours.
    """)
    return


@app.cell
def _(ck):
    saas_accounts, saas_truth = ck.saas.load_accounts()
    # TODO: the onboarded coefficient from a model fit to SMB accounts only
    ex1_cate_smb = None
    return ex1_cate_smb, saas_accounts, saas_truth


@app.cell(hide_code=True)
def _(ck, ex1_cate_smb, mo, saas_truth):
    mo.vstack([
        ck.check.number(ex1_cate_smb, saas_truth["cate_renewed"]["SMB"], tol=0.03, label="Exercise 1:"),
        ck.check.hint("Filter first: `saas_accounts[saas_accounts.segment == 'SMB']`. Within one segment the backdoor set is just `usage_pre`."),
        ck.check.solution("""
    smb = saas_accounts[saas_accounts.segment == "SMB"]
    ex1_cate_smb = smf.ols("renewed ~ onboarded + usage_pre", data=smb).fit().params["onboarded"]

    ent = saas_accounts[saas_accounts.segment == "Enterprise"]
    smf.ols("renewed ~ onboarded + usage_pre", data=ent).fit().params["onboarded"]   # much smaller
    """, notes="Stratifying on a pre-treatment variable and adjusting within the stratum is the most basic CATE estimator. "
               "The SMB effect is several times the Enterprise one, while CSMs in that data prioritise large accounts. "
               "That is the same mismatch as the sales play: effort goes where the outcome looks important, not where the effect is."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Which subgroup definition is not allowed?
    A colleague proposes four subgroup cuts for the play's CATE. One of them does not define a CATE,
    because the conditioning variable is affected by the treatment. Which column is it?
    `"segment"`, `"competitor"`, `"engagement"` or `"booked_acv"`.
    """)
    return


@app.cell
def _():
    # TODO: one column name as a string
    ex2_bad_subgroup = None
    return (ex2_bad_subgroup,)


@app.cell(hide_code=True)
def _(ck, ex2_bad_subgroup, mo):
    mo.vstack([
        ck.check.choice(ex2_bad_subgroup, "booked_acv", label="Exercise 2:",
                        why="`booked_acv` is zero for every lost deal, so it is a descendant of `won`, which is a descendant of `play`. "
                            "Conditioning on it selects on the outcome."),
        ck.check.hint("Run `nx.descendants` in your head, or `ck.dags.is_valid_backdoor_set(plays.OPP_DAG, 'play', 'won', plays.BACKDOOR_SET + [col])` for each column."),
        ck.check.solution("""
    ex2_bad_subgroup = "booked_acv"
    [ck.dags.is_valid_backdoor_set(plays.OPP_DAG, "play", "won", plays.BACKDOOR_SET + [c])
     for c in ["segment", "competitor", "engagement", "booked_acv"]]      # [True, True, True, False]
    """, notes="The business version of this mistake: 'the play works best on deals over $100k booked'. Among deals that booked "
               "anything, every deal was won, so the effect on winning is undefined. Use `deal_size`, which is fixed at qualification."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Write the uplift estimator yourself
    Take the X-learner's predictions for the holdout, `cate_holdout["X-learner"]`. Select the top 25%
    of holdout deals by predicted CATE. Using only observed columns of `holdout` (`won`, `play`),
    estimate the incremental wins from giving the play to those deals:
    (treated win rate − untreated win rate) × number of selected deals.
    """)
    return


@app.cell
def _():
    # TODO: estimated incremental wins in the top 25% by X-learner CATE
    ex3_incremental_wins = None
    return (ex3_incremental_wins,)


@app.cell(hide_code=True)
def _(cate_holdout, ck, ex3_incremental_wins, has_holdout_truth, holdout_tau_true, incremental_wins, mo):
    def ex3_check():
        reference = incremental_wins(cate_holdout["X-learner"], 0.25)
        extra = ""
        if has_holdout_truth:
            extra = (f" The simulator's true incremental wins for that selection: "
                     f"`{incremental_wins(cate_holdout['X-learner'], 0.25, holdout_tau_true):.0f}`.")
        return mo.vstack([
            ck.check.number(ex3_incremental_wins, reference, tol=1.0, label="Exercise 3:", fmt=".1f"),
            mo.md(extra) if ex3_incremental_wins is not None else mo.md(""),
            ck.check.hint("`np.argsort(-score)[:k]` gives the selected rows. Compute the two win rates among those rows only."),
            ck.check.solution("""
    score = cate_holdout["X-learner"]
    k = int(round(0.25 * len(score)))
    top = np.argsort(-score, kind="stable")[:k]
    y, t = holdout.won.to_numpy()[top], holdout.play.to_numpy()[top]
    ex3_incremental_wins = (y[t == 1].mean() - y[t == 0].mean()) * k
    """, notes="This works because the holdout was randomised: within any group defined by pre-treatment scores, treated and "
               "untreated deals are comparable. The estimate has a standard error of roughly 30 wins at this sample size, so "
               "do not read small differences between models from one curve."),
        ])

    ex3_check()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · A posterior statement about the sleeping dogs
    `hier_tau_obs` holds the hierarchical model's CATE draws, one row per posterior draw and one column
    per deal in `opps`. For the subgroup **SMB with no competitor**, compute the posterior of the
    subgroup's mean effect. Store its 89% interval, and the posterior probability that the mean effect
    is negative.
    """)
    return


@app.cell
def _():
    # TODO: 89% interval for the mean CATE of SMB, no-competitor deals, and P(mean effect < 0)
    ex4_lower, ex4_upper = None, None
    ex4_prob_negative = None
    return ex4_lower, ex4_prob_negative, ex4_upper


@app.cell(hide_code=True)
def _(ck, ex4_lower, ex4_prob_negative, ex4_upper, has_truth, mo, truth):
    mo.vstack([
        ck.check.interval(ex4_lower, ex4_upper, truth["cate_sleeping_dogs"] if has_truth else None, label="Exercise 4a:", max_width=0.15),
        ck.check.passed(None if ex4_prob_negative is None else ex4_prob_negative > 0.95, label="Exercise 4b:",
                        ok="The posterior is nearly certain the play loses deals in this subgroup.",
                        fail="Expected a probability above 0.95. Average over deals within each draw first, then compare with zero."),
        ck.check.hint("Mask the columns, take `.mean(axis=1)` to get one subgroup mean per draw, then `np.quantile(..., [0.055, 0.945])`."),
        ck.check.solution("""
    dogs = ((opps.segment == "SMB") & (opps.competitor == 0)).to_numpy()
    dog_mean = hier_tau_obs[:, dogs].mean(axis=1)            # one value per posterior draw
    ex4_lower, ex4_upper = np.quantile(dog_mean, [0.055, 0.945])
    ex4_prob_negative = (dog_mean < 0).mean()
    """, notes="Order of operations matters. Averaging over deals inside each draw gives the posterior of the subgroup mean. "
               "Averaging over draws first and then looking at the spread across deals gives the heterogeneity within the "
               "subgroup, which is a different quantity."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · Reprice the play
    Finance says the loaded cost of a VP week makes the play cost \$6,000 per use. Using
    `hier_tau_holdout` and `holdout.deal_size`, how many holdout deals have
    $P(\tau_i \times \text{deal size}_i > 6000) \ge 0.8$?
    """)
    return


@app.cell
def _():
    # TODO: number of holdout deals that clear the bar at a cost of $6,000
    ex5_deals_treated = None
    return (ex5_deals_treated,)


@app.cell(hide_code=True)
def _(ck, ex5_deals_treated, hier_tau_holdout, holdout, mo):
    def ex5_check():
        net = hier_tau_holdout * holdout.deal_size.to_numpy(float) - 6000
        reference = int(((net > 0).mean(axis=0) >= 0.8).sum())
        return mo.vstack([
            ck.check.number(ex5_deals_treated, reference, tol=5, label="Exercise 5:", fmt=".0f"),
            ck.check.hint("`net = hier_tau_holdout * holdout.deal_size.to_numpy() - 6000` broadcasts to (draw, deal). "
                          "`(net > 0).mean(axis=0)` is each deal's probability."),
            ck.check.solution("""
    net = hier_tau_holdout * holdout.deal_size.to_numpy(float) - 6000
    p_positive = (net > 0).mean(axis=0)
    ex5_deals_treated = int((p_positive >= 0.8).sum())
    holdout.loc[p_positive >= 0.8, "segment"].value_counts()      # who is left
    """, notes="At a higher cost the policy drops most Mid-Market deals and keeps large and contested Enterprise ones. The "
               "ranking by uplift did not change; the value per point of uplift did. Cost and deal value belong in the decision "
               "rule, outside the causal model, so repricing needs no refit."),
        ])

    ex5_check()
    return


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The CRO wants to use the win score", """
    *"RevOps already has a propensity-to-win score and it's accurate. Next quarter I want the exec-sponsor
    play on the 300 highest-scored open deals. Tell me if there's a reason not to, in one page, and tell me
    what you'd do instead and what it's worth."*

    Write the reply. It should (1) say what the win score estimates and what the decision needs, in his
    terms, (2) give the evidence from this notebook that the two rankings differ, with numbers, (3) propose
    a targeting rule with its expected value and uncertainty, (4) state what the estimate assumes and the
    one experiment that would remove the assumption, and (5) address the request he will make next:
    "which reps are best at running the play?".

    Work in new cells below. Compare with the reference after.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **What the score is.** The win score predicts which deals will close. The play is worth using where
    it changes whether a deal closes. Those are different questions. A deal at 90% has little room to
    improve, and a deal the VP cannot move is a wasted week whatever its score.

    **Evidence.** On 4,000 deals where the play was assigned at random, giving it to the top quarter by
    win score produced fewer wins than giving it to a random quarter, and in the simulated truth it lost
    deals. The top of the score is uncontested, well-engaged SMB business. In that group the play lowers
    win probability by roughly 15 points, with posterior probability above 99% that the effect is
    negative. Ranking the same deals by estimated uplift produced more than 200 incremental wins from
    the same 1,000 plays.

    **Proposal.** Use the play on a deal when the probability that (uplift × deal value) exceeds the
    \$2,500 cost is at least 80%. On a pipeline like the holdout this selects under half of the deals,
    almost all contested Mid-Market and Enterprise. Expected value is well above treating every deal,
    and the 89% interval on the total is wide because a few large deals dominate. I would present the
    interval, not the point.

    **Assumptions.** The estimate assumes reps chose deals using things we have columns for: segment,
    size, competitor, engagement, tenure. If reps also act on a private read of the buyer that predicts
    winning, the effects are biased, most likely upward. The fix is cheap: for one quarter, randomise the
    play on 10% of eligible deals. That also gives us the sample to check the model's calibration.

    **Reps.** A per-rep table will show a spread from strongly negative to strongly positive. Most of
    that spread is noise and segment mix. The hierarchical model puts the real between-rep variation at
    a fraction of it. I would not rank or coach individual reps on this. I would ask the three reps with
    the highest pooled estimates what they do differently, as a hypothesis to test.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - A CATE is an ATE inside a stratum. It needs the same backdoor set, pre-treatment conditioning
      variables only, and treated and untreated units in every stratum you report.
    - Predicted outcome and predicted effect are different rankings. Targeting by win probability
      spends the budget on sure things and can do harm where sleeping dogs score high.
    - Meta-learners and double ML give flexible CATE estimates. Intervals are extra work in EconML,
      and none of them fix identification. A Bayesian model gives the joint posterior a policy needs.
    - Evaluate CATE models on randomised data with uplift curves and calibration by bin. The checks
      are small experiments themselves and need a lot of deals.
    - Decide with $P(\text{uplift} \times \text{value} > \text{cost})$, report policy value with an
      interval, and let partial pooling discipline any ranking of subgroups.

    **Make it yours.** Pick one play, discount or CS motion at work that has a cost per use. Write
    down who decides which accounts get it and on what information. Which of those inputs are in the
    warehouse? Then name the sleeping dogs: where could it plausibly do harm? The same question for
    your sports models: a fourth-down "go" recommendation is a CATE by field position, distance and
    team strength, and a per-coach ranking of aggressiveness is forty noisy subgroups.

    **Next:** Module 10 moves from deals to dollars of spend. A marketing mix model is a causal
    model of how channels create pipeline, with confounding by demand, and a lift test to calibrate it.
    """)
    return


if __name__ == "__main__":
    app.run()

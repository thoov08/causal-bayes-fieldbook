import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="08 · Instruments, discontinuities and the front door")


@app.cell
def _():
    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pymc as pm
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from dowhy import CausalModel

    import coursekit as ck
    from coursekit.scenarios import m08_quasi

    INK, BLUE, ORANGE, GREY = "#101828", "#2f6fde", "#d9822b", "#98a2b3"
    return BLUE, CausalModel, GREY, INK, ORANGE, az, ck, m08_quasi, mo, np, pd, plt, pm, sm, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 8 · Quasi-experiments II: instruments, discontinuities and the front door

    **Cases:** three simulated Northwind Analytics datasets with known truth (a workshop email
    nudge, a lead-score threshold for SDR outreach, a webinar that works through feature
    activation), then the PGA tee-time wave draw (simulated rounds, randomly assigned waves).
    **Time:** about 2 hours. **You need:** Modules 1 to 7. DAGs, the backdoor criterion,
    hierarchical models in PyMC.

    By the end you can:

    1. Recognise when no backdoor set exists and name the three designs that can still identify an effect.
    2. State the four instrumental-variable assumptions on a DAG, estimate a LATE with a Bayesian
       joint model, and say who the compliers are.
    3. Diagnose a weak instrument and say "unusable here" when the interval says so.
    4. Run a regression discontinuity as a local experiment, with bandwidth, density and balance checks.
    5. Derive the front-door formula, estimate it two ways, and explain why it is rarely available.
    6. Tell a valid natural experiment from an instrument-shaped argument that breaks under selection.

    Every method so far closed backdoor paths by adjusting for observed common causes. This
    module is about what you can do when the confounder is **latent** and stays latent.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m08")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Three ways around a confounder you cannot measure

    | Design | What you need | What it identifies | The assumption no data can check |
    |---|---|---|---|
    | Instrumental variable | Something as-good-as-random that moves the treatment | The effect among **compliers** (LATE) | Exclusion: the instrument touches the outcome only through the treatment |
    | Regression discontinuity | A rule that assigns treatment at a cutoff of a score | The effect **at the cutoff** | Nobody sorts precisely around the cutoff; everything else is smooth there |
    | Front door | A mediator that carries the whole effect and is itself unconfounded | The **average** effect (ATE) | Full mediation, and no hidden cause of the mediator shared with the outcome |

    Each design buys identification with a structural assumption and pays for it with a
    narrower estimand. Read the third column before you read any estimate: the first two
    designs answer a question about a subpopulation, and the stakeholder usually asked about
    everyone.

    All three work datasets below are **simulated**, so each has an answer key.
    """)
    return


@app.cell
def _(m08_quasi, mo):
    # Bring your own data: set any of these to a CSV or Parquet path. Schemas are in
    # m08_quasi.IV_SCHEMA, m08_quasi.RD_SCHEMA and m08_quasi.FD_SCHEMA. Leave as None to use
    # the simulated data and its answer key. RD_CUTOFF is the threshold on `score`.
    IV_PATH = None
    RD_PATH = None
    FD_PATH = None
    RD_CUTOFF = m08_quasi.RD_CUTOFF
    mo.md("Using simulated data with a known answer key for: "
          + ", ".join(name for name, path in [("encouragement design", IV_PATH), ("lead-score discontinuity", RD_PATH),
                                              ("front door", FD_PATH)] if path is None)
          + ".")
    return FD_PATH, IV_PATH, RD_CUTOFF, RD_PATH


@app.cell
def _(FD_PATH, IV_PATH, RD_PATH, m08_quasi):
    iv_leads, iv_truth = m08_quasi.load(IV_PATH, design="encouragement")
    rd_leads, rd_truth = m08_quasi.load(RD_PATH, design="rd")
    fd_accounts, fd_truth = m08_quasi.load(FD_PATH, design="frontdoor")

    def known(truth, key, fmt="+.3f"):
        """Format a ground-truth number, or say it is unknown for your own data."""
        return "unknown" if truth is None else f"{truth[key]:{fmt}}"

    iv_leads.head(6)
    return fd_accounts, fd_truth, iv_leads, iv_truth, known, rd_leads, rd_truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Instrumental variables: the workshop nudge

    **Query.** Northwind runs a hands-on workshop for trial users. The CMO wants to know how
    much attending raises trial conversion, because she is deciding whether to fund more seats.

    **The problem.** Leads who attend are the ones who already intend to buy. Buyer intent has
    no column. Segment is the only covariate, and adjusting for it does almost nothing.

    **The design.** Last quarter, marketing emailed a workshop invitation to a **random half**
    of trial leads. The email is the instrument: it was assigned by coin flip, it moves
    attendance, and (we will argue) it does nothing else.
    """)
    return


@app.cell
def _(iv_leads, iv_truth, known, mo, smf):
    iv_naive = iv_leads.loc[iv_leads.attended == 1, "converted"].mean() - iv_leads.loc[iv_leads.attended == 0, "converted"].mean()
    iv_adjusted = smf.ols("converted ~ attended + C(segment)", data=iv_leads).fit().params["attended"]
    mo.hstack([
        mo.stat(f"{iv_naive:+.1%}", label="Attendees minus non-attendees", caption="The dashboard number"),
        mo.stat(f"{iv_adjusted:+.1%}", label="Adjusted for segment", caption="Backdoor adjustment with what we have"),
        mo.stat(known(iv_truth, "ate", "+.1%"), label="True average effect (ATE)", caption="Known only in simulation"),
        mo.stat(known(iv_truth, "late", "+.1%"), label="True effect among compliers (LATE)", caption="Known only in simulation"),
    ], justify="start", gap=2)
    return (iv_naive,)


@app.cell
def _(ck, m08_quasi):
    ck.dags.draw(m08_quasi.IV_DAG, latent=m08_quasi.IV_LATENT, treatment="attended", outcome="converted",
                 pos={"nudged": (0, 0), "attended": (1, 0), "converted": (2, 0), "buyer_intent": (1.5, 1),
                      "segment": (1.5, -1)},
                 figsize=(8, 3.6), title="Model: the encouragement design. buyer_intent is latent.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.1 Model and identify: four assumptions, three of them on the DAG

    Write $Z$ for the nudge, $D$ for attendance, $Y$ for conversion, and $D_z$ for the
    attendance a lead **would** show if nudged ($z=1$) or not ($z=0$).

    | Assumption | On the DAG | Testable? | Here |
    |---|---|---|---|
    | **Relevance** | The edge `nudged → attended` exists | Yes: the first stage | Email raises attendance |
    | **Independence** | No arrow into `nudged`, no path from `nudged` to `converted` through a common cause | By design only | The email was randomised |
    | **Exclusion** | No edge `nudged → converted`; every directed path runs through `attended` | No | Plausible if the email only invited. Broken if it also carried a discount code |
    | **Monotonicity** | Not a graph property. $D_1 \ge D_0$ for every lead: no defiers | No | Nobody skips the workshop because they were invited |

    Monotonicity splits leads into three kinds by their pair $(D_0, D_1)$: **never-takers**
    $(0,0)$, **compliers** $(0,1)$ and **always-takers** $(1,1)$. You never see which kind a
    given lead is, since you observe only one of $D_0, D_1$.

    Now the identification argument. Because $Z$ is randomised, the difference in mean outcome
    between the two arms is causal. It is called the intention-to-treat effect (ITT):

    $$\text{ITT} = E[Y \mid Z=1] - E[Y \mid Z=0].$$

    By exclusion, the email changes $Y$ only for leads whose attendance it changed. Those are
    the compliers. Never-takers and always-takers contribute exactly zero. So

    $$\text{ITT} = P(\text{complier}) \times E[Y_1 - Y_0 \mid \text{complier}],$$

    and by monotonicity $P(\text{complier}) = E[D \mid Z=1] - E[D \mid Z=0]$, the first stage.
    Dividing gives the **Wald estimand**:

    $$\text{LATE} = E[Y_1 - Y_0 \mid \text{complier}] = \frac{E[Y \mid Z=1] - E[Y \mid Z=0]}{E[D \mid Z=1] - E[D \mid Z=0]}.$$

    Two-stage least squares (regress $D$ on $Z$, then $Y$ on the fitted $\hat D$) gives the same
    number when there is one binary instrument and no covariates.
    """)
    return


@app.cell
def _(iv_leads, iv_truth, known, mo, pd, smf):
    def wald_estimate(frame, z="nudged", d="attended", y="converted"):
        """ITT, first stage and their ratio for a binary instrument."""
        on, off = frame[frame[z] == 1], frame[frame[z] == 0]
        itt = on[y].mean() - off[y].mean()
        first_stage = on[d].mean() - off[d].mean()
        return {"itt": itt, "first_stage": first_stage, "wald": itt / first_stage}

    iv_wald = wald_estimate(iv_leads)
    iv_stage1 = smf.ols("attended ~ nudged", data=iv_leads).fit()
    iv_stage2 = smf.ols("converted ~ attended_hat", data=iv_leads.assign(attended_hat=iv_stage1.fittedvalues)).fit()
    iv_wald_table = pd.DataFrame({
        "quantity": ["ITT: effect of the email on conversion", "First stage: effect of the email on attendance",
                     "Wald ratio = ITT / first stage", "2SLS by hand (second-stage slope)", "First-stage F statistic"],
        "estimate": [iv_wald["itt"], iv_wald["first_stage"], iv_wald["wald"], iv_stage2.params["attended_hat"],
                     iv_stage1.fvalue],
        "truth": [known(iv_truth, "itt"), known(iv_truth, "first_stage"), known(iv_truth, "late"),
                  known(iv_truth, "late"), ""],
    }).round(3)
    mo.vstack([iv_wald_table,
               mo.md("The second-stage standard error printed by a hand-rolled 2SLS is wrong (it ignores that "
                     "`attended_hat` is estimated). The Bayesian model below gets the uncertainty right in one step.")])
    return iv_wald, wald_estimate


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Who are the compliers?

    The LATE is an average over leads you cannot point to. You can still describe them.
    Always-takers are visible in the control arm (they attend without the email), never-takers
    in the nudged arm (they stay away despite it), and the complier share is what is left.
    The same logic within a covariate cell gives the compliers' covariate mix.
    """)
    return


@app.cell
def _(iv_leads, iv_truth, mo, pd):
    def complier_profile(frame):
        on, off = frame[frame.nudged == 1], frame[frame.nudged == 0]
        shares = pd.Series({"never-taker": 1 - on.attended.mean(),
                            "complier": on.attended.mean() - off.attended.mean(),
                            "always-taker": off.attended.mean()})
        by_seg = (on.groupby("segment", observed=True).attended.mean()
                  - off.groupby("segment", observed=True).attended.mean())
        seg_mix = frame.segment.value_counts(normalize=True).reindex(by_seg.index)
        return shares, (by_seg * seg_mix / (by_seg * seg_mix).sum()), seg_mix

    iv_shares, iv_complier_mix, iv_segment_mix = complier_profile(iv_leads)
    iv_types = pd.DataFrame({"share estimated from the two arms": iv_shares})
    if iv_truth is not None:
        iv_types["true share"] = pd.Series(iv_truth["shares"])
        iv_types["true effect of the workshop"] = pd.Series(iv_truth["effect_by_type"])
    mo.hstack([
        mo.vstack([mo.md("**Compliance types**"), iv_types.round(3)]),
        mo.vstack([mo.md("**Segment mix**"),
                   pd.DataFrame({"all leads": iv_segment_mix, "compliers": iv_complier_mix}).round(3)]),
    ], justify="start", gap=3)
    return (iv_shares,)


@app.cell
def _(iv_shares, iv_truth, mo):
    mo.md(
        f"About {iv_shares['complier']:.0%} of leads are compliers. "
        + ("" if iv_truth is None else
           f"In the simulation the workshop lifts conversion by {100 * iv_truth['effect_by_type']['complier']:.1f} points for compliers, "
           f"{100 * iv_truth['effect_by_type']['always-taker']:.1f} for always-takers and only "
           f"{100 * iv_truth['effect_by_type']['never-taker']:.1f} for never-takers, the low-intent leads who are not ready to buy. "
           f"That is why the LATE ({100 * iv_truth['late']:.1f} points) is larger than the ATE ({100 * iv_truth['ate']:.1f} points). ")
        + """

    This matters for the decision. The LATE is the right number for "should we send more
    invitations": the people an invitation moves are compliers. It is the wrong number for
    "should we make the workshop a mandatory step of every trial", which would also treat the
    never-takers. The instrument says nothing about them, and no amount of data on this
    design will.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Estimate: a Bayesian IV model

    Model the treatment and the outcome **jointly**, and let their errors correlate. The
    correlation is where the latent confounder lives.

    $$
    \begin{aligned}
    D_i &= \alpha_D + \pi Z_i + u_i \\
    Y_i &= \alpha_Y + \beta D_i + v_i \\
    (u_i, v_i) &\sim \text{MvNormal}(0, \Sigma), \qquad \Sigma = \text{diag}(\sigma)\,\Omega\,\text{diag}(\sigma), \quad \Omega \sim \text{LKJ}(2)
    \end{aligned}
    $$

    $\beta$ is the LATE. $\rho = \Omega_{12}$ is the correlation between "attends more than the
    email explains" and "converts more than attendance explains". If buyer intent drives both,
    $\rho > 0$. An ordinary regression is this model with $\rho$ fixed at 0. $Z$ appears in the
    first equation only: that is the exclusion restriction, written as code.

    To sample fast we use the conditional form of the bivariate normal. Given $D$, the outcome
    error has mean $\rho\,(\sigma_v/\sigma_u)\,u_i$, so the second equation gets a **control
    function** term: the first-stage residual. The likelihood is identical to the
    `MvNormal` one.

    One honest caveat. $D$ and $Y$ are binary and the errors are modelled as Gaussian. This is
    a working likelihood: it targets the same ratio of mean differences as Wald and 2SLS, and
    with thousands of leads the posterior for $\beta$ is well calibrated. It does not generate
    realistic individual rows, so the posterior predictive check looks at arm means, which is
    what the model is for.
    """)
    return


@app.cell
def _(iv_leads, pm):
    def build_iv_model(frame):
        with pm.Model() as model:
            z = pm.Data("z", frame.nudged.to_numpy(float))
            d = pm.Data("d", frame.attended.to_numpy(float))
            alpha_d = pm.Normal("alpha_d", 0.3, 0.3)
            first_stage = pm.Normal("first_stage", 0, 0.5)
            alpha_y = pm.Normal("alpha_y", 0.3, 0.3)
            late = pm.Normal("late", 0, 0.5)                      # effect on a probability: |beta| > 1 is impossible
            chol, corr, sigma = pm.LKJCholeskyCov("chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(0.5),
                                                  compute_corr=True)
            rho = pm.Deterministic("rho", corr[0, 1])
            pm.Deterministic("itt", late * first_stage)
            mu_d = alpha_d + first_stage * z
            pm.Normal("attended", mu_d, sigma[0], observed=frame.attended.to_numpy(float))
            pm.Normal("converted", alpha_y + late * d + rho * sigma[1] / sigma[0] * (d - mu_d),
                      sigma[1] * pm.math.sqrt(1 - rho**2), observed=frame.converted.to_numpy(float))
        return model

    iv_model = build_iv_model(iv_leads)
    return build_iv_model, iv_model


@app.cell
def _(iv_model, mo, np, pm):
    def iv_prior_check():
        with iv_model:
            prior = pm.sample_prior_predictive(draws=1000, random_seed=81)
        late_q = np.quantile(prior["prior"]["late"].values, [0.055, 0.945])
        itt_q = np.quantile(prior["prior"]["itt"].values, [0.055, 0.945])
        rho_q = np.quantile(prior["prior"]["rho"].values, [0.055, 0.945])
        gap = prior["prior_predictive"]["converted"].values[0]
        return mo.md(
            f"**Prior predictive check.** 89% prior interval for the LATE: `[{late_q[0]:+.2f}, {late_q[1]:+.2f}]`. "
            f"For the ITT: `[{itt_q[0]:+.2f}, {itt_q[1]:+.2f}]`. For the error correlation: `[{rho_q[0]:+.2f}, {rho_q[1]:+.2f}]`. "
            f"Simulated conversion values have a prior 89% range of `[{np.quantile(gap, 0.055):+.2f}, {np.quantile(gap, 0.945):+.2f}]`. "
            "The priors allow any effect a probability can show, in either direction, and do not commit to a sign for the "
            "confounding. They are wide but not absurd.")

    iv_prior_check()
    return


@app.cell
def _(iv_model, pm):
    with iv_model:
        iv_idata = pm.sample(draws=2000, tune=1000, chains=4, random_seed=82, progressbar=False)
    return (iv_idata,)


@app.cell
def _(ck, iv_idata):
    ck.check.diagnostics(iv_idata, var_names=["late", "first_stage", "rho", "alpha_d", "alpha_y", "itt"])
    return


@app.cell
def _(BLUE, INK, iv_idata, iv_leads, iv_model, plt, pm):
    def iv_ppc_figure():
        with iv_model:
            ppc = pm.sample_posterior_predictive(iv_idata.isel(draw=slice(None, None, 10)), random_seed=83,
                                                 progressbar=False)
        n = len(iv_leads)
        nudged = iv_leads.nudged.to_numpy() == 1
        fig, axes = plt.subplots(1, 4, figsize=(11, 2.4))
        k = 0
        for col in ["attended", "converted"]:
            rep = ppc["posterior_predictive"][col].values.reshape(-1, n)
            for arm, label in [(nudged, "nudged"), (~nudged, "not nudged")]:
                axes[k].hist(rep[:, arm].mean(axis=1), bins=30, color=BLUE, alpha=0.6)
                axes[k].axvline(iv_leads.loc[arm, col].mean(), color=INK, lw=2)
                axes[k].set_title(f"mean {col}, {label}", fontsize=9)
                axes[k].set_yticks([])
                k += 1
        fig.suptitle("Posterior predictive check: replicated arm means (blue) against the observed mean (line)", fontsize=10)
        fig.tight_layout()
        return fig

    iv_ppc_figure()
    return


@app.cell
def _(BLUE, GREY, INK, ORANGE, az, iv_idata, iv_leads, iv_naive, iv_truth, mo, np, plt):
    def iv_posterior_view():
        late = iv_idata["posterior"]["late"].values.ravel()
        itt = iv_idata["posterior"]["itt"].values.ravel()
        rho = iv_idata["posterior"]["rho"].values.ravel()
        lo, hi = np.quantile(late, [0.055, 0.945])
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.hist(late, bins=60, color=BLUE, alpha=0.7, density=True)
        ax.axvline(iv_naive, color=ORANGE, lw=2, label="naive: attendees minus others")
        if iv_truth is not None:
            ax.axvline(iv_truth["late"], color=INK, lw=2, label="true LATE")
            ax.axvline(iv_truth["ate"], color=GREY, lw=2, ls="--", label="true ATE")
        ax.set_xlabel("Effect of attending the workshop on conversion probability")
        ax.set_yticks([])
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        seats = 1000
        acv = 30_000
        itt_lo, itt_hi = np.quantile(itt, [0.055, 0.945])
        text = mo.md(f"""
    **Posterior.** LATE: mean `{late.mean():+.3f}`, 89% interval `[{lo:+.3f}, {hi:+.3f}]`. The error correlation
    $\\rho$ is `{rho.mean():+.2f}` with `P(rho > 0) = {(rho > 0).mean():.2f}`: the model has found the positive confounding
    that the naive comparison absorbed into the effect. The summary table is below.

    **Decision.** Northwind sent the email to {int(iv_leads.nudged.sum()):,} leads. Each 1,000 invitations produce
    `{1000 * itt.mean():.0f}` extra conversions (89% interval `{1000 * itt_lo:.0f}` to `{1000 * itt_hi:.0f}`). At a first-year
    contract of \\${acv:,} that is about \\${1000 * itt.mean() * acv / 1e6:.1f}M of new ARR per 1,000 emails. Per
    workshop seat filled by a complier, the expected gain is `{late.mean():.2f}` conversions, so {seats:,} extra complier
    seats are worth about \\${seats * late.mean() * acv / 1e6:.1f}M. The naive number would have put that at
    \\${seats * iv_naive * acv / 1e6:.1f}M.
    """)
        return mo.vstack([fig, text, az.summary(iv_idata, var_names=["late", "first_stage", "itt", "rho"]).round(3)])

    iv_posterior_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.4 Refute: weak instruments and broken exclusion

    The Wald ratio divides by the first stage. Two things follow.

    - **Weak instrument.** If the email barely moves attendance, the denominator is close to
      zero and uncertain. The ratio of two noisy numbers has heavy tails, and the estimate can
      land almost anywhere. With many weak instruments, 2SLS also drifts toward the confounded
      OLS answer.
    - **Exclusion violations are amplified.** If the email itself raises conversion by
      $\delta$ (say it carried a discount), the Wald ratio is off by $\delta / \text{first stage}$.
      A 1-point leak with a 5-point first stage is a 20-point bias.

    The demo below simulates a new encouragement dataset at the strength you pick. The
    histogram is an approximate posterior for the Wald ratio: draws of (ITT, first stage) from
    their joint normal posterior under flat priors, divided. It takes milliseconds, so you can
    move the sliders freely. Change the dataset seed to see how much one draw of the data
    moves the answer.
    """)
    return


@app.cell
def _(mo):
    weak_strength = mo.ui.slider(0.02, 1.5, 0.02, value=1.0, label="Instrument strength (1.0 = the email as sent)", show_value=True)
    weak_violation = mo.ui.slider(0.0, 0.05, 0.005, value=0.0, label="Exclusion violation: direct effect of the email", show_value=True)
    weak_seed = mo.ui.slider(1, 30, 1, value=8, label="Dataset seed", show_value=True)
    mo.hstack([weak_strength, weak_violation, weak_seed], justify="start", gap=2)
    return weak_seed, weak_strength, weak_violation


@app.cell
def _(BLUE, INK, ORANGE, m08_quasi, mo, np, plt, weak_seed, weak_strength, weak_violation):
    def weak_instrument_demo(strength, violation, seed):
        frame, tr = m08_quasi.simulate_encouragement(strength=strength, direct_nudge_effect=violation, seed=seed)
        on, off = frame[frame.nudged == 1], frame[frame.nudged == 0]
        est = np.array([on.converted.mean() - off.converted.mean(), on.attended.mean() - off.attended.mean()])
        cov = (np.cov(on.converted, on.attended) / len(on) + np.cov(off.converted, off.attended) / len(off))
        draws = np.random.default_rng(0).multivariate_normal(est, cov, size=20_000)
        ratio = draws[:, 0] / draws[:, 1]
        lo, hi = np.quantile(ratio, [0.055, 0.945])
        f_stat = est[1] ** 2 / cov[1, 1]
        naive = frame.converted[frame.attended == 1].mean() - frame.converted[frame.attended == 0].mean()
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        ax.hist(np.clip(ratio, -1, 1.5), bins=np.linspace(-1, 1.5, 101), color=BLUE, alpha=0.7)
        ax.axvline(tr["late"], color=INK, lw=2, label="true LATE")
        ax.axvline(naive, color=ORANGE, lw=2, label="naive")
        ax.set_xlim(-1, 1.5)
        ax.set_yticks([])
        ax.set_xlabel("Approximate posterior of the Wald ratio (draws beyond the axis are stacked at the edges)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        width = hi - lo
        verdict = ("**Usable.** The interval is narrow enough to act on." if width < 0.25 and violation == 0 else
                   "**Usable only if exclusion holds.** The interval is narrow, and it is centred on the wrong number "
                   f"by about {violation / max(est[1], 1e-9):+.2f}." if width < 0.25 else
                   "**Unusable here.** An interval this wide on a probability scale says the design cannot answer the "
                   "question. Report that, not the point estimate.")
        stats = mo.hstack([
            mo.stat(f"{tr['shares']['complier']:.1%}", label="True complier share"),
            mo.stat(f"{f_stat:.0f}", label="First-stage F", caption="Rule of thumb: worry below about 10"),
            mo.stat(f"{est[0] / est[1]:+.2f}", label="Wald point estimate", caption=f"True LATE {tr['late']:+.2f}"),
            mo.stat(f"[{lo:+.2f}, {hi:+.2f}]", label="89% interval"),
        ], justify="start", gap=2)
        return mo.vstack([stats, fig, mo.md(verdict)])

    weak_instrument_demo(weak_strength.value, weak_violation.value, weak_seed.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try. Set strength to 0.1 and step through seeds: the point estimate swings
    between large negative and large positive values while the truth barely moves. Then set
    strength back to 1.0 and add a 0.02 exclusion violation: the interval stays tight and
    moves off the truth. A weak instrument announces itself. A broken exclusion restriction
    does not, and no statistic computed from $(Z, D, Y)$ can reveal it. You argue exclusion
    from how the instrument works, or you do not use it.

    The full Bayesian model behaves the same way. Below it is refitted on a **simulated**
    dataset where the email is a tenth as persuasive.
    """)
    return


@app.cell
def _(build_iv_model, m08_quasi, pm):
    weak_leads, weak_truth = m08_quasi.simulate_encouragement(strength=0.1)
    with build_iv_model(weak_leads):
        weak_idata = pm.sample(draws=3000, tune=1500, chains=4, random_seed=84, progressbar=False)
    return weak_idata, weak_truth


@app.cell
def _(BLUE, INK, ORANGE, ck, iv_idata, iv_truth, mo, np, plt, weak_idata, weak_truth):
    def weak_comparison():
        strong = iv_idata["posterior"]["late"].values.ravel()
        weak = weak_idata["posterior"]["late"].values.ravel()
        prior = np.random.default_rng(1).normal(0, 0.5, size=20_000)
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        bins = np.linspace(-1.2, 1.2, 121)
        ax.hist(prior, bins=bins, density=True, histtype="step", color="#98a2b3", label="prior for the LATE")
        ax.hist(weak, bins=bins, density=True, color=ORANGE, alpha=0.6, label="weak instrument (strength 0.1)")
        ax.hist(strong, bins=bins, density=True, color=BLUE, alpha=0.6, label="email as sent")
        ax.axvline(weak_truth["late"], color=INK, lw=1.5, ls=":")
        if iv_truth is not None:
            ax.axvline(iv_truth["late"], color=INK, lw=1.5)
        ax.set_yticks([])
        ax.set_xlabel("Posterior for the LATE (lines: true LATE in each dataset)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        lo, hi = np.quantile(weak, [0.055, 0.945])
        fs = weak_idata["posterior"]["first_stage"].values.ravel()
        return mo.vstack([
            ck.check.diagnostics(weak_idata, var_names=["late", "first_stage", "rho", "alpha_d", "alpha_y"]),
            fig,
            mo.md(f"With the weak instrument the first stage is `{fs.mean():.3f}` and the 89% interval for the LATE is "
                  f"`[{lo:+.2f}, {hi:+.2f}]`, with posterior mean `{weak.mean():+.2f}` against a true value of "
                  f"`{weak_truth['late']:+.2f}`. The interval is `{hi - lo:.2f}` wide on a probability scale, against `1.60` for "
                  "the prior: it runs from the workshop clearly hurting conversion to an implausibly large lift. The sampler is "
                  "healthy and the diagnostics pass (it took 3,000 draws per chain, because the LATE and the error "
                  "correlation trade off along a ridge), so this is a correct summary of very little information. "
                  "That the mean lands near the truth here is luck: rerun the demo above across seeds to see where else it could have landed. "
                  "The right sentence for the CMO is \"this nudge cannot tell us what the workshop does\", "
                  "and the fix is a stronger encouragement, not a cleverer model."),
        ])

    weak_comparison()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Regression discontinuity: the lead-score threshold

    **Query.** Leads with a score of 60 or more are routed to an SDR for outreach. The CRO
    asks what outreach does to opportunity creation, because he wants to lower the threshold.

    **The problem.** High-scoring leads are better leads. Comparing contacted with uncontacted
    leads compares good leads with poor ones, and "lead quality" is exactly what the score is
    trying and failing to measure perfectly.
    """)
    return


@app.cell
def _(RD_CUTOFF, ck, known, m08_quasi, mo, rd_leads, rd_truth, smf):
    rd_naive = rd_leads.loc[rd_leads.outreach == 1, "opp_created"].mean() - rd_leads.loc[rd_leads.outreach == 0, "opp_created"].mean()
    rd_global_linear = smf.ols("opp_created ~ outreach + score", data=rd_leads).fit().params["outreach"]
    mo.vstack([
        mo.hstack([
            mo.stat(f"{rd_naive:+.1%}", label="Contacted minus not contacted", caption="The dashboard number"),
            mo.stat(f"{rd_global_linear:+.1%}", label="Linear regression on score, all leads",
                    caption="Only as good as a straight line fitted to the whole score range"),
            mo.stat(known(rd_truth, "effect_at_cutoff", "+.1%"), label=f"True effect at score {RD_CUTOFF:.0f}",
                    caption="Known only in simulation"),
        ], justify="start", gap=2),
        ck.dags.draw(m08_quasi.RD_DAG, latent=m08_quasi.RD_LATENT, treatment="outreach", outcome="opp_created",
                     pos={"employees_log": (-1.1, 1), "lead_quality": (0, 1), "score": (0, 0), "outreach": (1, 0),
                          "opp_created": (2, 0), "rep_favourite": (2.4, 1), "inbound": (3.3, 0.4)},
                     figsize=(9, 3.6), title="Model: score is the only cause of outreach, and a noisy proxy of latent quality."),
    ])
    return (rd_naive,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.1 Identify: a local experiment at the cutoff

    On the DAG, `score` blocks the only backdoor path (`outreach ← score ← lead_quality → opp_created`),
    so adjusting for score identifies the effect. The catch is **positivity**: at any given
    score every lead is treated or every lead is untreated. There is no overlap to adjust within.

    The discontinuity design replaces overlap with **continuity**. A lead at 59.9 and a lead at
    60.1 differ by noise in the score. If the expected outcome without outreach, $E[Y_0 \mid \text{score}]$,
    is a continuous function of the score at 60, then the jump in the observed outcome at 60
    is the causal effect **for leads at the cutoff**:

    $$\tau_{RD} = \lim_{s \downarrow c} E[Y \mid S=s] \;-\; \lim_{s \uparrow c} E[Y \mid S=s] = E[Y_1 - Y_0 \mid S = c].$$

    Estimating a limit needs a model of how the outcome bends near the cutoff. The standard
    choice is a straight line on each side within a **bandwidth** $h$. A narrow bandwidth trusts
    linearity less and has fewer leads. A wide one has the reverse problem.

    Continuity fails if someone can place leads on a chosen side of the line. The manipulation
    slider lets reps bump the scores of leads they like from just below 60 to just above.
    Watch three things as you raise it: the estimate, the histogram of scores, and the gap
    between estimate and truth.
    """)
    return


@app.cell
def _(mo):
    rd_bandwidth = mo.ui.slider(2, 30, 1, value=8, label="Bandwidth h (score points each side)", show_value=True)
    rd_manipulation = mo.ui.slider(0.0, 0.8, 0.1, value=0.0, label="Share of favourite leads just below 60 that get bumped", show_value=True)
    mo.hstack([rd_bandwidth, rd_manipulation], justify="start", gap=2)
    return rd_bandwidth, rd_manipulation


@app.cell
def _(np, sm, smf):
    def rd_local_linear(frame, h, col="opp_created", cutoff=60.0):
        """Local linear RD by OLS with a uniform kernel. Returns (jump, standard error, fit)."""
        window = frame[(frame.score - cutoff).abs() <= h].assign(x=lambda d: d.score - cutoff)
        fit = smf.ols(f"{col} ~ outreach * x", data=window).fit(cov_type="HC1")
        return fit.params["outreach"], fit.bse["outreach"], fit

    def rd_density_jump(frame, cutoff=60.0, h=10):
        """Ratio of the density of scores just above the cutoff to just below, from a Poisson
        regression on 1-point bin counts with a separate line each side. Returns (ratio, lo, hi)."""
        window = frame[(frame.score >= cutoff - h) & (frame.score < cutoff + h)]
        bins = np.floor(window.score - cutoff).astype(int)
        counts = bins.value_counts().sort_index().rename_axis("bin").reset_index(name="n")
        counts["x"] = counts["bin"] + 0.5
        counts["above"] = (counts["bin"] >= 0).astype(int)
        fit = smf.glm("n ~ above * x", data=counts, family=sm.families.Poisson()).fit()
        lo, hi = np.exp(fit.conf_int().loc["above"].to_numpy())
        return float(np.exp(fit.params["above"])), float(lo), float(hi)

    return rd_density_jump, rd_local_linear


@app.cell
def _(BLUE, GREY, INK, ORANGE, m08_quasi, mo, np, plt, rd_bandwidth, rd_density_jump, rd_local_linear, rd_manipulation):
    def rd_demo(h, manipulation, cutoff=60.0):
        frame, tr = m08_quasi.simulate_rd(manipulation=manipulation)
        jump, se, fit = rd_local_linear(frame, h, cutoff=cutoff)
        ratio, ratio_lo, ratio_hi = rd_density_jump(frame, cutoff)
        binned = frame.assign(b=np.floor(frame.score) + 0.5).groupby("b").opp_created.mean()
        binned = binned[(binned.index > 30) & (binned.index < 90)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
        ax = axes[0]
        ax.axvspan(cutoff - h, cutoff + h, color=GREY, alpha=0.15)
        ax.scatter(binned.index, binned.values, s=14, color=np.where(binned.index >= cutoff, BLUE, ORANGE))
        for side, colour in [(0, ORANGE), (1, BLUE)]:
            xs = np.linspace(-h, 0, 20) if side == 0 else np.linspace(0, h, 20)
            p = fit.params
            ys = p["Intercept"] + p["outreach"] * side + p["x"] * xs + p["outreach:x"] * side * xs
            ax.plot(xs + cutoff, ys, color=colour, lw=2.5)
        ax.axvline(cutoff, color=INK, lw=1, ls=":")
        ax.set_xlabel("Lead score (1-point bins; shaded = bandwidth)")
        ax.set_ylabel("Share creating an opportunity")
        axes[1].hist(frame.score[(frame.score > cutoff - 12) & (frame.score < cutoff + 12)],
                     bins=np.arange(cutoff - 12, cutoff + 12.01, 1), color=GREY)
        axes[1].axvline(cutoff, color=INK, lw=1, ls=":")
        axes[1].set_xlabel("Lead score near the cutoff")
        axes[1].set_ylabel("Leads")
        fig.tight_layout()
        stats = mo.hstack([
            mo.stat(f"{jump:+.3f}", label="Estimated jump at 60", caption=f"std err {se:.3f}"),
            mo.stat(f"{tr['effect_at_cutoff']:+.3f}", label="True effect at 60"),
            mo.stat(f"{ratio:.2f}", label="Density ratio, above / below", caption=f"95% interval {ratio_lo:.2f} to {ratio_hi:.2f}; 1 means no sorting"),
            mo.stat(f"{tr['n_bumped']}", label="Leads whose score was bumped"),
        ], justify="start", gap=2)
        return mo.vstack([stats, fig])

    rd_demo(rd_bandwidth.value, rd_manipulation.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With no manipulation the estimate sits near the truth for moderate bandwidths, gets noisy
    below about 4 points, and drifts once the bandwidth is wide enough for the S-shaped curve
    to defeat a straight line. With manipulation at 0.4 about 200 bumped leads out of
    20,000 are enough to push the estimate well above the truth, and the histogram shows a
    notch below 60 and a pile just above it. Narrowing the bandwidth makes the bias **worse**,
    because the bumped leads are a larger share of a smaller window.

    ### 3.2 Estimate: Bayesian local linear RD

    Within the bandwidth, with $x$ the score minus the cutoff in units of 10 points and $T$ the
    outreach indicator:

    $$Y_i \sim \text{Normal}\big(a + \tau T_i + b\,x_i + c\,T_i x_i,\; \sigma\big), \qquad \tau \sim \text{Normal}(0, 0.3).$$

    $\tau$ is the jump at the cutoff. The outcome is binary and the likelihood is Gaussian, a
    linear probability model, for the same reason as in the IV model: the estimand is a
    difference of two conditional means at one point, and locally the means are what we model.
    """)
    return


@app.cell
def _(RD_CUTOFF, mo, np, pm, rd_leads):
    RD_MAIN_BANDWIDTH = 8

    def rd_window(frame, h, col="opp_created", standardize=False):
        window = frame[(frame.score - RD_CUTOFF).abs() <= h]
        y = window[col].to_numpy(float)
        if standardize:
            y = (y - y.mean()) / y.std()
        return (window.score.to_numpy() - RD_CUTOFF) / 10, window.outreach.to_numpy(float), y

    def build_rd_model(frame, h):
        x, t, y = rd_window(frame, h)
        with pm.Model() as model:
            level = pm.Normal("level", 0.3, 0.3)
            jump = pm.Normal("jump", 0, 0.3)
            slope = pm.Normal("slope", 0, 0.5)
            slope_change = pm.Normal("slope_change", 0, 0.5)
            sigma = pm.HalfNormal("sigma", 0.5)
            pm.Normal("opp", level + jump * t + slope * x + slope_change * t * x, sigma, observed=y)
        return model

    rd_model = build_rd_model(rd_leads, RD_MAIN_BANDWIDTH)

    def rd_prior_check():
        with rd_model:
            prior = pm.sample_prior_predictive(draws=1000, random_seed=85)
        at_cut = prior["prior"]["level"].values.ravel()
        jump = prior["prior"]["jump"].values.ravel()
        return mo.md(
            f"**Prior predictive check.** Prior 89% interval for the opportunity rate just below the cutoff: "
            f"`[{np.quantile(at_cut, 0.055):.2f}, {np.quantile(at_cut, 0.945):.2f}]`; for the jump: "
            f"`[{np.quantile(jump, 0.055):+.2f}, {np.quantile(jump, 0.945):+.2f}]`. A linear probability model can put "
            "prior mass below 0, which is harmless here because the data pin the level down. The prior on the jump allows "
            "outreach to move the rate by almost 50 points either way. That is far more than is plausible, so the prior "
            "will not drive the result.")

    rd_prior_check()
    return RD_MAIN_BANDWIDTH, build_rd_model, rd_model, rd_window


@app.cell
def _(ck, pm, rd_model):
    with rd_model:
        rd_idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=86, progressbar=False)
    ck.check.diagnostics(rd_idata)
    return (rd_idata,)


@app.cell
def _(BLUE, INK, RD_CUTOFF, RD_MAIN_BANDWIDTH, np, plt, pm, rd_idata, rd_leads, rd_model):
    def rd_ppc_figure():
        with rd_model:
            ppc = pm.sample_posterior_predictive(rd_idata.isel(draw=slice(None, None, 10)), random_seed=87,
                                                 progressbar=False)
        window = rd_leads[(rd_leads.score - RD_CUTOFF).abs() <= RD_MAIN_BANDWIDTH]
        rep = ppc["posterior_predictive"]["opp"].values.reshape(-1, len(window))
        bins = np.floor(window.score.to_numpy() - RD_CUTOFF).astype(int)
        centres, observed, lo, hi = [], [], [], []
        for b in np.unique(bins):
            mask = bins == b
            rep_means = rep[:, mask].mean(axis=1)
            centres.append(RD_CUTOFF + b + 0.5)
            observed.append(window.opp_created.to_numpy()[mask].mean())
            lo.append(np.quantile(rep_means, 0.055))
            hi.append(np.quantile(rep_means, 0.945))
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        ax.vlines(centres, lo, hi, color=BLUE, lw=5, alpha=0.5, label="89% of replicated bin means")
        ax.scatter(centres, observed, color=INK, s=18, zorder=3, label="observed bin mean")
        ax.axvline(RD_CUTOFF, color=INK, lw=1, ls=":")
        ax.set_xlabel("Lead score")
        ax.set_ylabel("Share creating an opportunity")
        ax.set_title("Posterior predictive check inside the bandwidth", fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        return fig

    rd_ppc_figure()
    return


@app.cell
def _(RD_CUTOFF, known, mo, np, rd_idata, rd_leads, rd_naive, rd_truth):
    def rd_interpretation():
        jump = rd_idata["posterior"]["jump"].values.ravel()
        lo, hi = np.quantile(jump, [0.055, 0.945])
        newly = int(((rd_leads.score >= RD_CUTOFF - 5) & (rd_leads.score < RD_CUTOFF)).sum())
        return mo.md(f"""
    **Posterior.** Jump at the cutoff: mean `{jump.mean():+.3f}`, 89% interval `[{lo:+.3f}, {hi:+.3f}]`, and
    `P(jump > 0) = {(jump > 0).mean():.3f}`. True effect at the cutoff: `{known(rd_truth, "effect_at_cutoff")}`.
    The naive gap was `{rd_naive:+.3f}`, more than twice as large.

    **Decision.** Lowering the threshold from {RD_CUTOFF:.0f} to {RD_CUTOFF - 5:.0f} would route {newly:,} more of these leads to SDRs.
    If the effect just below the cutoff equals the effect at it, that is `{newly * jump.mean():.0f}` extra opportunities
    (89% interval `{newly * lo:.0f}` to `{newly * hi:.0f}`). The "if" carries weight. The design identifies the effect at
    {RD_CUTOFF:.0f} and nowhere else. Five points away is a mild extrapolation. A proposal to drop the threshold to 40 is a
    question this data cannot answer, however tight the interval looks.
    """)

    rd_interpretation()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Refute: bandwidth, balance and density

    Three checks, in the order you would run them.

    1. **Bandwidth sensitivity.** The estimate should be stable across reasonable bandwidths.
       If it moves systematically as $h$ grows, the line is absorbing curvature.
    2. **Covariate balance at the cutoff.** Run the same RD with a **pre-treatment covariate**
       as the outcome. Outreach cannot change company size or lead source, so a jump there
       means the leads on the two sides differ in kind. It is a placebo test.
    3. **Density of the running variable.** If nobody sorts, the count of leads is smooth
       through the cutoff. A pile-up on one side is evidence of manipulation.

    For the first two we fit one PyMC model that holds several independent local regressions,
    indexed by a `panel` dimension: the outcome at five bandwidths, and two standardised
    covariates at the main bandwidth. The panels share nothing. Stacking them just means one
    compilation instead of seven.
    """)
    return


@app.cell
def _(RD_MAIN_BANDWIDTH, ck, np, pm, rd_leads, rd_window):
    rd_panel_specs = [("opp_created", h, False) for h in (4, 6, 8, 12, 16)] + [
        ("employees_log", RD_MAIN_BANDWIDTH, True), ("inbound", RD_MAIN_BANDWIDTH, True)]
    rd_panel_names = [f"{col} | h={h}" for col, h, _ in rd_panel_specs]

    def fit_rd_panels():
        parts = [rd_window(rd_leads, h, col, standardize=std) for col, h, std in rd_panel_specs]
        k = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)])
        x, t, y = (np.concatenate([p[j] for p in parts]) for j in range(3))
        with pm.Model(coords={"panel": rd_panel_names}):
            level = pm.Normal("level", 0, 1, dims="panel")
            jump = pm.Normal("jump", 0, 0.5, dims="panel")
            slope = pm.Normal("slope", 0, 1, dims="panel")
            slope_change = pm.Normal("slope_change", 0, 1, dims="panel")
            sigma = pm.HalfNormal("sigma", 1, dims="panel")
            pm.Normal("y", level[k] + jump[k] * t + slope[k] * x + slope_change[k] * t * x, sigma[k], observed=y)
            return pm.sample(draws=1000, tune=1000, chains=4, random_seed=88, progressbar=False)

    rd_panel_idata = fit_rd_panels()
    ck.check.diagnostics(rd_panel_idata)
    return rd_panel_idata, rd_panel_names


@app.cell
def _(BLUE, INK, ORANGE, RD_CUTOFF, mo, np, plt, rd_density_jump, rd_leads, rd_panel_idata, rd_panel_names, rd_truth):
    def rd_refutation_view():
        jump = rd_panel_idata["posterior"]["jump"]
        mean = jump.mean(("chain", "draw")).values
        lo, hi = jump.quantile([0.055, 0.945], ("chain", "draw")).values
        is_outcome = np.array([name.startswith("opp_created") for name in rd_panel_names])
        fig, axes = plt.subplots(1, 2, figsize=(11, 2.8))
        for ax, mask, colour, title in [(axes[0], is_outcome, BLUE, "Outcome: jump in opportunity rate, by bandwidth"),
                                        (axes[1], ~is_outcome, ORANGE, "Placebo: jump in pre-treatment covariates (SD units)")]:
            idx = np.flatnonzero(mask)
            ax.errorbar(mean[idx], range(len(idx)), xerr=[mean[idx] - lo[idx], hi[idx] - mean[idx]], fmt="o", color=colour, capsize=3)
            ax.set_yticks(range(len(idx)))
            ax.set_yticklabels([rd_panel_names[i] for i in idx], fontsize=8)
            ax.axvline(0, color=INK, lw=1, ls=":")
            ax.set_title(title, fontsize=10, loc="left")
            ax.invert_yaxis()
            ax.margins(y=0.25)
        if rd_truth is not None:
            axes[0].axvline(rd_truth["effect_at_cutoff"], color=INK, lw=1.5)
        fig.tight_layout()
        ratio, ratio_lo, ratio_hi = rd_density_jump(rd_leads, RD_CUTOFF)
        placebo = "; ".join(f"`{rd_panel_names[i]}`: `{mean[i]:+.2f}` SD, 89% interval `[{lo[i]:+.2f}, {hi[i]:+.2f}]`"
                            for i in np.flatnonzero(~is_outcome))
        outcome_range = f"`{mean[is_outcome].min():+.3f}` to `{mean[is_outcome].max():+.3f}`"
        balanced = all(lo[i] < 0 < hi[i] for i in np.flatnonzero(~is_outcome))
        balance_note = ("Both intervals include zero." if balanced else
                        "At least one interval excludes zero. Find out why before trusting the outcome jump.")
        return mo.vstack([fig, mo.md(f"""
    - **Bandwidth.** Posterior means run from {outcome_range} across bandwidths of 4 to 16 points, with intervals that
      overlap heavily and narrow as the window widens. No trend. (Solid line: the true effect.)
    - **Balance.** {placebo}. {balance_note}
    - **Density.** Ratio of the lead density just above the cutoff to just below: `{ratio:.2f}` (95% interval
      `{ratio_lo:.2f}` to `{ratio_hi:.2f}`), from a Poisson regression on 1-point bin counts. Consistent with 1, so no sign of sorting.
      A quick frequentist check is enough for this one.

    All three pass. That is necessary and not sufficient: the checks can catch manipulation that leaves a trace in the
    density or in a covariate you hold. Sorting on something unrecorded, by few enough leads, passes all three.
    Exercise 4 runs these checks on data where the reps did manipulate scores.
    """)])

    rd_refutation_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The front door: a webinar that works through one feature

    **Query.** The VP of Customer Success wants the effect of the "scheduled publishing"
    webinar on expansion ARR.

    **The problem.** Accounts with a strong internal champion show up to webinars and expand
    more regardless. Champion strength is latent, there was no randomised invitation, and
    there is no threshold. Backdoor adjustment, IV and RD are all unavailable.

    **What is available.** Product has a strong claim about mechanism: the webinar does one
    thing, which is get accounts to activate scheduled publishing. If that is the whole story,
    the mediator identifies the effect.
    """)
    return


@app.cell
def _(ck, fd_accounts, fd_truth, known, m08_quasi, mo, smf):
    fd_naive = fd_accounts.loc[fd_accounts.webinar == 1, "expansion_arr"].mean() - fd_accounts.loc[fd_accounts.webinar == 0, "expansion_arr"].mean()
    fd_adjusted = smf.ols("expansion_arr ~ webinar + C(segment)", data=fd_accounts).fit().params["webinar"]
    mo.vstack([
        mo.hstack([
            mo.stat(f"${fd_naive:,.1f}k", label="Attended minus did not", caption="Expansion ARR per account"),
            mo.stat(f"${fd_adjusted:,.1f}k", label="Adjusted for segment"),
            mo.stat("unknown" if fd_truth is None else f"${fd_truth['ate']:,.1f}k", label="True average effect",
                    caption="Known only in simulation"),
        ], justify="start", gap=2),
        ck.dags.draw(m08_quasi.FD_DAG, latent=m08_quasi.FD_LATENT, treatment="webinar", outcome="expansion_arr",
                     pos={"webinar": (0, 0), "activated": (1, 0), "expansion_arr": (2, 0), "champion": (1, 1)},
                     figsize=(7.5, 3.2), title="Model: the front-door graph. champion is latent."),
    ])
    return (fd_naive,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.1 Identify: the front-door formula, step by step

    Write $W$ for webinar, $M$ for activation, $Y$ for expansion, $U$ for the latent champion.
    The graph makes three claims: (i) every directed path from $W$ to $Y$ goes through $M$;
    (ii) nothing confounds $W$ and $M$; (iii) every backdoor path from $M$ to $Y$ is blocked by $W$.

    **Step 1. The effect of $W$ on $M$ is identified with no adjustment.** The only other path
    from $W$ to $M$ is $W \leftarrow U \rightarrow Y \leftarrow M$, and $Y$ is a collider on
    it, so it is closed.

    $$P(m \mid do(w)) = P(m \mid w)$$

    **Step 2. The effect of $M$ on $Y$ is identified by adjusting for $W$.** The backdoor path
    is $M \leftarrow W \leftarrow U \rightarrow Y$. Conditioning on $W$ blocks it. This is an
    ordinary backdoor adjustment in which the **treatment of the original question plays the
    role of the control variable**:

    $$P(y \mid do(m)) = \sum_{w'} P(y \mid m, w')\,P(w')$$

    **Step 3. Chain them.** Setting $W$ changes $Y$ only by changing $M$, so average the
    step-2 quantity over the step-1 distribution:

    $$P(y \mid do(w)) = \sum_{m} P(m \mid w) \sum_{w'} P(y \mid m, w')\,P(w')$$

    Every term on the right is observational, and $U$ does not appear. With a binary mediator
    the average effect collapses to a product of two effects:

    $$\text{ATE} = \underbrace{\big[P(M{=}1 \mid W{=}1) - P(M{=}1 \mid W{=}0)\big]}_{\text{webinar} \rightarrow \text{activation}} \times \underbrace{\sum_{w'} \big(E[Y \mid M{=}1, w'] - E[Y \mid M{=}0, w']\big) P(w')}_{\text{activation} \rightarrow \text{expansion, adjusted for } W}$$

    ### 4.2 Estimate, first way: plug in the sample means
    """)
    return


@app.cell
def _(fd_accounts, fd_naive, fd_truth, mo, pd):
    def frontdoor_plugin(frame, w="webinar", m="activated", y="expansion_arr"):
        """Plug-in front-door estimate for a binary treatment and binary mediator."""
        p_m = frame.groupby(w)[m].mean()
        cell = frame.groupby([m, w])[y].mean()
        p_w = frame[w].mean()
        m_effect = sum((cell[1, wv] - cell[0, wv]) * (p_w if wv == 1 else 1 - p_w) for wv in (0, 1))
        return {"w_on_m": p_m[1] - p_m[0], "m_on_y": m_effect, "ate": (p_m[1] - p_m[0]) * m_effect}

    fd_plugin = frontdoor_plugin(fd_accounts)
    mo.vstack([
        pd.DataFrame({
            "piece": ["Step 1: webinar → activation (difference in activation rate)",
                      "Step 2: activation → expansion, adjusted for webinar ($k)",
                      "Step 3: product = front-door estimate of the ATE ($k)",
                      "Naive difference ($k)"],
            "estimate": [fd_plugin["w_on_m"], fd_plugin["m_on_y"], fd_plugin["ate"], fd_naive],
            "truth": ["" if fd_truth is None else round(v, 3) for v in (
                [fd_truth["effect_webinar_on_activation"], fd_truth["effect_activation_on_expansion"], fd_truth["ate"]]
                if fd_truth is not None else [0, 0, 0])] + [""],
        }).round(3),
    ])
    return (frontdoor_plugin,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Estimate, second way: a PyMC model and `pm.do`

    The model has one node per factor of the formula: $P(w)$, $P(m \mid w)$ and
    $E[Y \mid m, w]$ as a free 2 by 2 table of means. Then:

    - Step 1 is read straight off the posterior of $P(m \mid w)$.
    - Step 2 is an intervention on the **mediator**: `pm.do(model, {"activated": 1})` cuts the
      edge `webinar → activated`, and the posterior predictive of `expansion` with `webinar`
      re-drawn from its marginal is the backdoor adjustment $\sum_{w'} E[Y \mid m, w'] P(w')$.
    - Step 3 multiplies them, draw by draw, so the uncertainty in both steps reaches the answer.

    Do **not** call `pm.do(model, {"webinar": 1})` on this model and read off `expansion`.
    The arrow `webinar → expansion` in the model stands for the champion's confounding, not
    for a causal effect, and intervening on it would return the naive difference. The model is
    a factorisation of the observed data. The causal reading comes from the derivation above.
    """)
    return


@app.cell
def _(fd_accounts, mo, np, pm):
    def build_fd_model(frame):
        with pm.Model(coords={"obs": np.arange(len(frame))}) as model:
            p_w = pm.Beta("p_w", 1, 1)
            webinar = pm.Bernoulli("webinar", p_w, observed=frame.webinar.to_numpy(), dims="obs")
            p_m = pm.Beta("p_m", 1, 1, shape=2)
            activated = pm.Bernoulli("activated", p_m[webinar], observed=frame.activated.to_numpy(), dims="obs")
            mu = pm.Normal("mu", 10, 20, shape=(2, 2))             # indexed [activated, webinar], $k
            sigma = pm.HalfNormal("sigma", 15)
            pm.Normal("expansion", mu[activated, webinar], sigma, observed=frame.expansion_arr.to_numpy(), dims="obs")
        return model

    fd_model = build_fd_model(fd_accounts)

    def fd_prior_check():
        with fd_model:
            prior = pm.sample_prior_predictive(draws=1000, random_seed=89)
        mu = prior["prior"]["mu"].values[0]
        p_m = prior["prior"]["p_m"].values[0]
        implied = (p_m[:, 1] - p_m[:, 0]) * ((mu[:, 1, :] - mu[:, 0, :]).mean(axis=1))
        y = prior["prior_predictive"]["expansion"].values.ravel()
        return mo.md(
            f"**Prior predictive check.** Implied prior for the front-door ATE: 89% interval "
            f"`[{np.quantile(implied, 0.055):+.1f}, {np.quantile(implied, 0.945):+.1f}]` \\$k. Simulated expansion values: "
            f"89% within `[{np.quantile(y, 0.055):.0f}, {np.quantile(y, 0.945):.0f}]` \\$k. Wide for a business where a typical "
            f"account expands by about {fd_accounts.expansion_arr.mean():.0f} \\$k, symmetric about no effect, and not committed to a sign.")

    fd_prior_check()
    return (fd_model,)


@app.cell
def _(ck, fd_model, pm):
    with fd_model:
        fd_idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=90, progressbar=False)
    ck.check.diagnostics(fd_idata)
    return (fd_idata,)


@app.cell
def _(BLUE, INK, fd_accounts, fd_idata, fd_model, np, plt, pm):
    def fd_ppc_figure():
        with fd_model:
            ppc = pm.sample_posterior_predictive(fd_idata.isel(draw=slice(None, None, 20)), var_names=["expansion"],
                                                 random_seed=91, progressbar=False)
        rep = ppc["posterior_predictive"]["expansion"].values.reshape(-1, len(fd_accounts))
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        bins = np.linspace(fd_accounts.expansion_arr.min(), fd_accounts.expansion_arr.max(), 60)
        for row in rep[:40]:
            ax.hist(row, bins=bins, histtype="step", color=BLUE, alpha=0.25, density=True)
        ax.hist(fd_accounts.expansion_arr, bins=bins, histtype="step", color=INK, lw=2, density=True)
        ax.set_xlabel("Expansion ARR, $k (black: observed; blue: 40 posterior predictive datasets)")
        ax.set_yticks([])
        fig.tight_layout()
        return fig

    fd_ppc_figure()
    return


@app.cell
def _(BLUE, INK, ORANGE, fd_accounts, fd_idata, fd_model, fd_naive, fd_truth, mo, np, plt, pm):
    def frontdoor_posterior():
        expected = {}
        for m_value in (0, 1):
            with pm.do(fd_model, {"activated": np.full(len(fd_accounts), m_value)}):
                pred = pm.sample_posterior_predictive(fd_idata, var_names=["webinar", "expansion"], predictions=True,
                                                      random_seed=92 + m_value, progressbar=False)
            expected[m_value] = pred["predictions"]["expansion"].mean("obs")      # E[Y | do(M = m)], one per draw
        p_m = fd_idata["posterior"]["p_m"]
        step1 = (p_m.isel(p_m_dim_0=1) - p_m.isel(p_m_dim_0=0)).values.ravel()
        step2 = (expected[1] - expected[0]).values.ravel()
        return step1, step2, step1 * step2

    fd_step1, fd_step2, fd_ate_draws = frontdoor_posterior()

    def fd_posterior_view():
        lo, hi = np.quantile(fd_ate_draws, [0.055, 0.945])
        fig, ax = plt.subplots(figsize=(7, 2.6))
        ax.hist(fd_ate_draws, bins=60, color=BLUE, alpha=0.7)
        ax.axvline(fd_naive, color=ORANGE, lw=2, label="naive difference")
        if fd_truth is not None:
            ax.axvline(fd_truth["ate"], color=INK, lw=2, label="true ATE")
        ax.set_xlabel("Effect of the webinar on expansion ARR, $k per account")
        ax.set_yticks([])
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        attendees = int(fd_accounts.webinar.sum())
        return mo.vstack([fig, mo.md(f"""
    **Posterior.** Step 1 (webinar → activation): `{fd_step1.mean():+.3f}`. Step 2 (activation → expansion, via `pm.do`):
    `{fd_step2.mean():+.2f}` \\$k. Front-door ATE: mean `{fd_ate_draws.mean():.2f}` \\$k, 89% interval `[{lo:.2f}, {hi:.2f}]`.
    True ATE: `{"unknown" if fd_truth is None else format(fd_truth["ate"], ".2f")}` \\$k. The naive difference was `{fd_naive:.2f}` \\$k.

    **Decision.** {attendees:,} accounts attended. The webinar's contribution to expansion is about
    \\${attendees * fd_ate_draws.mean() / 1000:.1f}M (89% interval \\${attendees * lo / 1000:.1f}M to \\${attendees * hi / 1000:.1f}M),
    assuming attendees respond like the average account. The naive figure would have credited it with
    \\${attendees * fd_naive / 1000:.1f}M, most of which is the champion's doing.
    """)])

    fd_posterior_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Refute: break the two assumptions

    The front door leans on two structural claims that the data cannot check. Break each one
    in the simulator and watch the estimate. The plug-in estimator is used here because it is
    instant.
    """)
    return


@app.cell
def _(mo):
    fd_leak = mo.ui.slider(0.0, 6.0, 0.5, value=0.0, label="Direct effect webinar → expansion that bypasses activation (\\$k)", show_value=True)
    fd_champion_m = mo.ui.slider(0.0, 1.5, 0.1, value=0.0, label="Champion → activation (logit scale)", show_value=True)
    mo.hstack([fd_leak, fd_champion_m], justify="start", gap=2)
    return fd_champion_m, fd_leak


@app.cell
def _(BLUE, INK, ORANGE, fd_champion_m, fd_leak, frontdoor_plugin, m08_quasi, mo, plt):
    def frontdoor_violation_demo(leak, champion_m):
        frame, tr = m08_quasi.simulate_frontdoor(direct_leak=leak, champion_on_activation=champion_m)
        est = frontdoor_plugin(frame)["ate"]
        fig, ax = plt.subplots(figsize=(6.5, 2.2))
        ax.barh(["True ATE", "Front-door estimate", "Naive difference"], [tr["ate"], est, tr["naive"]],
                color=[INK, BLUE, ORANGE])
        ax.axvline(tr["ate"], color=INK, lw=1, ls=":")
        ax.invert_yaxis()
        ax.set_xlabel("Effect of the webinar on expansion ARR, $k")
        fig.tight_layout()
        if leak == 0 and champion_m == 0:
            note = "Both assumptions hold. The front-door estimate recovers the truth."
        elif champion_m == 0:
            note = (f"Full mediation is broken. The front door still measures the part of the effect that flows through "
                    f"activation and misses the direct \\${leak:.1f}k entirely. It is biased **down** by exactly the leak.")
        else:
            note = ("The champion now drives activation directly, so step 2 is confounded: among accounts with the same "
                    "webinar status, the activated ones have stronger champions. The estimate is biased **up**.")
        return mo.vstack([fig, mo.md(note)])

    frontdoor_violation_demo(fd_leak.value, fd_champion_m.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How often does this design hold?** Rarely, and you should say so when you use it. The
    second slider is the realistic failure. Anything that makes an account both likely to act
    on the webinar and likely to expand (a champion, a new budget, an engaged admin) is a
    cause of the mediator shared with the outcome. The first failure is nearly as common:
    webinars build relationships and surface other features. The front door earns its place
    when the mediator is close to mechanical (a feature flag that the treatment flips, a
    dosage actually delivered) and measured for everyone. Treat a front-door estimate as one
    argument among several, and pair it with the sensitivity analysis from Module 12.

    ## 5. Let DoWhy do the identification

    You derived three estimands by hand. DoWhy derives them from the graph. Latent nodes stay
    in the graph string, and DoWhy treats any node with no column in the data as unobserved.
    Three queries on the Module 8 graphs:
    """)
    return


@app.cell
def _(CausalModel, ck, fd_accounts, iv_leads, m08_quasi, mo, pd):
    def identify(data, edges, treatment, outcome):
        model = CausalModel(data=data.drop(columns=[c for c in ("lead_id", "account_id") if c in data.columns]),
                            treatment=treatment, outcome=outcome, graph=ck.dags.to_dot(edges))
        return model.identify_effect(proceed_when_unidentifiable=True)

    dowhy_estimands = {
        "workshop → conversion (encouragement graph)": identify(iv_leads, m08_quasi.IV_DAG, "attended", "converted"),
        "email → conversion (same graph, different query)": identify(iv_leads, m08_quasi.IV_DAG, "nudged", "converted"),
        "webinar → expansion (front-door graph)": identify(fd_accounts, m08_quasi.FD_DAG, "webinar", "expansion_arr"),
    }

    def found(estimand, kind):
        return "found" if estimand.estimands.get(kind) else "none"

    dowhy_table = pd.DataFrame([
        {"query": name, "backdoor": found(e, "backdoor"), "iv": found(e, "iv"), "frontdoor": found(e, "frontdoor"),
         "backdoor set": ", ".join(e.get_backdoor_variables()) if e.estimands.get("backdoor") else ""}
        for name, e in dowhy_estimands.items()])
    mo.vstack([dowhy_table,
               mo.accordion({f"Full DoWhy output: {name}": mo.md(f"```\n{e}\n```") for name, e in dowhy_estimands.items()})])
    return (dowhy_estimands,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table against what you derived:

    - **Workshop → conversion.** No backdoor set, because `buyer_intent` has no column. DoWhy
      finds the instrument and prints the Wald ratio as a ratio of derivatives, with the
      exclusion and as-if-random assumptions written out. It does not print monotonicity:
      the graph cannot express it, and it is still required for the LATE reading.
    - **Email → conversion.** The same graph with the instrument as the treatment has a
      backdoor estimand with an **empty** adjustment set. That is the ITT, identified by
      randomisation alone. One graph supports several queries with different answers.
    - **Webinar → expansion.** No backdoor set, no instrument, and a front-door estimand
      through `activated`, with full mediation and the two unconfoundedness conditions listed.

    DoWhy has no RD identifier. A sharp cutoff is a positivity failure plus a continuity
    assumption, and neither is a statement about graph structure.

    ## 6. Sports case: the tee-time wave draw

    This PGA data is **simulated** (`ck.pga.load_rounds`), in the shape of a round-level
    strokes-gained export. In rounds 1 and 2 every player is drawn at random into the morning
    or afternoon wave, and the waves swap for round 2. Weather differs between waves, so on
    some days one wave has a real scoring advantage. Because the draw is random, each
    event-round is a small **randomised experiment** on the effect of tee time.

    **Query.** For each event-round, how many strokes did the PM wave gain on the AM wave?
    **Identification.** `tee_wave` has no parents in the DAG. The difference in mean strokes
    gained between waves is causal with no adjustment, exactly like the ITT above.
    **Estimation.** Each event-round has about 60 players per wave and a round of golf has a
    standard deviation near 2 strokes, so a raw difference has a standard error near 0.37
    strokes. That is the size of the thing being measured. A hierarchical model pools across
    event-rounds, and player effects soak up skill differences between the two random halves.
    """)
    return


@app.cell
def _(ck, np, pd):
    pga_rounds, pga_truth = ck.pga.load_rounds()

    def build_wave_frame(rounds):
        frame = rounds[rounds.round_num <= 2].copy()
        frame["pm_half"] = np.where(frame.tee_wave == "PM", 0.5, -0.5)
        frame["event_round"] = frame.event_id.astype(str) + "-R" + frame.round_num.astype(str)
        return frame.reset_index(drop=True)

    wave_rounds = build_wave_frame(pga_rounds)
    wave_er_idx, wave_er_labels = pd.factorize(wave_rounds.event_round)
    wave_player_idx, wave_player_labels = pd.factorize(wave_rounds.player)
    wave_raw = (wave_rounds[wave_rounds.tee_wave == "PM"].groupby("event_round").sg_total.mean()
                - wave_rounds[wave_rounds.tee_wave == "AM"].groupby("event_round").sg_total.mean()).reindex(wave_er_labels)
    wave_truth = None if pga_truth is None else (
        pga_truth["waves"].assign(event_round=lambda d: d.event_id.astype(str) + "-R" + d.round_num.astype(str))
        .set_index("event_round").pm_advantage.reindex(wave_er_labels))
    wave_rounds[["event_id", "round_num", "player", "tee_wave", "sg_total", "made_cut"]].head(6)
    return (pga_rounds, pga_truth, wave_er_idx, wave_er_labels, wave_player_idx, wave_player_labels, wave_raw,
            wave_rounds, wave_truth)


@app.cell
def _(mo, np, pm, wave_er_idx, wave_er_labels, wave_player_idx, wave_player_labels, wave_rounds):
    def build_wave_model():
        with pm.Model(coords={"event_round": wave_er_labels, "player": wave_player_labels}) as model:
            mu_wave = pm.Normal("mu_wave", 0, 0.5)                    # average PM advantage across all event-rounds
            tau_wave = pm.HalfNormal("tau_wave", 1.0)                 # how much the advantage varies
            z_wave = pm.Normal("z_wave", 0, 1, dims="event_round")
            pm_advantage = pm.Deterministic("pm_advantage", mu_wave + tau_wave * z_wave, dims="event_round")
            sd_skill = pm.HalfNormal("sd_skill", 1.0)
            skill = pm.Normal("skill", 0, sd_skill, dims="player")   # centred: 100+ rounds per player
            sigma = pm.HalfNormal("sigma", 3.0)
            pm.Normal("sg_total", skill[wave_player_idx] + pm_advantage[wave_er_idx] * wave_rounds.pm_half.to_numpy(),
                      sigma, observed=wave_rounds.sg_total.to_numpy())
        return model

    wave_model = build_wave_model()

    def wave_prior_check():
        with wave_model:
            prior = pm.sample_prior_predictive(draws=500, random_seed=93)
        adv = prior["prior"]["pm_advantage"].values.ravel()
        sg = prior["prior_predictive"]["sg_total"].values.ravel()
        return mo.md(
            f"**Prior predictive check.** Prior 89% interval for one event-round's PM advantage: "
            f"`[{np.quantile(adv, 0.055):+.1f}, {np.quantile(adv, 0.945):+.1f}]` strokes. For a single round's strokes gained: "
            f"`[{np.quantile(sg, 0.055):+.1f}, {np.quantile(sg, 0.945):+.1f}]`. A wave split worth two strokes is a famous bad "
            "draw, so the prior covers the plausible range without inviting ten-stroke effects.")

    wave_prior_check()
    return (wave_model,)


@app.cell
def _(ck, pm, wave_model):
    with wave_model:
        wave_idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=94, progressbar=False)
    ck.check.diagnostics(wave_idata, var_names=["mu_wave", "tau_wave", "sd_skill", "sigma", "pm_advantage", "skill"])
    return (wave_idata,)


@app.cell
def _(BLUE, INK, np, plt, pm, wave_er_idx, wave_er_labels, wave_idata, wave_model, wave_raw, wave_rounds):
    def wave_ppc_figure():
        with wave_model:
            ppc = pm.sample_posterior_predictive(wave_idata.isel(draw=slice(None, None, 10)), random_seed=95,
                                                 progressbar=False)
        rep = ppc["posterior_predictive"]["sg_total"].values.reshape(-1, len(wave_rounds))
        is_pm = wave_rounds.pm_half.to_numpy() > 0
        weights = np.zeros((len(wave_rounds), len(wave_er_labels)))
        for j in range(len(wave_er_labels)):
            in_er = wave_er_idx == j
            weights[in_er & is_pm, j] = 1 / (in_er & is_pm).sum()
            weights[in_er & ~is_pm, j] = -1 / (in_er & ~is_pm).sum()
        rep_sd = (rep @ weights).std(axis=1)          # spread of raw PM-minus-AM gaps in each replicated dataset
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.hist(rep_sd, bins=30, color=BLUE, alpha=0.7)
        ax.axvline(wave_raw.std(ddof=0), color=INK, lw=2)
        ax.set_xlabel("SD across event-rounds of the raw PM-minus-AM gap (line: observed; blue: replicated)")
        ax.set_yticks([])
        ax.set_title("Posterior predictive check on the quantity the hierarchy models", fontsize=10, loc="left")
        fig.tight_layout()
        return fig

    wave_ppc_figure()
    return


@app.cell
def _(BLUE, INK, ORANGE, mo, np, pd, plt, wave_idata, wave_raw, wave_truth):
    wave_post = wave_idata["posterior"]["pm_advantage"]
    wave_estimate = pd.Series(wave_post.mean(("chain", "draw")).values, index=wave_raw.index, name="pm_advantage")

    def wave_recovery_view():
        tau = wave_idata["posterior"]["tau_wave"].values.ravel()
        lo, hi = wave_post.quantile([0.055, 0.945], ("chain", "draw")).values
        fig, ax = plt.subplots(figsize=(6, 3.6))
        text = (f"The spread of true wave effects is estimated at `{tau.mean():.2f}` strokes "
                f"(89% interval `[{np.quantile(tau, 0.055):.2f}, {np.quantile(tau, 0.945):.2f}]`).")
        if wave_truth is not None:
            ax.scatter(wave_truth, wave_raw, s=12, color=ORANGE, alpha=0.6, label="raw difference in means")
            ax.scatter(wave_truth, wave_estimate, s=12, color=BLUE, alpha=0.8, label="hierarchical posterior mean")
            lim = [wave_truth.min() - 0.3, wave_truth.max() + 0.3]
            ax.plot(lim, lim, color=INK, lw=1, ls=":")
            ax.set_xlabel("True PM advantage (strokes)")
            rmse_raw = float(np.sqrt(((wave_raw - wave_truth) ** 2).mean()))
            rmse_model = float(np.sqrt(((wave_estimate - wave_truth) ** 2).mean()))
            coverage = float(((lo <= wave_truth.values) & (wave_truth.values <= hi)).mean())
            text += (f" The simulator used 0.55. Root-mean-square error against the true per-round advantage: "
                     f"`{rmse_raw:.2f}` strokes for the raw differences, `{rmse_model:.2f}` for the hierarchical model. "
                     f"The 89% intervals cover the truth in `{coverage:.0%}` of the {len(wave_truth)} event-rounds.")
        else:
            ax.scatter(wave_raw, wave_estimate, s=12, color=BLUE)
            ax.set_xlabel("Raw PM-minus-AM difference (strokes)")
        ax.set_ylabel("Estimated PM advantage (strokes)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        big = int((np.abs(wave_estimate) > 0.75).sum())
        sd_skill = float(wave_idata["posterior"]["sd_skill"].mean())
        text += (f" In {big} event-rounds the posterior mean advantage exceeds 0.75 strokes. For scale, one standard "
                 f"deviation of player skill in this data is `{sd_skill:.2f}` strokes per round.")
        return mo.vstack([fig, mo.md(text)])

    wave_recovery_view()
    return (wave_estimate,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.1 From natural experiment to instrument: where it works and where it breaks

    A random draw that moves scores looks like an instrument. Take the question every golf
    broadcast asks: **does a good first two rounds cause a better weekend** ("momentum"), or do
    good players simply play well on all four days?

    - Instrument $Z$: the player's **draw advantage** over rounds 1 and 2. A player who is PM
      in round 1 gains half of that round's PM advantage and, being AM in round 2, loses half
      of round 2's. So $Z = \pm\tfrac12(\delta_1 - \delta_2)$, from the posterior means above.
    - Treatment $D$: strokes gained over rounds 1 and 2. Outcome $Y$: strokes gained over rounds 3 and 4.
    - Relevance holds, independence holds by the draw, and exclusion is plausible: Thursday's
      weather does not reach Saturday.

    The problem is the **cut**. Weekend scores exist only for players who made it, and making
    the cut is a consequence of the treatment. In the simulation the true momentum effect is
    exactly zero: weekend rounds depend on skill and nothing else.
    """)
    return


@app.cell
def _(mo, np, pd, pga_rounds, pga_truth, smf, wave_estimate, wave_rounds):
    def build_pga_events():
        events = wave_rounds.loc[wave_rounds.round_num == 1, ["event_id", "player", "tee_wave"]].copy()
        d1 = wave_estimate.reindex(events.event_id.astype(str) + "-R1").to_numpy()
        d2 = wave_estimate.reindex(events.event_id.astype(str) + "-R2").to_numpy()
        events["draw_gap"] = d1 - d2                                    # event-level: how lopsided the draw was
        events["draw_adv"] = np.where(events.tee_wave == "PM", 0.5, -0.5) * events.draw_gap
        totals = (pga_rounds.assign(part=np.where(pga_rounds.round_num <= 2, "sg_r12", "sg_r34"))
                  .groupby(["event_id", "player", "part"]).sg_total.sum().unstack())
        events = events.join(totals, on=["event_id", "player"])
        events = events.join(pga_rounds.groupby(["event_id", "player"]).made_cut.first(), on=["event_id", "player"])
        if pga_truth is not None:
            events["true_skill"] = events.player.map(pga_truth["players"].skill_total)
        return events.reset_index(drop=True)

    pga_events = build_pga_events()

    def momentum_table():
        made = pga_events[pga_events.made_cut == 1]
        rng = np.random.default_rng(96)
        fs = smf.ols("sg_r12 ~ draw_adv", data=made).fit().params["draw_adv"]
        rf = smf.ols("sg_r34 ~ draw_adv", data=made).fit().params["draw_adv"]
        ids = made.event_id.unique()
        groups = {e: g[["draw_adv", "sg_r12", "sg_r34"]].to_numpy() for e, g in made.groupby("event_id")}
        boot = []
        for _ in range(400):                                             # resample whole events
            sample = np.vstack([groups[e] for e in rng.choice(ids, size=len(ids))])
            c = np.cov(sample.T)
            boot.append(c[0, 2] / c[0, 1])
        rows = [
            ("OLS of weekend score on rounds 1-2 score, cut-makers", smf.ols("sg_r34 ~ sg_r12", data=made).fit().params["sg_r12"], ""),
            ("First stage among cut-makers (strokes per stroke of draw)", fs, ""),
            ("First stage, all players", smf.ols("sg_r12 ~ draw_adv", data=pga_events).fit().params["draw_adv"], ""),
            ("IV (Wald) momentum estimate, cut-makers", rf / fs,
             f"[{np.quantile(boot, 0.055):+.2f}, {np.quantile(boot, 0.945):+.2f}]"),
        ]
        if "true_skill" in pga_events:
            rows += [("corr(draw advantage, true skill), all players", pga_events.draw_adv.corr(pga_events.true_skill), ""),
                     ("corr(draw advantage, true skill), cut-makers", made.draw_adv.corr(made.true_skill), "")]
        return pd.DataFrame(rows, columns=["quantity", "estimate", "89% bootstrap interval"]).round(3)

    pga_momentum = momentum_table()
    mo.vstack([pga_momentum, mo.md("True momentum effect in the simulation: `0`.")])
    return pga_events, pga_momentum


@app.cell
def _(mo, pga_events, pga_momentum):
    def momentum_verdict():
        est = pga_momentum.set_index("quantity").estimate
        lopsided = pga_events[pga_events.draw_gap.abs() > 0.75]
        lucky = (lopsided.draw_adv > 0)
        gap = lopsided.made_cut[lucky].mean() - lopsided.made_cut[~lucky].mean()
        corr_note = ""
        if "corr(draw advantage, true skill), cut-makers" in est.index:
            corr_note = (f" In the full field the draw is uncorrelated with true skill "
                         f"(`{est['corr(draw advantage, true skill), all players']:+.3f}`). Among cut-makers the correlation is "
                         f"`{est['corr(draw advantage, true skill), cut-makers']:+.3f}`: slightly negative, as the DAG predicts, "
                         "because a player who survived a bad draw needed more skill to do it.")
        return mo.md(f"""
    **Reading the table.**

    - OLS says each stroke gained in rounds 1 and 2 predicts `{est['OLS of weekend score on rounds 1-2 score, cut-makers']:.2f}`
      strokes on the weekend. That is skill showing up twice, not momentum.
    - The IV estimate is `{est['IV (Wald) momentum estimate, cut-makers']:+.2f}` with an interval of
      `{pga_momentum.set_index('quantity')['89% bootstrap interval']['IV (Wald) momentum estimate, cut-makers']}`. It covers the true
      zero. It also covers the OLS number. An interval that cannot separate "no momentum" from the confounded answer is
      **unusable here**, for the same reason as the weak email.
    - It is also **not identified**, and that is the more important failure. `made_cut` is a collider:
      `draw → rounds 1-2 score → made_cut ← skill`. Keeping only cut-makers conditions on it and opens a path from the
      instrument to skill, which drives the weekend score. Independence held by design in the full field and fails in the
      sample you are forced to use.{corr_note} The first stage itself is distorted by the same truncation
      (`{est['First stage among cut-makers (strokes per stroke of draw)']:.2f}` among cut-makers against
      `{est['First stage, all players']:.2f}` in the full field). The induced bias is small in this simulation because draw
      luck is small next to the spread in skill. You would not know that with real data.
    - The first stage in the full field exceeds 1 because the instrument is built from **shrunken** posterior means. A
      generated instrument changes the scale of the first stage and of the reduced form by the same factor, so the Wald ratio is
      unaffected. Do not read either piece alone as "strokes per stroke".

    **What the draw does identify.** Any outcome recorded for the **whole field** is fair game, because then nothing is
    conditioned on. The clean one is the cut itself. In the {lopsided.event_id.nunique()} events where the estimated draw gap
    exceeded 0.75 strokes, players on the lucky side made the cut `{lopsided.made_cut[lucky].mean():.1%}` of the
    time against `{lopsided.made_cut[~lucky].mean():.1%}` on the unlucky side, a gap of `{100 * gap:.1f}` points that is causal by
    randomisation. That is a usable number for anyone pricing make-the-cut markets after the tee times are published.
    A valid momentum study would need weekend outcomes that do not depend on the cut, such as no-cut events.
    """)

    momentum_verdict()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Exercises

    Each exercise has a cell with a `None` to replace, a checker, a hint and a solution.
    The helper functions defined above (`wald_estimate`, `rd_local_linear`, `rd_density_jump`,
    `frontdoor_plugin`) are yours to use.

    ### Exercise 1 · A Wald estimate on a new campaign
    Marketing reran the nudge on 20,000 leads with a less persuasive email. The data is
    `ex_campaign` (simulated, strength 0.6). Compute the Wald estimate of the workshop's
    effect on conversion.
    """)
    return


@app.cell
def _(m08_quasi):
    ex_campaign, ex_campaign_truth = m08_quasi.simulate_encouragement(n=20_000, seed=22, strength=0.6)
    return ex_campaign, ex_campaign_truth


@app.cell
def _():
    # TODO: the Wald estimate (ITT divided by first stage) on ex_campaign
    ex1_wald = None
    return (ex1_wald,)


@app.cell(hide_code=True)
def _(ck, ex1_wald, ex_campaign_truth, mo):
    mo.vstack([
        ck.check.number(ex1_wald, ex_campaign_truth["late"], tol=0.04, label="Exercise 1:"),
        ck.check.hint("Difference in mean `converted` between `nudged == 1` and `nudged == 0`, divided by the same "
                      "difference for `attended`. Or call `wald_estimate(ex_campaign)`."),
        ck.check.solution("""
    on, off = ex_campaign[ex_campaign.nudged == 1], ex_campaign[ex_campaign.nudged == 0]
    itt = on.converted.mean() - off.converted.mean()
    first_stage = on.attended.mean() - off.attended.mean()
    ex1_wald = itt / first_stage
    # same thing: wald_estimate(ex_campaign)["wald"]
    """, notes="The checker compares with the true LATE **in this campaign**: a different email recruits a different set of "
               "compliers, so the LATE can change between campaigns even though the workshop did not. "
               "Then change the seed of `ex_campaign` a few times. With 20,000 leads and a 19-point first stage the Wald "
               "estimate still moves by about 4 points from one dataset to the next. IV pays for identification with variance."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Which estimand does the decision need?
    The CMO proposes making the workshop a **mandatory step of every trial**. Which quantity
    predicts the change in conversion: `"ITT"`, `"LATE"` or `"ATE"`? Then ask yourself whether
    the encouragement design identifies it.
    """)
    return


@app.cell
def _():
    # TODO: "ITT", "LATE" or "ATE"
    ex2_estimand = None
    return (ex2_estimand,)


@app.cell(hide_code=True)
def _(ck, ex2_estimand, iv_truth, mo):
    mo.vstack([
        ck.check.choice(ex2_estimand, "ATE", label="Exercise 2:",
                        why="A mandate treats everyone, never-takers included, so the answer is the average effect over all leads. "
                            "The instrument does not identify it."),
        ck.check.hint("Who gets treated under the mandate who is not treated today? Which compliance types are they?"),
        ck.check.solution("""
    ex2_estimand = "ATE"
    """, notes="The mandate moves never-takers and compliers into the workshop. The LATE covers only the compliers. "
               + ("" if iv_truth is None else
                  f"In the simulation the never-takers' effect is {100 * iv_truth['effect_by_type']['never-taker']:.1f} points against "
                  f"{100 * iv_truth['late']:.1f} for compliers, so quoting the LATE would overstate the mandate's payoff. ")
               + "With this design you can bound the ATE (never-takers' effect lies between -1 and 1, or between 0 and the "
                 "LATE if you are willing to argue that) but you cannot point-identify it. A stronger encouragement that "
                 "converts never-takers into compliers is the experimental fix."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Your own discontinuity estimate
    Estimate the effect of SDR outreach at the cutoff on `rd_leads` with a local linear
    regression and a bandwidth of **6 points**: separate lines on each side, leads within 6
    points of 60 only.
    """)
    return


@app.cell
def _():
    # TODO: the jump in opp_created at score 60, bandwidth 6
    ex3_rd_jump = None
    return (ex3_rd_jump,)


@app.cell(hide_code=True)
def _(ck, ex3_rd_jump, mo, rd_truth):
    mo.vstack([
        ck.check.number(ex3_rd_jump, None if rd_truth is None else rd_truth["effect_at_cutoff"], tol=0.04, label="Exercise 3:"),
        ck.check.hint("Filter to `abs(score - 60) <= 6`, create `x = score - 60`, then "
                      "`smf.ols('opp_created ~ outreach * x', data=window)`. The `outreach` coefficient is the jump at `x = 0`."),
        ck.check.solution("""
    window = rd_leads[(rd_leads.score - 60).abs() <= 6].assign(x=lambda d: d.score - 60)
    ex3_rd_jump = smf.ols("opp_created ~ outreach * x", data=window).fit().params["outreach"]
    # same thing: rd_local_linear(rd_leads, 6)[0]
    """, notes="Centring the score at the cutoff is what makes the `outreach` coefficient the jump **at 60**. Without "
               "centring it is the gap between the two lines extrapolated to a score of zero."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · Catch the manipulation
    `ex_gamed` is a new quarter of lead data (simulated) in which SDRs learned where the
    threshold was. Compute the density ratio at the cutoff with `rd_density_jump` and store
    the point estimate. Then compute the RD estimate and the jump in `inbound` at a bandwidth
    of 6 and decide whether you would report the RD estimate.
    """)
    return


@app.cell
def _(m08_quasi):
    ex_gamed, ex_gamed_truth = m08_quasi.simulate_rd(manipulation=0.4, seed=5)
    return ex_gamed, ex_gamed_truth


@app.cell
def _():
    # TODO: the density ratio (above / below the cutoff) for ex_gamed
    ex4_density_ratio = None
    return (ex4_density_ratio,)


@app.cell(hide_code=True)
def _(ck, ex4_density_ratio, ex_gamed, ex_gamed_truth, mo, rd_local_linear):
    def gamed_reveal():
        if ex4_density_ratio is None:
            return mo.md("")
        jump = rd_local_linear(ex_gamed, 6)[0]
        inbound_jump = rd_local_linear(ex_gamed, 6, col="inbound")[0]
        return mo.md(f"RD estimate on the gamed data at bandwidth 6: `{jump:+.3f}` against a true `{ex_gamed_truth['effect_at_cutoff']:+.3f}`. "
                     f"Jump in `inbound` at the cutoff: `{inbound_jump:+.3f}`. {ex_gamed_truth['n_bumped']} of "
                     f"{len(ex_gamed):,} leads were bumped.")

    mo.vstack([
        ck.check.passed(None if ex4_density_ratio is None else bool(ex4_density_ratio > 1.2), label="Exercise 4:",
                        ok="The density is more than 20% higher just above the cutoff than just below. Leads are being sorted, "
                           "and the RD estimate on this data should not be reported as causal.",
                        fail="Expected a ratio clearly above 1. Take the first element of `rd_density_jump(ex_gamed)`."),
        gamed_reveal(),
        ck.check.solution("""
    ex4_density_ratio = rd_density_jump(ex_gamed)[0]
    rd_local_linear(ex_gamed, 6)[0]                   # the biased RD estimate
    rd_local_linear(ex_gamed, 6, col="inbound")[0]    # placebo: a pre-treatment covariate jumps too
    """, notes="Reps bump the leads they like, and the leads they like convert more with or without outreach. The leads "
               "just above the line are no longer comparable to those just below. One remedy is a **donut**: drop leads "
               "within a point or two of the cutoff, which costs precision and leans harder on the functional form. "
               "The better remedy is organisational: score leads with a model the reps cannot edit."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · Front door by hand
    `ex_webinar` is a second webinar cohort (simulated, front-door assumptions hold). Compute
    the front-door estimate of the webinar's average effect on expansion ARR (\$k), using the
    product form from section 4.1. Try it without `frontdoor_plugin` first.
    """)
    return


@app.cell
def _(m08_quasi):
    ex_webinar, ex_webinar_truth = m08_quasi.simulate_frontdoor(n=8000, seed=33)
    return ex_webinar, ex_webinar_truth


@app.cell
def _():
    # TODO: the front-door estimate of the ATE on ex_webinar, in $k
    ex5_frontdoor = None
    return (ex5_frontdoor,)


@app.cell(hide_code=True)
def _(ck, ex5_frontdoor, ex_webinar_truth, mo):
    mo.vstack([
        ck.check.number(ex5_frontdoor, ex_webinar_truth["ate"], tol=0.5, label="Exercise 5:", fmt=".2f"),
        ck.check.hint("Step 1: difference in `activated` rate between webinar attendees and others. Step 2: regress "
                      "`expansion_arr` on `activated` **and** `webinar`; the `activated` coefficient is the adjusted effect "
                      "(or average the within-webinar differences, weighted by P(webinar)). Multiply."),
        ck.check.solution("""
    step1 = ex_webinar.groupby("webinar").activated.mean().diff().iloc[-1]
    step2 = smf.ols("expansion_arr ~ activated + webinar", data=ex_webinar).fit().params["activated"]
    ex5_frontdoor = step1 * step2
    # same thing, fully nonparametric: frontdoor_plugin(ex_webinar)["ate"]
    """, notes="Step 2 conditions on the treatment. That looks wrong after seven modules of 'never adjust for the treatment', "
               "and it is right here: for the `activated → expansion` question, `webinar` is the variable that blocks the "
               "backdoor path through the champion."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 6 · Price the draw
    Using `pga_events` (one row per player-event; `draw_gap` is the event's estimated round-1
    minus round-2 PM advantage, `draw_adv` is the player's share of it), compute the
    difference in the probability of **making the cut** between players on the lucky side
    (`draw_adv > 0`) and the unlucky side, in events where `abs(draw_gap) > 0.5`.
    """)
    return


@app.cell
def _():
    # TODO: P(made_cut | lucky side) - P(made_cut | unlucky side) in events with |draw_gap| > 0.5
    ex6_cut_gap = None
    return (ex6_cut_gap,)


@app.cell(hide_code=True)
def _(ck, ex6_cut_gap, mo, pga_events):
    def ex6_reference():
        lopsided = pga_events[pga_events.draw_gap.abs() > 0.5]
        return float(lopsided.made_cut[lopsided.draw_adv > 0].mean() - lopsided.made_cut[lopsided.draw_adv < 0].mean())

    mo.vstack([
        ck.check.number(ex6_cut_gap, ex6_reference(), tol=0.01, label="Exercise 6:"),
        ck.check.hint("Filter `pga_events` on `draw_gap.abs() > 0.5`, then compare `made_cut.mean()` for `draw_adv > 0` "
                      "and `draw_adv < 0`."),
        ck.check.solution("""
    lopsided = pga_events[pga_events.draw_gap.abs() > 0.5]
    ex6_cut_gap = lopsided.made_cut[lopsided.draw_adv > 0].mean() - lopsided.made_cut[lopsided.draw_adv < 0].mean()
    """, notes="There is no ground-truth cut effect in the simulator, so the checker compares with the value computed from "
               "the same data. The comparison is causal because the draw is random and `made_cut` is recorded for the whole "
               "field. Selecting events on `draw_gap` is safe: it is an event-level quantity, the same for both waves. "
               "Contrast this with section 6.1, where selecting **players** on a consequence of the draw broke the design."),
    ])
    return


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The CRO wants to drop the lead-score threshold to 40", """
    His message: *"Leads that get SDR outreach create opportunities at more than twice the rate of leads that don't.
    The score threshold is leaving money on the table. I want to drop it from 60 to 40 and hire eight SDRs to cover the
    volume. Finance needs a number for incremental opportunities by Friday."*

    Write the half-page reply. It should (1) say what his comparison measures and why it is not the effect of outreach,
    (2) give the effect you can defend, with its interval, and say exactly which leads it applies to, (3) say what the
    data can and cannot tell him about leads scoring 40 to 55, (4) propose the cheapest way to get the number he
    actually needs, and (5) name the one operational risk that would invalidate the discontinuity design going forward.

    Work in new cells below. There is no single right answer; compare yours with the reference after.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **What the comparison measures.** Contacted leads scored 60 or more. Uncontacted leads scored less. The score exists
    because higher-scoring leads are better, so the gap of about 26 points mixes the effect of outreach with the
    difference in lead quality. About half of it is lead quality.

    **What I can defend.** Leads just above and just below 60 are comparable, and the opportunity rate jumps by about
    12 points at the line (89% interval roughly 9 to 16 points; the simulation's true value is 12). The estimate is
    stable across bandwidths from 4 to 16 points, company size and lead source are balanced at the cutoff, and there is no
    bunching of scores above 60. This is the effect of outreach **for leads scoring about 60**.

    **What I cannot tell you.** Whether outreach works as well on a lead scoring 45. The design has no information
    there: no lead below 60 was ever contacted. Lower-scoring leads start from a lower base rate, and an SDR call may do
    less for a lead with no intent. A forecast for the 40 to 55 band built on the 12-point figure is an assumption.
    For 55 to 59 the extrapolation is mild, and the estimate implies roughly 12 extra opportunities per 100 leads moved
    across the line.

    **The cheapest way to the real number.** Randomise. For one quarter, route a random 30% of leads scoring 40 to 59 to
    SDRs. That needs about two SDRs, not eight, and it gives the effect for exactly the band the decision is about,
    including whether it falls off with score. A cheaper partial step is to lower the cutoff to 55 and rerun this
    analysis at the new line.

    **The operational risk.** If reps can edit or influence scores, they will lift the leads they like over the line,
    and those leads convert better regardless. The discontinuity then overstates outreach. Lock the score, log every
    manual override, and rerun the density and balance checks each quarter.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - When the confounder is latent, identification has to come from **structure**: a randomised
      push on the treatment (IV), an assignment rule with a cutoff (RD), or a clean mechanism (front door).
    - Each design answers a narrower question than the one asked. IV gives the effect for
      compliers, RD the effect at the cutoff, and only the front door gives an average effect,
      under the assumptions that hold least often.
    - The assumptions that carry the weight (exclusion, no sorting, full mediation) cannot be
      tested. Relevance, density, balance and bandwidth checks can fail a design and can never
      certify one.
    - A weak instrument produces a wide posterior. Report "unusable here". Do not tune priors
      until the interval looks presentable.
    - Random assignment is undone by conditioning on its consequences. The wave draw is a
      clean experiment for the full field and a broken instrument among cut-makers.

    **Make it yours.** List the thresholds and nudges that already exist in your business:
    lead-score cutoffs, discount approval limits, health-score tiers that trigger a CSM,
    seat-count breakpoints in pricing, randomised lifecycle emails. Each is a candidate RD or
    encouragement design with data you already hold. For one of them, write down who the
    compliers are or which accounts sit at the cutoff, and whether anyone can sort around it.
    For your golf models: estimate wave effects from real tee times and check them against
    recorded weather before using them to adjust strokes gained.

    **Next:** Module 9. The untestable assumptions named here come back in Module 12, which
    asks how badly each would have to fail to change the decision.
    """)
    return


if __name__ == "__main__":
    app.run()

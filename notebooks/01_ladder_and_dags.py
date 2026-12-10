import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="01 · The ladder and the DAG")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    import coursekit as ck
    return ck, mo, np, pd, plt, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 1 · The ladder and the DAG

    **Case:** did Customer Success's guided onboarding program cause more renewals?
    **Time:** about 2 hours. **You need:** regression, nothing causal yet.

    By the end you can:

    1. Place any business question on a rung of the causal ladder, and say what that rung demands.
    2. Draw the data generating process as a DAG, including the variables you have no column for.
    3. Predict from the DAG alone which controls remove bias and which ones add it.
    4. Show all of it on data where the true effect is known.

    The habit this module builds: **model the data generating process, not the data.** A
    regression can only fit well or badly. A DAG makes claims about the world that are true or false.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m01")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Three rungs, one program

    | Rung | The question a stakeholder asks | Notation | What you must assume |
    |---|---|---|---|
    | 1 · Association | "Do onboarded accounts renew more often?" | $P(R \mid O=1)$ | Nothing causal |
    | 2 · Intervention | "If we onboarded everyone, how would renewal change?" | $E[R_{O=1} - R_{O=0}]$ | A causal DAG |
    | 3 · Counterfactual | "Acme churned without onboarding. Would it have renewed with it?" | $P(R_{O=1}=1 \mid O=0, R=0)$ | A structural causal model |

    You cannot answer a rung-$k$ question with less than rung-$k$ assumptions. More data and a
    bigger model do not substitute. A dashboard answers rung 1. The budget decision for next
    year is rung 2. Modules 1 to 10 live on rung 2; module 11 climbs to rung 3.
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
def _(DATA_PATH, ck):
    accounts, truth = ck.saas.load_accounts(DATA_PATH)
    has_truth = truth is not None
    accounts.head(8)
    return accounts, has_truth, truth


@app.cell
def _(accounts, has_truth, mo, truth):
    naive_gap = accounts.loc[accounts.onboarded == 1, "renewed"].mean() - accounts.loc[accounts.onboarded == 0, "renewed"].mean()
    mo.hstack([
        mo.stat(f"{naive_gap:+.1%}", label="Rung 1: renewal gap, onboarded minus not", caption="What the dashboard shows"),
        mo.stat(f"{truth['ate_renewed']:+.1%}" if has_truth else "unknown", label="Rung 2: true effect of onboarding everyone",
                caption="Known only because the data is simulated"),
    ], justify="start", gap=2)
    return (naive_gap,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The dashboard number is a quarter of the true effect. Nothing is wrong with the arithmetic.
    The two numbers answer different questions, and the gap between them is what this course is about.

    ## 2. Draw the process that made the data

    CSMs do not pick accounts at random. They prioritise big accounts and accounts whose early
    usage looks weak. Weak early usage also predicts churn on its own. So onboarded accounts
    start from behind.

    Dashed nodes are **latent**: real causes with no column in the warehouse. They belong in the
    DAG anyway. Letting your available columns define the graph is the most common way to get
    this wrong.
    """)
    return


@app.cell
def _(ck):
    ck.dags.draw(ck.saas.ACCOUNT_DAG, latent=ck.saas.ACCOUNT_LATENT, treatment="onboarded",
                 outcome="renewed", figsize=(9, 4.6))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Three junctions explain almost everything

    Every path in a DAG is built from three shapes. Use the controls to see what adjusting
    for the third variable $Z$ does in each one. The true effect of $X$ on $Y$ is the slider value.
    """)
    return


@app.cell
def _(mo):
    junction = mo.ui.dropdown(
        ["Fork: X ← Z → Y (confounder)", "Chain: X → Z → Y (mediator)", "Collider: X → Z ← Y"],
        value="Fork: X ← Z → Y (confounder)", label="Junction")
    z_strength = mo.ui.slider(0, 2, 0.1, value=1.0, label="Strength of the arrows touching Z", show_value=True)
    direct_effect = mo.ui.slider(-1, 1, 0.1, value=0.5, label="Direct effect of X on Y", show_value=True)
    mo.hstack([junction, z_strength, direct_effect], justify="start", gap=2)
    return direct_effect, junction, z_strength


@app.cell
def _(direct_effect, junction, mo, np, plt, z_strength):
    def simulate_junction(kind, s, b, n=20_000, seed=0):
        rng = np.random.default_rng(seed)
        if kind.startswith("Fork"):
            z = rng.normal(size=n); x = s * z + rng.normal(size=n); y = b * x + s * z + rng.normal(size=n)
            total = b
        elif kind.startswith("Chain"):
            x = rng.normal(size=n); z = s * x + rng.normal(size=n); y = b * x + s * z + rng.normal(size=n)
            total = b + s * s
        else:
            x = rng.normal(size=n); y = b * x + rng.normal(size=n); z = s * x + s * y + rng.normal(size=n)
            total = b
        unadjusted = np.linalg.lstsq(np.c_[np.ones(n), x], y, rcond=None)[0][1]
        adjusted = np.linalg.lstsq(np.c_[np.ones(n), x, z], y, rcond=None)[0][1]
        return total, unadjusted, adjusted

    junction_total, junction_unadj, junction_adj = simulate_junction(junction.value, z_strength.value, direct_effect.value)
    junction_fig, junction_ax = plt.subplots(figsize=(6.5, 2.4))
    junction_ax.barh(["True total effect", "Y ~ X", "Y ~ X + Z"], [junction_total, junction_unadj, junction_adj],
                     color=["#101828", "#2f6fde", "#d9822b"])
    junction_ax.axvline(junction_total, color="#101828", lw=1, ls=":")
    junction_ax.invert_yaxis()
    junction_ax.set_xlabel("Estimated effect of X on Y")
    junction_fig.tight_layout()
    junction_verdict = {
        "F": "Adjusting for Z **removes** the bias. Z is a common cause.",
        "C": "Adjusting for Z **removes part of the effect you wanted**. Z is how X works.",
        "Co": "Adjusting for Z **creates** bias that was not there. Z is a common effect.",
    }["Co" if junction.value.startswith("Collider") else junction.value[0]]
    mo.vstack([junction_fig, mo.md(junction_verdict)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    "Control for everything we have" is therefore bad advice. The fork says adjust. The chain
    and the collider say do not. The data cannot tell you which junction you are in, since all
    three produce a correlated $X$, $Y$ and $Z$. Only the DAG can.

    ## 4. Worked example: three regressions, one DAG

    The outcome here is net revenue retention (`nrr`, in points), because a linear model makes
    the coefficients easy to read. The DAG is the same with `nrr` in place of `renewed`.

    The **backdoor criterion** asks for a set that (a) blocks every path into the treatment
    from behind and (b) contains no descendant of the treatment. `segment` and `usage_pre` do
    that. Note that `champion` is latent and it still works: its only route to `onboarded` runs
    through `usage_pre`, which we hold fixed.
    """)
    return


@app.cell
def _(accounts, has_truth, mo, pd, smf, truth):
    specs = {
        "Nothing (dashboard)": "nrr ~ onboarded",
        "Backdoor set: segment + usage_pre": "nrr ~ onboarded + C(segment) + usage_pre",
        "+ adopted (a mediator)": "nrr ~ onboarded + C(segment) + usage_pre + adopted",
        "+ tickets (a collider)": "nrr ~ onboarded + C(segment) + usage_pre + tickets",
        "Everything in the warehouse": "nrr ~ onboarded + C(segment) + usage_pre + adopted + tickets + seats + tenure_months",
    }
    spec_fits = {name: smf.ols(f, data=accounts).fit() for name, f in specs.items()}
    spec_table = pd.DataFrame({
        "adjusting for": list(specs),
        "onboarding coefficient": [spec_fits[k].params["onboarded"] for k in specs],
        "std err": [spec_fits[k].bse["onboarded"] for k in specs],
    }).round(2)
    mo.vstack([
        mo.md(f"True average effect on NRR: **{truth['ate_nrr']:.2f} points**" if has_truth else "No answer key for your data."),
        spec_table,
    ])
    return (spec_fits,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table against the DAG:

    - **Nothing**: biased down. The open backdoor path is `onboarded ← usage_pre → nrr`.
    - **Backdoor set**: close to the truth. (It is not exact: the effect differs by segment and
      OLS weights segments by treatment variance, not by size. Module 4 fixes that.)
    - **+ adopted**: the coefficient drops, because part of onboarding's effect flows through adoption
      and you just blocked it. That is a valid answer to a different question (the direct effect).
    - **+ tickets**: biased. Onboarding causes tickets, and so does `product_pain`. Among accounts with
      the same ticket count, the onboarded ones must have had less pain, which flatters onboarding.
    - **Everything**: the mediator pulls the estimate down and the collider pushes it up. Here the two
      errors partly cancel, which is luck and not a method. A different dataset would not be so kind.

    ## 5. Exercises

    Each exercise has a cell with a `None` to replace, a checker, a hint and a solution.
    Try before you open the solution; the checker tells you if you are close.

    ### Exercise 1 · Find the open path
    List the adjustment set that satisfies the backdoor criterion for `onboarded → renewed`
    and uses the **fewest** observed variables. Use `ck.dags.backdoor_paths` to look at the paths.
    """)
    return


@app.cell
def _():
    # TODO: replace None with a list of column names, e.g. ["seats", "tickets"]
    ex1_adjustment_set = None
    return (ex1_adjustment_set,)


@app.cell(hide_code=True)
def _(ck, ex1_adjustment_set, mo):
    mo.vstack([
        ck.check.choice(ex1_adjustment_set, ["segment", "usage_pre"], label="Exercise 1:",
                        why="Both are common causes of onboarding and renewal, and neither is downstream of onboarding."),
        ck.check.hint("Print `ck.dags.backdoor_paths(ck.saas.ACCOUNT_DAG, 'onboarded', 'renewed')`. "
                      "Every path starts at `segment` or `usage_pre`. Can you drop either one?"),
        ck.check.solution("""
    paths = ck.dags.backdoor_paths(ck.saas.ACCOUNT_DAG, "onboarded", "renewed")
    ex1_adjustment_set = ["segment", "usage_pre"]
    ck.dags.is_valid_backdoor_set(ck.saas.ACCOUNT_DAG, "onboarded", "renewed", ex1_adjustment_set)  # True
    ck.dags.is_valid_backdoor_set(ck.saas.ACCOUNT_DAG, "onboarded", "renewed", ["usage_pre"])       # False
    """, notes="`segment → renewed` is a direct edge, so `segment` alone opens a path that `usage_pre` cannot block."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Predict a dependence before you test it
    In the DAG, `onboarded` and `product_pain` share no cause, so they are independent.
    Are they still independent **among accounts with the same number of tickets**?
    Answer `True` (independent) or `False` (dependent), then verify with `ck.dags.dsep`.
    """)
    return


@app.cell
def _():
    # TODO: True or False
    ex2_independent_given_tickets = None
    return (ex2_independent_given_tickets,)


@app.cell(hide_code=True)
def _(accounts, ck, ex2_independent_given_tickets, mo, truth):
    def pain_correlation():
        if truth is None:
            return mo.md("")
        both = accounts.assign(product_pain=truth["latent"]["product_pain"].to_numpy())
        overall = both.onboarded.corr(both.product_pain)
        same_tickets = both[both.tickets == 2]
        within = same_tickets.onboarded.corr(same_tickets.product_pain)
        return mo.md(f"Peeking at the latent column: corr(onboarded, product_pain) is `{overall:+.3f}` "
                     f"across all accounts and `{within:+.3f}` among accounts with exactly 2 tickets.")

    mo.vstack([
        ck.check.choice(ex2_independent_given_tickets, False, label="Exercise 2:",
                        why="`tickets` is a collider. Conditioning on it opens `onboarded → tickets ← product_pain`."),
        pain_correlation(),
        ck.check.solution("""
    ck.dags.dsep(ck.saas.ACCOUNT_DAG, "onboarded", "product_pain")               # True
    ck.dags.dsep(ck.saas.ACCOUNT_DAG, "onboarded", "product_pain", ["tickets"])  # False
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Estimate the effect on renewal
    Estimate the average effect of onboarding on the **probability of renewal** with a linear
    probability model and the adjustment set from Exercise 1. Store the coefficient.
    """)
    return


@app.cell
def _():
    # TODO: fit smf.ols(...) on `accounts` and store the onboarded coefficient
    ex3_effect = None
    return (ex3_effect,)


@app.cell(hide_code=True)
def _(ck, ex3_effect, has_truth, mo, truth):
    mo.vstack([
        ck.check.number(ex3_effect, truth["ate_renewed"] if has_truth else None, tol=0.025, label="Exercise 3:"),
        ck.check.hint("`smf.ols('renewed ~ onboarded + C(segment) + usage_pre', data=accounts).fit().params['onboarded']`"),
        ck.check.solution("""
    ex3_fit = smf.ols("renewed ~ onboarded + C(segment) + usage_pre", data=accounts).fit()
    ex3_effect = ex3_fit.params["onboarded"]
    """, notes="A linear probability model is crude for a binary outcome, and it still lands near the truth, "
               "because the adjustment set is right. Getting the set right matters more than the estimator."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · Break it on purpose
    Collider bias is easiest to believe once you have caused it. A colleague suggests adding
    `tickets` to the NRR model "to control for support load". Fit
    `nrr ~ onboarded + C(segment) + usage_pre + tickets` and store the onboarding coefficient.
    The DAG predicts it lands clearly **above** the true effect. Before you run it, say why.
    """)
    return


@app.cell
def _():
    # TODO: the onboarded coefficient from the model with tickets added
    ex4_effect_with_tickets = None
    return (ex4_effect_with_tickets,)


@app.cell(hide_code=True)
def _(ck, ex4_effect_with_tickets, has_truth, mo, truth):
    mo.vstack([
        ck.check.passed(None if ex4_effect_with_tickets is None else (ex4_effect_with_tickets > truth["ate_nrr"] + 1.0 if has_truth else True),
                        label="Exercise 4:",
                        ok="Adjusting for a collider inflated the estimate by more than a point, as the DAG predicted.",
                        fail="Expected an estimate more than a point above the truth. Check the formula."),
        ck.check.solution("""
    ex4_effect_with_tickets = smf.ols("nrr ~ onboarded + C(segment) + usage_pre + tickets", data=accounts).fit().params["onboarded"]
    """, notes="Among accounts with the same ticket count, the onboarded ones must have had less product pain, "
               "because onboarding explains some of their tickets. Less pain means higher NRR, and onboarding gets the credit. "
               "Filtering rows does the same thing: an analysis of 'escalated accounts', 'won deals' or "
               "'survey respondents' has conditioned on a variable. Ask what causes it."),
    ])
    return


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The VP of Customer Success has a chart", """
    She shows you that accounts filing more support tickets after onboarding renew less, and that
    onboarded accounts file more tickets. Her read: *"Onboarding creates friction. We should shorten it."*

    Write the half-page reply you would send. It should (1) say which rung her claim is on and which
    rung her chart is on, (2) redraw the relevant part of the DAG and name each junction on the path
    `onboarded → tickets ← product_pain → renewed`, (3) state the effect you would report and the
    adjustment set behind it, and (4) name one thing you cannot rule out with this data and what you
    would collect to rule it out.

    Work in new cells below. There is no single right answer; compare yours with the reference after.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **Rung.** "Onboarding creates friction, so shorten it" is a rung-2 claim about an intervention. The
    chart is two rung-1 associations.

    **DAG.** `onboarded → tickets` is causal and probably healthy: onboarded teams use more of the
    product and ask more questions. `product_pain → tickets` and `product_pain → renewed` make tickets a
    symptom of poor fit. So tickets predict churn because of `product_pain`, not because of onboarding.
    `tickets` is a collider on the path between onboarding and pain, and a descendant of the treatment, so
    it fails the backdoor criterion twice.

    **Effect.** Adjusting for `segment` and `usage_pre`, onboarding raises renewal by about 11 points
    (the naive gap is about 3). Onboarding helps, and the naive view understates it because CSMs
    target accounts that start weak.

    **What I cannot rule out.** That CSMs also pick accounts using something not in the warehouse, such
    as a gut read of the champion from the kickoff call. If that read predicts renewal directly, the
    backdoor set is incomplete. I would log the CSM's pre-assignment health score, or better, randomise
    onboarding among borderline accounts for one quarter. Module 12 shows how to quantify how strong
    such a hidden confounder would need to be to overturn the result.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - Dashboards answer rung 1. Decisions are rung 2. The gap is not a data-quality problem.
    - Draw the process, latent variables included, before choosing controls.
    - Forks: adjust. Chains: adjust only if you want the direct effect. Colliders: never, and
      remember that filtering rows is adjusting.
    - A valid adjustment set does not need every confounder, only every backdoor path blocked.

    **Make it yours.** Sketch the DAG for one live question at work (for example: does a POC raise
    win rate?). List three causes of the treatment that are not in your warehouse.

    **Next:** Module 2 rebuilds the Bayesian workflow on real NFL data, so that from Module 4 on
    every causal effect comes with a posterior.
    """)
    return


if __name__ == "__main__":
    app.run()

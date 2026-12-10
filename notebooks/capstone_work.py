import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Capstone A · A causal question from your own work")


@app.cell
def _():
    import warnings

    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd
    import pymc as pm
    import statsmodels.api as sm

    import coursekit as ck

    warnings.filterwarnings("ignore")
    return az, ck, mo, np, nx, pd, plt, pm, sm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Capstone A · A causal question from your own work

    **What this is:** a project notebook, not a lesson. You bring one real question from your
    company. The notebook supplies the five-step workflow, prompts, checklists, a working
    skeleton, and gates that tell you to stop when the question is not answerable with the data you have.
    **Time:** a day or two of real work, spread out. **You need:** Modules 1 to 12.

    How to use it:

    1. Run it once as shipped. Every cell runs on a simulated stand-in (the Northwind onboarding
       accounts), so you can see what a finished pass looks like.
    2. Work top to bottom. Answer the prompts in the text boxes, then replace the stand-in pieces:
       the question, the DAG, the column mapping, then the data.
    3. Do not touch your real outcome column until the simulate-first cell in Step 3 shows that
       your estimator recovers a known effect on data shaped like your DAG.

    The skeleton implements one design, backdoor adjustment with a Bayesian outcome model,
    because it is the most common starting point. If triage sends you to another design, keep
    Steps 1 to 3 and 5 here and take the estimator from the module named in the table.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("capstone_work")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Triage: what kind of question do you have?

    Find the row closest to your question. The design column says what assumption will carry the
    weight. If nothing in your situation supplies that assumption, pick another question.

    | Typical question | Rung | Design that usually fits | What must be true | Revisit |
    |---|---|---|---|---|
    | Which accounts are likely to churn next quarter? | 1 | Predictive model. No causal claim | Nothing causal | Module 2 |
    | Does onboarding / a QBR / an executive sponsor raise renewal? | 2 | Backdoor adjustment | You measure what drives who gets it | 3, 4, 12 |
    | Did the price change in one region reduce new logos? | 2 | Difference-in-differences | Regions would have moved in parallel | 7 |
    | Did the launch in one market lift pipeline? (one treated unit) | 2 | Synthetic control | Other markets can reproduce its history | 7 |
    | Does a discount increase win rate? (reps choose who gets one) | 2 | Instrumental variable, e.g. rep leniency | The instrument moves discounts and nothing else | 8 |
    | Does crossing a lead-score threshold (SDR follow-up) create pipeline? | 2 | Regression discontinuity | Leads just above and below are alike | 8 |
    | What did paid search contribute to pipeline last year? | 2 | Marketing mix model, calibrated with a geo test | Spend variation is not driven by demand | 10 |
    | Which accounts should get the expansion play? | 2 | CATE / uplift, then a policy | Backdoor (or an experiment) within segments | 9, 12 |
    | Should we roll the new trial length out to everyone? | 2 | Run the experiment | You can randomise | 5, 12 |
    | Would this churned account have renewed with a CSM? | 3 | Structural causal model | You believe the functional form | 11 |
    | How much of the Q3 miss was due to the pricing change? | 3 | Attribution with an SCM | Same, and it is rarely worth it | 11 |

    Two warnings. A rung-1 question does not need this notebook: build the classifier. And a
    rung-3 question about a single account is usually a rung-2 question about a policy in
    disguise. Ask which decision the answer feeds.
    """)
    return


@app.cell
def _(mo):
    q_question = mo.ui.text_area(label="The question, in the stakeholder's words", rows=2, full_width=True,
                                 value="Does the guided onboarding program increase net revenue retention? Should we fund it for more accounts?")
    q_decision = mo.ui.text_area(label="The decision it feeds, who makes it, and when", rows=2, full_width=True,
                                 value="FY headcount for Customer Success. The CFO and VP CS decide in the annual planning cycle.")
    q_rung = mo.ui.dropdown(["1 · Association", "2 · Intervention", "3 · Counterfactual"], value="2 · Intervention", label="Rung")
    q_design = mo.ui.dropdown(["Backdoor adjustment", "Difference-in-differences", "Synthetic control", "Instrumental variable",
                               "Regression discontinuity", "Marketing mix model", "Experiment", "Structural causal model"],
                              value="Backdoor adjustment", label="Design")
    mo.vstack([q_question, q_decision, mo.hstack([q_rung, q_design], justify="start", gap=2)])
    return q_decision, q_design, q_question, q_rung


@app.cell
def _(mo, q_design, q_rung):
    def triage_gate():
        if q_rung.value.startswith("1"):
            return mo.callout(mo.md("**Stop.** A rung-1 question needs a predictive model, not this workflow. If someone "
                                    "will *act* on the prediction, the real question is rung 2: what happens if we act?"), kind="warn")
        if q_design.value != "Backdoor adjustment":
            return mo.callout(mo.md(f"**Design: {q_design.value}.** Use Steps 1 to 3 and 5 here. Replace the estimator in "
                                    "Step 4 with the one from the module in the triage table. The simulate-first rule still applies."), kind="info")
        return mo.callout(mo.md("**Design: backdoor adjustment.** The skeleton below runs as is."), kind="success")

    triage_gate()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 0 · Data hook

    Leave `DATA_PATH = None` until Step 3 says you may load real data. Then point it at a CSV or
    Parquet extract with **one row per unit** (account, opportunity, lead, user) and fill in
    `COLUMNS`. Requirements for the extract:

    - the treatment is binary (0/1) and the outcome is numeric or 0/1;
    - every confounder is measured **before** the treatment decision;
    - you know, for every column, whether it was recorded before or after treatment.

    Columns listed under `post_treatment` are never adjusted for. They are kept so the notebook
    can warn you if one slips into the adjustment set.
    """)
    return


@app.cell
def _():
    DATA_PATH = None   # e.g. "/path/to/my_extract.parquet"

    COLUMNS = {
        "unit": "account_id",
        "treatment": "onboarded",                 # 0/1
        "outcome": "nrr",                         # numeric or 0/1
        "confounders": ["segment", "usage_pre"],  # measured BEFORE treatment; your adjustment set
        "post_treatment": ["adopted", "tickets"], # mediators and other consequences: never adjust
        "negative_control_outcome": None,         # e.g. last year's value of the outcome, or None
    }
    return COLUMNS, DATA_PATH


@app.cell
def _(COLUMNS, DATA_PATH, ck, mo, pd):
    def load_extract(path, columns):
        if path is None:
            frame, answer_key = ck.saas.load_accounts()
        else:
            frame = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
            answer_key = None
        needed = [columns["unit"], columns["treatment"], columns["outcome"], *columns["confounders"]]
        if columns["negative_control_outcome"]:
            needed.append(columns["negative_control_outcome"])
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            raise ValueError(f"Your extract is missing columns {missing}. Fix the COLUMNS mapping or the extract.")
        if set(pd.unique(frame[columns["treatment"]].dropna())) - {0, 1}:
            raise ValueError("The treatment column must be 0/1. Binarise it deliberately and say how in Step 1.")
        return frame.dropna(subset=needed).reset_index(drop=True), answer_key

    raw, stand_in_truth = load_extract(DATA_PATH, COLUMNS)
    using_stand_in = DATA_PATH is None
    TREATMENT, OUTCOME = COLUMNS["treatment"], COLUMNS["outcome"]
    mo.vstack([
        mo.md("Using the **simulated stand-in** (Northwind onboarding accounts). The true effect is known and shown at the end of Step 4."
              if using_stand_in else f"Using **your data**: `{DATA_PATH}`, {len(raw):,} rows after dropping incomplete ones."),
        raw.head(5),
    ])
    return OUTCOME, TREATMENT, raw, stand_in_truth, using_stand_in


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1 · Query

    Write the question as an estimand before looking at outcomes. "Does X help?" is not one.
    An estimand names a population, two treatment regimes, an outcome, and a time window.

    > Stand-in example: *Among accounts active at the start of the contract year, the average
    > difference in 12-month NRR if every account received guided onboarding versus if none did:*
    > $E[\text{NRR}_{O=1} - \text{NRR}_{O=0}]$.
    """)
    return


@app.cell
def _(mo):
    s1_population = mo.ui.text_area(label="Population (who, and as of when)", rows=2, full_width=True)
    s1_treatment = mo.ui.text_area(label="Treatment: what exactly is 'treated' and 'not treated'? If you binarised something, where is the cut and why?", rows=2, full_width=True)
    s1_outcome = mo.ui.text_area(label="Outcome and window (measured how long after treatment?)", rows=2, full_width=True)
    s1_estimand = mo.ui.text_area(label="Estimand in notation: ATE, ATT, or CATE for which groups?", rows=2, full_width=True)
    s1_smallest = mo.ui.text_area(label="The smallest effect that would change the decision (in outcome units)", rows=1, full_width=True)
    s1_checks = mo.ui.array([
        mo.ui.checkbox(label="The treatment is something we could actually set for a unit"),
        mo.ui.checkbox(label="The outcome is measured after the treatment for every unit, over the same window"),
        mo.ui.checkbox(label="I chose ATE vs ATT on purpose (ATT if the decision is about units like those already treated)"),
        mo.ui.checkbox(label="I wrote down the decision threshold before seeing any estimate"),
    ])
    mo.vstack([s1_population, s1_treatment, s1_outcome, s1_estimand, s1_smallest, mo.md("**Checklist**"), s1_checks])
    return s1_checks, s1_estimand, s1_smallest


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2 · Model: the DAG interview

    The DAG describes how the data came to be, including causes you have no column for. The
    fastest way to find those is to interview the people who assign the treatment. Answer in
    the boxes, then turn each answer into nodes and arrows in `MY_DAG`.
    """)
    return


@app.cell
def _(mo):
    s2_who = mo.ui.text_area(label="1. Who decides which units get the treatment? Walk through one real decision.", rows=2, full_width=True)
    s2_unseen = mo.ui.text_area(label="2. What do those decision-makers see that the warehouse does not? (call notes, gut feel about the champion, Slack, a competitor in the deal)", rows=3, full_width=True)
    s2_outcome = mo.ui.text_area(label="3. What are the three strongest drivers of the outcome, whether or not you have data on them?", rows=2, full_width=True)
    s2_both = mo.ui.text_area(label="4. Which items from 2 and 3 are the same thing, or share a cause? These are your confounders.", rows=2, full_width=True)
    s2_how = mo.ui.text_area(label="5. How does the treatment work? Name the mediators. They stay out of the adjustment set.", rows=2, full_width=True)
    s2_select = mo.ui.text_area(label="6. How did rows get into this extract? Any filter that depends on the outcome or on the treatment? (won deals only, active accounts only, survey respondents)", rows=2, full_width=True)
    s2_timing = mo.ui.text_area(label="7. For each column: recorded before or after the treatment decision?", rows=2, full_width=True)
    mo.vstack([s2_who, s2_unseen, s2_outcome, s2_both, s2_how, s2_select, s2_timing])
    return (s2_unseen,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now encode it. Replace the stand-in edges with yours. Use the column names from your
    extract for observed nodes and any name you like for latent ones. Rules:

    - every answer to question 2 is a node, latent if it is not a column;
    - if you hesitate over an arrow, draw it: a missing arrow is the strong assumption;
    - selection (question 6) is a node too, with arrows into it from whatever drives inclusion.
    """)
    return


@app.cell
def _(COLUMNS, OUTCOME, TREATMENT, ck):
    # Stand-in: the onboarding DAG from Module 1 with NRR as the outcome.
    MY_DAG = [
        ("segment", "usage_pre"), ("segment", "onboarded"), ("segment", "nrr"),
        ("champion", "usage_pre"), ("champion", "nrr"),
        ("usage_pre", "onboarded"), ("usage_pre", "adopted"), ("usage_pre", "nrr"),
        ("onboarded", "adopted"), ("onboarded", "tickets"), ("onboarded", "nrr"), ("adopted", "nrr"),
        ("product_pain", "tickets"), ("product_pain", "nrr"),
    ]
    MY_LATENT = ["champion", "product_pain"]
    ADJUSTMENT_SET = list(COLUMNS["confounders"])

    ck.dags.draw(MY_DAG, latent=MY_LATENT, treatment=TREATMENT, outcome=OUTCOME, adjusted=ADJUSTMENT_SET, figsize=(9, 4.6))
    return ADJUSTMENT_SET, MY_DAG, MY_LATENT


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3 · Identify

    Identification is a property of the DAG and the list of observed columns. No outcome data is
    involved. The cell below checks the backdoor criterion for your adjustment set, lists the
    backdoor paths, and looks for the three usual mistakes.

    **This is a gate.** If it is red, do not estimate. More rows will not help. Your options are:
    measure the missing confounder (or a proxy with known reliability, Module 12), find a different
    design (an instrument, a discontinuity, a policy change over time), run an experiment, or
    report that the question cannot be answered with these data. Do not delete arrows to make it green.
    """)
    return


@app.cell
def _(ADJUSTMENT_SET, COLUMNS, MY_DAG, MY_LATENT, OUTCOME, TREATMENT, ck, mo, nx, raw):
    def identification_report():
        graph = ck.dags.graph(MY_DAG)
        problems = []
        for node in (TREATMENT, OUTCOME):
            if node not in graph:
                problems.append(f"`{node}` is not a node in MY_DAG.")
        if problems:
            return False, problems, []
        unobserved = [c for c in ADJUSTMENT_SET if c in MY_LATENT or c not in raw.columns]
        if unobserved:
            problems.append(f"The adjustment set contains variables you do not observe: {unobserved}.")
        downstream = sorted(set(ADJUSTMENT_SET) & nx.descendants(graph, TREATMENT))
        if downstream:
            problems.append(f"The adjustment set contains consequences of the treatment: {downstream}.")
        listed_post = sorted(set(ADJUSTMENT_SET) & set(COLUMNS["post_treatment"]))
        if listed_post:
            problems.append(f"You listed {listed_post} as post-treatment and also adjust for them.")
        not_in_graph = [c for c in ADJUSTMENT_SET if c not in graph]
        if not_in_graph:
            problems.append(f"These adjustment variables are not in MY_DAG: {not_in_graph}. Every column you adjust for needs a place in the graph.")
        in_graph = [c for c in ADJUSTMENT_SET if c in graph]
        if not ck.dags.is_valid_backdoor_set(MY_DAG, TREATMENT, OUTCOME, in_graph):
            problems.append("The adjustment set does not block every backdoor path.")
        paths = [" — ".join(p) for p in ck.dags.backdoor_paths(MY_DAG, TREATMENT, OUTCOME)]
        return not problems, problems, paths

    identified, id_problems, id_paths = identification_report()
    mo.vstack([
        mo.callout(mo.md(f"**Identified by backdoor adjustment for {ADJUSTMENT_SET}**, given your DAG. The estimate will be exactly as "
                         "credible as the claim that no arrow is missing into the treatment.")
                   if identified else
                   mo.md("**STOP: not identified.**\n\n" + "\n".join(f"- {p}" for p in id_problems)),
                   kind="success" if identified else "danger"),
        mo.accordion({f"Backdoor paths in your DAG ({len(id_paths)})": mo.md("\n".join(f"- {p}" for p in id_paths) or "None.")}),
    ])
    return (identified,)


@app.cell
def _(mo):
    s3_weakest = mo.ui.text_area(label="The weakest link: which single missing arrow or latent variable would most damage this argument? Who could tell you whether it exists?", rows=3, full_width=True)
    s3_checks = mo.ui.array([
        mo.ui.checkbox(label="Every item from interview question 2 is a node in the DAG"),
        mo.ui.checkbox(label="No adjustment variable is recorded after the treatment decision"),
        mo.ui.checkbox(label="I did not filter rows on anything caused by the treatment or the outcome"),
        mo.ui.checkbox(label="A domain expert has seen the DAG and tried to add arrows"),
        mo.ui.checkbox(label="I can say in one sentence what would have to be true for the estimate to be wrong"),
    ])
    mo.vstack([s3_weakest, mo.md("**Checklist**"), s3_checks])
    return s3_checks, s3_weakest


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 3b · Simulate first

    Before the real outcome is used, prove the estimator on data where you know the answer. The
    cell below builds synthetic data **with your DAG's structure**: every node is a noisy linear
    function of its parents, the treatment is binary, and the effect of treatment on outcome is
    known. Then it runs the same Bayesian estimator you will use in Step 4, twice:

    - with your adjustment set, which should recover the truth if Step 3 is green;
    - with no adjustment, to show how large the confounding in such a world is.

    If the first one misses, the bug is in the estimator or the adjustment set, and you have
    found it without spending any credibility. Set `SIM_N` to your real sample size so the
    interval width is also a preview of your power.
    """)
    return


@app.cell
def _(ck, np, nx, pd):
    def simulate_from_dag(edges, treatment, outcome, n=3000, direct_effect=0.5, seed=0):
        """Linear-Gaussian data with the DAG's structure and a binary treatment.
        Returns (DataFrame including latent nodes, true ATE computed from both potential outcomes)."""
        graph = ck.dags.graph(edges)
        rng = np.random.default_rng(seed)
        order = list(nx.topological_sort(graph))
        coef = {(a, b): rng.choice([-1, 1]) * rng.uniform(0.4, 0.9) for a, b in graph.edges}
        coef[(treatment, outcome)] = direct_effect
        noise = {node: rng.normal(size=n) for node in order}
        uniform_t = rng.uniform(size=n)

        def run(force_treatment=None):
            values = {}
            for node in order:
                linear = sum(coef[(parent, node)] * values[parent] for parent in graph.predecessors(node))
                if node == treatment:
                    assigned = (uniform_t < 1 / (1 + np.exp(-linear))).astype(float)
                    values[node] = assigned if force_treatment is None else np.full(n, float(force_treatment))
                else:
                    values[node] = linear + noise[node]
            return values

        observed = pd.DataFrame(run())
        true_ate = float((run(1)[outcome] - run(0)[outcome]).mean())
        return observed, true_ate

    return (simulate_from_dag,)


@app.cell
def _(ck, np, pd, pm):
    def design_matrix(frame, covariates):
        """Dummy-code categoricals, standardise numeric columns. Returns a float DataFrame."""
        if not covariates:
            return pd.DataFrame(index=frame.index)
        dummies = pd.get_dummies(frame[list(covariates)], drop_first=True, dtype=float)
        for col in dummies.columns:
            if dummies[col].nunique() > 2:
                dummies[col] = (dummies[col] - dummies[col].mean()) / dummies[col].std()
        return dummies

    def fit_backdoor_model(frame, treatment, outcome, covariates, seed=0):
        """Bayesian outcome regression for a backdoor estimand. Normal likelihood for a numeric
        outcome, Bernoulli-logit for a 0/1 outcome. Returns a dict with the model, idata, the
        prior predictive, posterior ATE draws (g-computation) and the diagnostics callout."""
        x = design_matrix(frame, covariates)
        t = frame[treatment].to_numpy(dtype=float)
        y = frame[outcome].to_numpy(dtype=float)
        binary = set(np.unique(y)) <= {0.0, 1.0}
        y_center, y_scale = (0.0, 1.0) if binary else (float(y.mean()), float(y.std()))
        with pm.Model(coords={"covariate": list(x.columns)}) as model:
            intercept = pm.Normal("intercept", 0, 1.5)
            tau = pm.Normal("tau", 0, 1)                      # in outcome SDs (or logits)
            linear = intercept + tau * t
            if x.shape[1]:
                coefs = pm.Normal("coefs", 0, 1, dims="covariate")
                linear = linear + pm.math.dot(x.to_numpy(), coefs)
            if binary:
                pm.Bernoulli("y", logit_p=linear, observed=y)
            else:
                sigma = pm.HalfNormal("sigma", 1)
                pm.Normal("y", linear, sigma, observed=(y - y_center) / y_scale)
            prior = pm.sample_prior_predictive(draws=300, random_seed=seed)
            idata = pm.sample(draws=1000, chains=4, random_seed=seed, progressbar=False)
            idata.update(pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False))
        post = idata["posterior"]
        tau_draws = post["tau"].values.ravel()
        if binary:   # g-computation: average predicted risk under T=1 minus under T=0
            keep = slice(None, None, 10)
            base = post["intercept"].values.ravel()[keep, None] + np.zeros((1, len(x)))
            if x.shape[1]:
                base = base + post["coefs"].values.reshape(-1, x.shape[1])[keep] @ x.to_numpy().T
            expit = lambda v: 1 / (1 + np.exp(-v))
            ate_draws = (expit(base + tau_draws[keep, None]) - expit(base)).mean(axis=1)
        else:
            ate_draws = tau_draws * y_scale
        return {"model": model, "idata": idata, "prior": prior, "ate": ate_draws, "binary": binary,
                "scale": (y_center, y_scale), "diagnostics": ck.check.diagnostics(idata)}

    def summarise_ate(draws):
        return float(draws.mean()), float(np.percentile(draws, 5)), float(np.percentile(draws, 95))

    return design_matrix, fit_backdoor_model, summarise_ate


@app.cell
def _(ADJUSTMENT_SET, MY_DAG, OUTCOME, TREATMENT, ck, fit_backdoor_model, mo, np, pd, simulate_from_dag, summarise_ate):
    SIM_N = 3000
    SIM_EFFECT = 0.5

    def simulate_first():
        sim, sim_truth = simulate_from_dag(MY_DAG, TREATMENT, OUTCOME, n=SIM_N, direct_effect=SIM_EFFECT, seed=1)
        sim_adjust = [c for c in ADJUSTMENT_SET if c in sim.columns]
        adjusted = fit_backdoor_model(sim, TREATMENT, OUTCOME, sim_adjust, seed=1)
        unadjusted = fit_backdoor_model(sim, TREATMENT, OUTCOME, [], seed=1)
        rows = []
        for label, fit in [(f"Adjusting for {sim_adjust}", adjusted), ("No adjustment", unadjusted)]:
            mean, lo, hi = summarise_ate(fit["ate"])
            wide_lo, wide_hi = np.percentile(fit["ate"], [0.5, 99.5])
            rows.append({"estimator": label, "ATE": mean, "5%": lo, "95%": hi, "0.5%": wide_lo, "99.5%": wide_hi,
                         "true ATE": sim_truth, "99% interval covers": bool(wide_lo <= sim_truth <= wide_hi)})
        return pd.DataFrame(rows).round(3), adjusted, sim_truth

    sim_table, sim_fit, sim_true_ate = simulate_first()
    sim_recovers = bool(sim_table.loc[0, "99% interval covers"])
    mo.vstack([
        sim_table,
        sim_fit["diagnostics"],
        ck.check.interval(sim_table.loc[0, "0.5%"], sim_table.loc[0, "99.5%"], sim_true_ate, label="Simulate-first gate (99% interval):"),
        mo.md("The true ATE is the total effect: the direct arrow plus every path through mediators in your DAG. "
              "That is what backdoor adjustment estimates. Change the `seed` and `SIM_N` and rerun a few times. "
              "A 90% interval should miss about one time in ten, not more. The gate uses the 99% interval so that it "
              "trips on bias and not on an unlucky draw."),
    ])
    return (sim_recovers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try before moving on:

    - Remove a confounder from `ADJUSTMENT_SET` and rerun. Step 3 turns red and the simulation shows the bias.
    - Add a mediator to the adjustment set. Same.
    - Add an arrow from a latent node into the treatment in `MY_DAG`. If the interview suggested it
      might exist, this is the world you may be living in. See how wrong the estimate gets, and
      take that number to Step 5.

    ## Step 4 · Estimate

    Only now does the real outcome enter. The workflow for the model: prior predictive check, fit,
    diagnostics, posterior predictive check, then the effect. Before any of that, one data check
    that belongs to identification: **overlap**. If some kinds of unit are always or never
    treated, the model answers for them by extrapolation.
    """)
    return


@app.cell
def _(ADJUSTMENT_SET, TREATMENT, design_matrix, mo, np, plt, raw, sm):
    def overlap_check():
        x = sm.add_constant(design_matrix(raw, ADJUSTMENT_SET))
        t = raw[TREATMENT].to_numpy()
        propensity = sm.Logit(t, x).fit(disp=0).predict(x).to_numpy()
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        bins = np.linspace(0, 1, 41)
        ax.hist(propensity[t == 1], bins=bins, alpha=0.6, color="#2f6fde", label="treated")
        ax.hist(propensity[t == 0], bins=bins, alpha=0.6, color="#d9822b", label="not treated")
        ax.set_xlabel("Estimated probability of treatment given the adjustment set")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        extreme = float(((propensity < 0.05) | (propensity > 0.95)).mean())
        return fig, extreme

    overlap_fig, overlap_extreme = overlap_check()
    mo.vstack([
        overlap_fig,
        mo.callout(mo.md(f"**Overlap:** {overlap_extreme:.1%} of units have a treatment probability below 5% or above 95%. "
                         + ("Fine." if overlap_extreme < 0.05 else
                            "That is a lot. Restrict the population to the region of overlap and restate the estimand in Step 1, or expect model-dependent answers.")),
                   kind="success" if overlap_extreme < 0.05 else "warn"),
    ])
    return


@app.cell
def _(mo):
    # Set to True only if you have read the red gate in Step 3 and want a number anyway,
    # to be reported as an association with an explicit sensitivity analysis.
    PROCEED_WITHOUT_IDENTIFICATION = False
    mo.md(f"`PROCEED_WITHOUT_IDENTIFICATION = {PROCEED_WITHOUT_IDENTIFICATION}`")
    return (PROCEED_WITHOUT_IDENTIFICATION,)


@app.cell
def _(ADJUSTMENT_SET, OUTCOME, PROCEED_WITHOUT_IDENTIFICATION, TREATMENT, fit_backdoor_model, identified, mo, raw, sim_recovers):
    mo.stop(not (identified or PROCEED_WITHOUT_IDENTIFICATION),
            mo.callout(mo.md("**Estimation is switched off** because Step 3 is red. Fix identification, or set "
                             "`PROCEED_WITHOUT_IDENTIFICATION = True` and report the result as an association."), kind="danger"))
    mo.stop(not sim_recovers and not PROCEED_WITHOUT_IDENTIFICATION,
            mo.callout(mo.md("**Estimation is switched off** because the estimator did not recover the known effect in Step 3b. "
                             "Rerun with other seeds; if it keeps missing, fix the estimator first."), kind="danger"))
    real_fit = fit_backdoor_model(raw, TREATMENT, OUTCOME, ADJUSTMENT_SET, seed=2)
    return (real_fit,)


@app.cell
def _(OUTCOME, TREATMENT, mo, np, plt, raw, real_fit):
    def workflow_plots(fit):
        y = raw[OUTCOME].to_numpy(dtype=float)
        t = raw[TREATMENT].to_numpy()
        center, scale = fit["scale"]
        to_raw = lambda v: v * scale + center
        prior_means = to_raw(fit["prior"]["prior_predictive"]["y"].values.reshape(-1, len(y))).mean(axis=1)
        post = to_raw(fit["idata"]["posterior_predictive"]["y"].values.reshape(-1, len(y))[::10])
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.8))
        axes[0].hist(prior_means, bins=40, color="#98a2b3")
        axes[0].axvline(y.mean(), color="#d92d20")
        axes[0].set_title("Prior predictive: mean outcome (red: observed)", fontsize=9, loc="left")
        for pos, flag in enumerate((0, 1)):
            sims = post[:, t == flag].mean(axis=1)
            axes[1].plot([pos, pos], np.percentile(sims, [2.5, 97.5]), color="#2f6fde", lw=6, alpha=0.5)
            axes[1].plot(pos, y[t == flag].mean(), "o", color="#101828")
        axes[1].set_xticks([0, 1], ["not treated", "treated"])
        axes[1].set_xlim(-0.6, 1.6)
        axes[1].set_title("Posterior predictive: group means (dots: observed)", fontsize=9, loc="left")
        fig.tight_layout()
        return fig

    mo.vstack([workflow_plots(real_fit), real_fit["diagnostics"]])
    return


@app.cell
def _(OUTCOME, TREATMENT, mo, raw, real_fit, stand_in_truth, summarise_ate, using_stand_in):
    ate_mean, ate_lo, ate_hi = summarise_ate(real_fit["ate"])
    naive_gap = float(raw.loc[raw[TREATMENT] == 1, OUTCOME].mean() - raw.loc[raw[TREATMENT] == 0, OUTCOME].mean())
    truth_key = {"nrr": "ate_nrr", "renewed": "ate_renewed"}.get(OUTCOME)
    mo.hstack([
        mo.stat(f"{naive_gap:+.3g}", label="Naive gap", caption="treated minus not treated"),
        mo.stat(f"{ate_mean:+.3g}", label="Posterior mean ATE", caption=f"90% interval [{ate_lo:.3g}, {ate_hi:.3g}]"),
        mo.stat(f"{stand_in_truth[truth_key]:+.3g}" if using_stand_in and truth_key else "unknown", label="Truth",
                caption="stand-in only" if using_stand_in else "real data has no answer key"),
    ], justify="start", gap=2)
    return ate_hi, ate_lo, ate_mean


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The skeleton model is additive: one effect for everyone. Improve it before you report:

    - Let the effect vary by the segments the decision can act on (Module 9), with partial pooling (Module 6).
    - Check functional form: add a spline or an interaction for the strongest confounder and see if the effect moves.
    - Cross-check with a second estimator that fails differently, such as propensity weighting (Module 4). Large
      disagreement means a modelling problem. Agreement says nothing about hidden confounding.

    ## Step 5 · Refute

    Try to break the result. The battery below uses fast least-squares versions of each check so
    it runs in seconds. Each row says what a pass looks like.
    """)
    return


@app.cell
def _(ADJUSTMENT_SET, COLUMNS, OUTCOME, TREATMENT, design_matrix, mo, np, pd, raw, sm):
    def ols_effect(frame, outcome, covariates, treatment_values=None, extra=None):
        x = design_matrix(frame, covariates)
        if extra is not None:
            x = x.assign(extra=extra)
        x = sm.add_constant(x.assign(treatment=frame[TREATMENT].to_numpy(dtype=float) if treatment_values is None else treatment_values))
        return sm.OLS(frame[outcome].to_numpy(dtype=float), x).fit()

    def refutation_battery(seed=0, repeats=50):
        rng = np.random.default_rng(seed)
        main = ols_effect(raw, OUTCOME, ADJUSTMENT_SET)
        est, se = main.params["treatment"], main.bse["treatment"]
        placebo = np.array([ols_effect(raw, OUTCOME, ADJUSTMENT_SET, treatment_values=rng.permutation(raw[TREATMENT].to_numpy(dtype=float))).params["treatment"]
                            for _ in range(repeats)])
        random_cause = np.array([ols_effect(raw, OUTCOME, ADJUSTMENT_SET, extra=rng.normal(size=len(raw))).params["treatment"] for _ in range(repeats)])
        subsets = np.array([ols_effect(raw.sample(frac=0.7, random_state=int(s)), OUTCOME, ADJUSTMENT_SET).params["treatment"] for s in rng.integers(0, 1e6, repeats)])
        rows = [
            ("Estimate (least squares)", f"{est:.3g} (s.e. {se:.2g})", "close to the Bayesian posterior mean", True),
            ("Placebo treatment (permuted)", f"{placebo.mean():.3g} (sd {placebo.std():.2g})", "about 0", abs(placebo.mean()) < 2 * placebo.std()),
            ("Random common cause", f"{random_cause.mean():.3g}", "unchanged", abs(random_cause.mean() - est) < se),
            ("70% subsamples", f"{subsets.mean():.3g} (sd {subsets.std():.2g})", "stable around the estimate", abs(subsets.mean() - est) < 2 * se),
        ]
        nco = COLUMNS["negative_control_outcome"]
        if nco:
            fit = ols_effect(raw, nco, ADJUSTMENT_SET)
            z = fit.params["treatment"] / fit.bse["treatment"]
            rows.append((f"Negative control outcome ({nco})", f"{fit.params['treatment']:.3g} (z = {z:.1f})", "about 0", abs(z) < 2))
        else:
            rows.append(("Negative control outcome", "not provided", "set COLUMNS['negative_control_outcome']: a pre-period outcome is the usual choice", None))
        # Sensitivity to a hidden confounder (Module 12): robustness value and a benchmark.
        f = abs(main.tvalues["treatment"]) / np.sqrt(main.df_resid)
        rv = 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)
        rows.append(("Robustness value", f"{rv:.1%}", "share of leftover variance a hidden confounder needs on both sides to zero the effect", None))
        bench = None
        for cov in ADJUSTMENT_SET:
            without = ols_effect(raw, OUTCOME, [c for c in ADJUSTMENT_SET if c != cov])
            shift = abs(without.params["treatment"] - est)
            if bench is None or shift > bench[1]:
                bench = (cov, shift)
        if bench:
            rows.append((f"Benchmark: dropping `{bench[0]}` (your strongest measured confounder)", f"moves the estimate by {bench[1]:.3g}",
                         "a hidden confounder of similar strength would move it about as much again", None))
        table = pd.DataFrame(rows, columns=["check", "result", "a pass looks like", "pass"])
        table["pass"] = table["pass"].map({True: "yes", False: "NO", None: "judge"})
        return table, est, bench

    refute_table, ols_estimate, benchmark_shift = refutation_battery()
    mo.vstack([refute_table, mo.md(r"""
    How to read it. The placebo, random-cause and subsample rows test the estimator and the code.
    They cannot detect a missing confounder. The negative control can, if the control shares the
    hidden causes of the real outcome. The last two rows do not pass or fail: they tell you how
    much hidden confounding it would take, and you must argue whether that much is plausible,
    using your answer to interview question 2.
    """)])
    return benchmark_shift, ols_estimate


@app.cell
def _(mo):
    s5_direction = mo.ui.text_area(label="If treatment assignment used something you did not measure, would that inflate or mask the effect? Argue from how assignment works.", rows=2, full_width=True)
    s5_plausible = mo.ui.text_area(label="Is a hidden confounder as strong as your benchmark plausible? What is it, concretely?", rows=2, full_width=True)
    s5_checks = mo.ui.array([
        mo.ui.checkbox(label="Placebo, random-cause and subsample checks pass"),
        mo.ui.checkbox(label="I ran at least one negative control that shares causes with the outcome"),
        mo.ui.checkbox(label="I stated a sensitivity prior or a benchmark, and a direction"),
        mo.ui.checkbox(label="I checked measurement of the treatment and the main confounder, and counted missing outcomes by arm"),
        mo.ui.checkbox(label="I know which result would have made me abandon the estimate"),
    ])
    mo.vstack([s5_direction, s5_plausible, mo.md("**Checklist**"), s5_checks])
    return s5_checks, s5_direction


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Decision memo

    One page, four parts, decision first (Module 12, section 7). Fill in the economics and the
    text boxes. The cell after them assembles a draft from your answers and the numbers above.
    The memo widens the interval by your benchmark shift, in both directions, as a simple stand-in
    for a sensitivity prior. Replace it with the Module 12 analysis for anything that matters.
    """)
    return


@app.cell
def _(mo):
    memo_value = mo.ui.number(value=650.0, label="Dollar value of one outcome unit, per unit treated (stand-in: 1 NRR point ≈ 1% of a $65K average contract)")
    memo_cost = mo.ui.number(value=3500.0, label="Cost of treating one unit ($)")
    memo_units = mo.ui.number(value=1000, label="Units the decision would treat")
    memo_alternatives = mo.ui.text_area(label="The actions on the table (include 'run an experiment first' and 'target a subset')", rows=2, full_width=True,
                                        value="Fund for all accounts; fund for SMB and Mid-Market only; pilot in Enterprise; do nothing.")
    memo_change = mo.ui.text_area(label="What would change the answer, and what would it cost to find out?", rows=2, full_width=True)
    mo.vstack([memo_value, memo_cost, memo_units, memo_alternatives, memo_change])
    return memo_alternatives, memo_change, memo_cost, memo_units, memo_value


@app.cell
def _(ADJUSTMENT_SET, ate_hi, ate_lo, ate_mean, benchmark_shift, memo_alternatives, memo_change, memo_cost, memo_units,
      memo_value, mo, np, q_decision, q_question, real_fit, s1_estimand, s2_unseen, s3_weakest, s5_direction):
    def decision_memo():
        widen = benchmark_shift[1] if benchmark_shift else 0.0
        rng = np.random.default_rng(0)
        draws = real_fit["ate"] + rng.uniform(-widen, widen, size=len(real_fit["ate"]))
        net = (draws * memo_value.value - memo_cost.value) * memo_units.value
        money = lambda v: f"{'-' if v < 0 else ''}\\${abs(v):,.0f}"
        blank = lambda text, prompt: text.strip() if text.strip() else f"*[{prompt}]*"
        action = "Fund it" if net.mean() > 0 else "Do not fund it"
        return mo.callout(mo.md(f"""
    ### Draft memo

    **Question.** {blank(q_question.value, 'the question')} *Decision:* {blank(q_decision.value, 'the decision it feeds')}

    **Decision.** {action} for the {memo_units.value:,.0f} units in scope. Expected net value {money(net.mean())}
    (90% range {money(np.percentile(net, 5))} to {money(np.percentile(net, 95))}; probability the net is positive {(net > 0).mean():.0%}).
    Alternatives considered: {blank(memo_alternatives.value, 'list the actions')}

    **Estimand.** {blank(s1_estimand.value, 'the estimand from Step 1, in words an executive can read')}
    Estimated effect: **{ate_mean:.3g}** (90% interval {ate_lo:.3g} to {ate_hi:.3g}) assuming no hidden confounding.

    **Assumptions.** Observational data, adjusted for {', '.join(ADJUSTMENT_SET)}. The estimate is right if nothing else drives both
    who is treated and the outcome. What decision-makers see that we do not: {blank(s2_unseen.value, 'interview question 2')}
    The weakest link: {blank(s3_weakest.value, 'Step 3')} Likely direction of any hidden bias: {blank(s5_direction.value, 'Step 5')}
    The dollar range above allows for a hidden factor as strong as {('`' + benchmark_shift[0] + '`') if benchmark_shift else 'the strongest measured confounder'}.

    **What would change the answer.** {blank(memo_change.value, 'the facts or data that would flip the decision, and their cost')}
    """), kind="neutral")

    decision_memo()
    return


@app.cell
def _(mo, s1_checks, s3_checks, s5_checks):
    def progress():
        done = sum(sum(group.value) for group in (s1_checks, s3_checks, s5_checks))
        total = sum(len(group.value) for group in (s1_checks, s3_checks, s5_checks))
        return mo.stat(f"{done} / {total}", label="Checklist items ticked", caption="Query, Identify and Refute checklists")

    mo.vstack([
        mo.md(r"""
    ## Before you send it

    - Reread the triage table. Is the design still the right one, now that you know the assignment process?
    - Hand the DAG and the memo to someone who knows the business and ask them to break it.
    - If the decision is large and the answer rests on an untestable assumption, price the experiment
      (Module 12, expected value of sample information) and put that number in the memo.
    - Keep this notebook. The DAG and the simulate-first cell are the documentation of the analysis.

    **Next:** `capstone_sports.py` runs the same workflow on real NFL data, where there is no
    stakeholder to interview and the film does the job of the warehouse.
    """),
        progress(),
    ])
    return


if __name__ == "__main__":
    app.run()

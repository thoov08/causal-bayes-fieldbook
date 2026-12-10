import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="03 · Identification")


@app.cell
def _():
    import warnings
    from itertools import combinations

    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from scipy import stats

    import coursekit as ck
    from coursekit.scenarios import m03_sales_poc as poc

    warnings.filterwarnings("ignore")
    return ck, combinations, mo, np, nx, pd, plt, poc, sm, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Module 3 · Identification: can this question be answered at all?

    **Case:** does running a proof of concept (POC) raise Northwind's win rate? The opportunity
    data is simulated, so the true effect is known. The accounts from Module 1 return as a second
    example. **Time:** about 2 hours. **You need:** Module 1 (junctions, the backdoor idea).

    By the end you can:

    1. Run a causal analysis as five steps and treat identification as a step with its own output.
    2. Use d-separation to list open paths and to derive what a DAG claims about data.
    3. Apply the backdoor criterion, choose among several valid adjustment sets, and name the
       controls that break an analysis (mediator, collider, descendant of the outcome, M-bias, instrument).
    4. Test a DAG against data through its implied conditional independencies, and say what a
       pass does and does not show.
    5. Read DoWhy's `identify_effect` output, and act correctly when the answer is "not identified".

    The habit this module builds: **decide whether the question can be answered before you
    estimate anything.** An unidentified estimate does not get better with more rows.
    """)
    return


@app.cell(hide_code=True)
def _(ck):
    ck.video.player("m03")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Five steps, and the one people skip

    | Step | You produce | Kind of work |
    |---|---|---|
    | 1 · Query | A precise target, e.g. $E[W_{\text{poc}=1} - W_{\text{poc}=0}]$, and its rung | Framing |
    | 2 · Model | A DAG of the process, latent variables included | Domain knowledge |
    | 3 · **Identify** | An **estimand**: a formula in observed quantities only, or the verdict "none exists" | Graph logic, no data |
    | 4 · Estimate | A number with uncertainty | Statistics |
    | 5 · Refute | Evidence about how fragile the number is | Stress testing |

    Step 3 uses the DAG and the list of columns you have. It does not use the rows. Its output is
    a formula such as $\sum_z \big(E[W \mid \text{poc}=1, z] - E[W \mid \text{poc}=0, z]\big) P(z)$,
    or a refusal.

    All the causal reasoning lives in step 3. All the bias-variance trade-offs live in step 4.
    Keeping them apart lets you say exactly which assumptions a number depends on. It also tells you
    when to stop: if step 3 fails, steps 4 and 5 have nothing to work on.
    """)
    return


@app.cell
def _(mo):
    # Bring your own data. DATA_PATH: opportunities shaped like poc.POC_SCHEMA (an `urgency` column
    # is optional). ACCOUNTS_PATH: accounts shaped like ck.saas.ACCOUNT_SCHEMA.
    # Leave both as None to use the simulated data and the answer key.
    DATA_PATH = None
    ACCOUNTS_PATH = None
    mo.md("`DATA_PATH = None` → using simulated opportunities with a known answer key."
          if DATA_PATH is None else f"Using your opportunities: `{DATA_PATH}`")
    return ACCOUNTS_PATH, DATA_PATH


@app.cell
def _(ACCOUNTS_PATH, DATA_PATH, ck, poc):
    opps, poc_truth = poc.load(DATA_PATH)
    # The same opportunities in a world where reps scored buyer urgency on the discovery call.
    opps_logged = poc.load(DATA_PATH, log_urgency=True)[0]
    accounts, account_truth = ck.saas.load_accounts(ACCOUNTS_PATH)
    has_truth = poc_truth is not None
    has_urgency = "urgency" in opps_logged.columns
    true_ate = poc_truth["ate_won"] if has_truth else None
    opps.head(8)
    return accounts, has_truth, has_urgency, opps, opps_logged, poc_truth, true_ate


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The case: query and model

    **Query (step 1).** The CRO asks: "If we ran a POC on every qualified opportunity, how much
    would win rate rise?" That is rung 2: $E[W_{\text{poc}=1} - W_{\text{poc}=0}]$, the average
    treatment effect (ATE) on `won`.

    **Model (step 2).** How does an opportunity get a POC, and how does it get won?

    | Variable | Role in the process | In the warehouse? |
    |---|---|---|
    | `segment`, `deal_size` | Reps push POCs on bigger deals. Bigger deals are harder to win. | yes |
    | `urgency` | How badly the buyer needs to buy this quarter. Urgent buyers ask for a POC and also close. | **no** |
    | `intent_score` | Third-party intent signal. A noisy readout of urgency. Causes nothing. | yes |
    | `se_capacity` | Sales-engineer hours free in the region that quarter. Affects whether a POC happens, nothing else. | yes |
    | `incumbent` | A competitor is already installed. Hurts the win, unrelated to the POC decision. | yes |
    | `tech_validated` | Buyer's platform team signed off. The main way a POC helps. | yes |
    | `late_stage` | The opportunity reached procurement. A deal must get here to be won. | yes |

    `urgency` is dashed: it is a real cause with no column.
    """)
    return


@app.cell
def _(ck, poc):
    ck.dags.draw(poc.POC_DAG, latent=poc.POC_LATENT, treatment="poc", outcome="won",
                 pos=poc.POC_POS, figsize=(9.5, 5))
    return


@app.cell
def _(ck, combinations, np, nx, pd, sm, stats):
    def design_matrix(data, adjust):
        """Numeric design for an adjustment set: intercept, segment dummies, log deal size."""
        cols = [np.ones(len(data))]
        for name in adjust:
            if name == "segment":
                codes = data["segment"].cat.codes.to_numpy()
                cols += [(codes == 1).astype(float), (codes == 2).astype(float)]
            elif name == "deal_size":
                cols.append(np.log(data["deal_size"].to_numpy(float)))
            else:
                cols.append(data[name].to_numpy(float))
        return np.column_stack(cols)

    def adjusted_effect(data, adjust=(), treatment="poc", outcome="won"):
        """Average effect of a binary treatment on a binary outcome, adjusting for `adjust`.

        Fits a logistic regression, predicts every row with the treatment set to 1 and to 0, and
        averages the difference (standardisation; Module 4 does this properly). Returns
        (estimate, delta-method standard error). Whether the number is causal depends on
        `adjust`, not on this code.
        """
        z = design_matrix(data, adjust)
        x = np.column_stack([data[treatment].to_numpy(float), z])
        fit = sm.Logit(data[outcome].to_numpy(float), x).fit(disp=0)
        beta = np.asarray(fit.params)
        p1 = 1.0 / (1.0 + np.exp(-(beta[0] + z @ beta[1:])))
        p0 = 1.0 / (1.0 + np.exp(-(z @ beta[1:])))
        w1, w0 = p1 * (1 - p1), p0 * (1 - p0)
        grad = np.concatenate([[w1.mean()], ((w1 - w0)[:, None] * z).mean(axis=0)])
        return float((p1 - p0).mean()), float(np.sqrt(grad @ np.asarray(fit.cov_params()) @ grad))

    def path_table(edges, treatment, outcome, adjust=()):
        """Every path between treatment and outcome, and whether conditioning on `adjust` leaves it open."""
        g = ck.dags.graph(edges)
        adjust = set(adjust)
        rows = []
        for path in nx.all_simple_paths(g.to_undirected(), treatment, outcome):
            arrows = ["→" if g.has_edge(a, b) else "←" for a, b in zip(path, path[1:])]
            causal = all(a == "→" for a in arrows)
            blockers = []
            for left, mid, right in zip(path, path[1:], path[2:]):
                is_collider = g.has_edge(left, mid) and g.has_edge(right, mid)
                if is_collider and not (({mid} | nx.descendants(g, mid)) & adjust):
                    blockers.append(f"collider {mid} left alone")
                if not is_collider and mid in adjust:
                    blockers.append(f"{mid} held fixed")
            text = path[0] + "".join(f" {arrow} {node}" for arrow, node in zip(arrows, path[1:]))
            rows.append({
                "path": text,
                "kind": "causal" if causal else ("backdoor" if arrows[0] == "←" else "non-causal"),
                "status": "open" if not blockers else "blocked",
                "why": "; ".join(blockers),
            })
        return pd.DataFrame(rows).sort_values(["kind", "status"]).reset_index(drop=True)

    def numeric_frame(data):
        """Columns as numbers for correlation-based tests: segment as 0/1/2, deal size logged."""
        out = data.drop(columns=[c for c in ("opp_id", "account_id") if c in data.columns]).copy()
        out["segment"] = out["segment"].cat.codes.astype(float)
        if "deal_size" in out.columns:
            out["deal_size"] = np.log(out["deal_size"])
        return out

    def partial_corr(data, x, y, given=()):
        """Partial correlation of x and y given a set, with a Fisher-z p-value. `data` from numeric_frame."""
        cols = [np.ones(len(data))]
        for name in given:
            if name == "segment":
                cols += [(data["segment"] == 1).to_numpy(float), (data["segment"] == 2).to_numpy(float)]
            else:
                cols.append(data[name].to_numpy(float))
        z = np.column_stack(cols)
        xv, yv = data[x].to_numpy(float), data[y].to_numpy(float)
        rx = xv - z @ np.linalg.lstsq(z, xv, rcond=None)[0]
        ry = yv - z @ np.linalg.lstsq(z, yv, rcond=None)[0]
        r = float(np.corrcoef(rx, ry)[0, 1])
        z_stat = np.arctanh(r) * np.sqrt(len(data) - (z.shape[1] - 1) - 3)
        return r, float(2 * stats.norm.sf(abs(z_stat)))

    def implied_independencies(edges, observed, max_given=3):
        """Conditional independencies among observed columns that the DAG implies (minimal sets only)."""
        g = ck.dags.graph(edges)
        out = []
        for x, y in combinations(observed, 2):
            if g.has_edge(x, y) or g.has_edge(y, x):
                continue
            others = [v for v in observed if v not in (x, y)]
            found = []
            for size in range(max_given + 1):
                for given in combinations(others, size):
                    if any(set(f) <= set(given) for f in found):
                        continue
                    if nx.is_d_separator(g, {x}, {y}, set(given)):
                        found.append(given)
                        out.append((x, y, given))
        return out

    def test_dag(edges, data, alpha=0.01, max_given=3):
        """Test every implied independence of a DAG on data. One row per test."""
        observed = [c for c in data.columns if c in ck.dags.graph(edges).nodes]
        rows = []
        for x, y, given in implied_independencies(edges, observed, max_given):
            r, p = partial_corr(data, x, y, given)
            rows.append({"claim": f"{x} ⊥ {y}" + (f" | {', '.join(given)}" if given else ""),
                         "partial_corr": r, "p_value": p, "fails": p < alpha})
        return pd.DataFrame(rows)

    return (
        adjusted_effect,
        implied_independencies,
        numeric_frame,
        partial_corr,
        path_table,
        test_dag,
    )


@app.cell
def _(adjusted_effect, has_truth, mo, opps, true_ate):
    naive_gap = opps.loc[opps.poc == 1, "won"].mean() - opps.loc[opps.poc == 0, "won"].mean()
    warehouse_est, warehouse_se = adjusted_effect(opps, ["segment", "deal_size"])
    mo.hstack([
        mo.stat(f"{naive_gap:+.1%}", label="Win-rate gap, POC minus no POC", caption="The dashboard"),
        mo.stat(f"{warehouse_est:+.1%}", label="Adjusted for segment and deal size",
                caption=f"Standard error {warehouse_se:.1%}"),
        mo.stat(f"{true_ate:+.1%}" if has_truth else "unknown", label="True effect of a POC on win rate",
                caption="Known only because the data is simulated"),
    ], justify="start", gap=2)
    return naive_gap, warehouse_est, warehouse_se


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The dashboard overstates the effect, and adjusting for the two obvious columns does not fix
    it. The rest of the module explains why no choice of warehouse columns can, what the DAG
    lets you conclude anyway, and what to ask for.

    ## 3. d-separation as a working tool

    A **path** is any route between two nodes, ignoring arrow direction. A path carries
    association unless something blocks it. Given a conditioning set $Z$:

    | Junction on the path | Open when | Blocked when |
    |---|---|---|
    | Chain $A \to M \to B$ | $M \notin Z$ | $M \in Z$ |
    | Fork $A \leftarrow M \to B$ | $M \notin Z$ | $M \in Z$ |
    | Collider $A \to M \leftarrow B$ | $M \in Z$, or a **descendant** of $M$ is in $Z$ | otherwise |

    A path is open if every junction on it is open. Two variables are **d-separated** by $Z$ when
    every path between them is blocked, and then the DAG says they are independent given $Z$.

    You will use this in two directions. Forward: which paths between treatment and outcome
    are open under a given analysis? Backward: which independencies does my DAG promise, so
    that I can check them against data (section 9)?

    ### Try it: the path inspector

    Pick an adjustment set and see every path between `poc` and `won`. You want all causal
    paths open and everything else blocked. The switches change the world or the analysis:
    log urgency, delete an arrow, or restrict the analysis to late-stage deals (which is
    conditioning on `late_stage`).
    """)
    return


@app.cell
def _(mo):
    editor_adjust = mo.ui.multiselect(
        options=["segment", "deal_size", "urgency", "intent_score", "se_capacity", "incumbent",
                 "tech_validated", "late_stage"],
        value=["segment", "deal_size"], label="Adjust for")
    editor_logged = mo.ui.checkbox(label="Reps logged urgency (it becomes a column)")
    editor_arrow = mo.ui.checkbox(value=True, label="Keep the arrow urgency → poc")
    editor_late = mo.ui.checkbox(label="Analyse late-stage opportunities only")
    mo.vstack([editor_adjust, mo.hstack([editor_logged, editor_arrow, editor_late], justify="start", gap=2)])
    return editor_adjust, editor_arrow, editor_late, editor_logged


@app.cell
def _(
    adjusted_effect,
    ck,
    editor_adjust,
    editor_arrow,
    editor_late,
    editor_logged,
    has_truth,
    has_urgency,
    mo,
    opps_logged,
    path_table,
    poc,
    true_ate,
):
    def inspect_paths():
        edges = [e for e in poc.POC_DAG if editor_arrow.value or e != ("urgency", "poc")]
        latent = [] if editor_logged.value else ["urgency"]
        chosen = set(editor_adjust.value)
        if "urgency" in chosen and not editor_logged.value:
            return mo.callout(mo.md("`urgency` has no column in this world. You cannot adjust for a variable "
                                    "you did not measure. Tick the logging box or drop it from the set."), kind="danger")
        conditioned = chosen | ({"late_stage"} if editor_late.value else set())
        table = path_table(edges, "poc", "won", conditioned)
        open_noncausal = int(((table.kind != "causal") & (table.status == "open")).sum())
        blocked_causal = int(((table.kind == "causal") & (table.status == "blocked")).sum())
        valid = ck.dags.is_valid_backdoor_set(edges, "poc", "won", conditioned)
        problems = []
        if open_noncausal:
            problems.append(f"{open_noncausal} non-causal path(s) open")
        if blocked_causal:
            problems.append(f"{blocked_causal} causal path(s) blocked")
        if not valid and not problems:
            problems.append("the set contains a descendant of the treatment")
        verdict = mo.callout(mo.md(
            "**Backdoor criterion holds.** The adjusted contrast equals the causal effect, if the DAG is right."
            if valid else "**Backdoor criterion fails:** " + "; ".join(problems) + "."),
            kind="success" if valid else "warn")
        fig = ck.dags.draw(edges, latent=latent, treatment="poc", outcome="won", adjusted=conditioned,
                           pos=poc.POC_POS, figsize=(8.5, 4.4))
        note = mo.md("")
        usable = [c for c in chosen if c in opps_logged.columns]
        if len(usable) == len(chosen):
            rows = opps_logged[opps_logged.late_stage == 1] if editor_late.value else opps_logged
            est, se = adjusted_effect(rows, [c for c in usable if not (editor_late.value and c == "late_stage")])
            truth_text = f" The true effect is **{true_ate:+.3f}**." if has_truth else ""
            caveat = "" if editor_arrow.value else (" (The data still comes from the world where the arrow "
                                                    "exists. Deleting it on the page changed nothing in the data.)")
            note = mo.md(f"Estimate from the data with this analysis: **{est:+.3f}** (se {se:.3f}).{truth_text}{caveat}")
        elif not has_urgency:
            note = mo.md("Your data has no `urgency` column, so this analysis cannot be run.")
        return mo.vstack([fig, verdict, note, table])

    inspect_paths()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try, in order:

    1. The default set, `segment` + `deal_size`. One backdoor path stays open: `poc ← urgency → won`,
       plus a second one through `late_stage`. Add any other warehouse column. Nothing closes them.
    2. Add `intent_score`. Still open. A proxy sits **off** the path (`urgency → intent_score`), so
       holding it fixed blocks nothing in the graph. It will still move the estimate, which is
       section 7.
    3. Tick "late-stage only". A causal path gets blocked and the collider path
       `poc → late_stage ← urgency → won` opens. Filtering rows is conditioning.
    4. Tick "Reps logged urgency" and add `urgency`. Everything non-causal closes.
    5. Untick it again, then delete the arrow `urgency → poc`. The criterion now "holds" with the
       default set, and the estimate from the data is exactly as wrong as before. Keep this one
       in mind for section 7.

    ## 4. Identify: the backdoor criterion, checked by brute force

    A set $Z$ satisfies the **backdoor criterion** for the effect of $T$ on $Y$ if

    1. no member of $Z$ is a descendant of $T$, and
    2. $Z$ blocks every path between $T$ and $Y$ that starts with an arrow into $T$.

    Then $P(Y \mid do(T=t)) = \sum_z P(Y \mid T=t, Z=z)\,P(z)$: the right-hand side has only
    observed quantities, so the effect is **identified**. With seven candidate covariates there are
    only 128 possible sets (256 once `urgency` is a column), so we can check them all.
    """)
    return


@app.cell
def _(ck, combinations, mo, pd, poc):
    def search_backdoor_sets(candidates):
        valid = [set(s) for k in range(len(candidates) + 1) for s in combinations(candidates, k)
                 if ck.dags.is_valid_backdoor_set(poc.POC_DAG, "poc", "won", s)]
        return valid

    warehouse_columns = ["segment", "deal_size", "intent_score", "se_capacity", "incumbent",
                         "tech_validated", "late_stage"]
    valid_sets_warehouse = search_backdoor_sets(warehouse_columns)
    valid_sets_logged = search_backdoor_sets(warehouse_columns + ["urgency"])
    mo.vstack([
        mo.hstack([
            mo.stat(f"{len(valid_sets_warehouse)} of {2 ** len(warehouse_columns)}",
                    label="Valid backdoor sets, warehouse columns", caption="Not identified by adjustment"),
            mo.stat(f"{len(valid_sets_logged)} of {2 ** (len(warehouse_columns) + 1)}",
                    label="Valid backdoor sets, urgency logged", caption="Identified, several ways"),
        ], justify="start", gap=2),
        pd.DataFrame({"valid set (urgency logged)": [", ".join(sorted(s)) for s in valid_sets_logged],
                      "size": [len(s) for s in valid_sets_logged]}),
    ])
    return valid_sets_logged, valid_sets_warehouse


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the warehouse columns, **no** adjustment set works. With `urgency` logged, eight do. All
    eight contain `segment`, `deal_size` and `urgency`. They differ in the optional extras
    (`intent_score`, `se_capacity`, `incumbent`), which matter for precision and not for validity.
    Section 8 picks among them.

    ### The same step with DoWhy

    `identify_effect` takes the graph and the list of observed columns and searches for an
    estimand by three strategies: backdoor adjustment, instrumental variables, and the front
    door. Nodes in the graph with no column in the data are treated as unobserved. First the
    accounts from Module 1, then the opportunities.
    """)
    return


@app.cell
def _(accounts, ck, mo, opps, opps_logged, poc):
    from dowhy import CausalModel

    account_model = CausalModel(data=accounts.drop(columns="account_id"), treatment="onboarded", outcome="renewed",
                                graph=ck.dags.to_dot(ck.saas.ACCOUNT_DAG))
    account_estimand = account_model.identify_effect()
    poc_model = CausalModel(data=opps.drop(columns="opp_id"), treatment="poc", outcome="won",
                            graph=ck.dags.to_dot(poc.POC_DAG))
    poc_estimand = poc_model.identify_effect()
    poc_model_logged = CausalModel(data=opps_logged.drop(columns="opp_id"), treatment="poc", outcome="won",
                                   graph=ck.dags.to_dot(poc.POC_DAG))
    poc_estimand_logged = poc_model_logged.identify_effect()
    mo.ui.tabs({
        "Accounts: onboarded → renewed": mo.md(f"```\n{account_estimand}\n```"),
        "Opportunities: poc → won (warehouse)": mo.md(f"```\n{poc_estimand}\n```"),
        "Opportunities: poc → won (urgency logged)": mo.md(f"```\n{poc_estimand_logged}\n```"),
    })
    return (poc_estimand_logged,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read the printout:

    - **Each numbered estimand is a separate strategy with its own assumptions.** They are
      alternatives. You choose the one whose assumptions you believe.
    - **Backdoor.** The expression $\frac{d}{d[T]} E[Y \mid Z]$ is DoWhy's notation for "contrast the
      outcome across treatment levels within levels of $Z$". The line under it is the assumption in
      words: no unobserved $U$ causes both, once $Z$ is held fixed. For the accounts it returns
      `segment, usage_pre`, the set you found by hand in Module 1.
    - **"No such variable(s) found!"** is the verdict "not identified by this strategy". For the
      opportunities with warehouse columns, the backdoor and front-door strategies both say this.
    - **IV.** DoWhy found `se_capacity`: it moves `poc` and has no other route to `won`. The two
      printed assumptions (as-if-random, exclusion) are claims about the world that you must defend.
      Module 8 covers instruments. Section 7 takes a first look.
    - **Front door** needs a mediator set that carries the whole effect and is itself unconfounded
      with the treatment. Here `urgency → late_stage` rules it out.
    - `general_adjustment` is a slightly broader adjustment search than the textbook backdoor
      rule. Here it agrees with the backdoor result.

    DoWhy returns one backdoor set by default. `identify_effect(method_name="maximal-adjustment")`
    and `"exhaustive-search"` return others. The library does not tell you which set is most
    precise, and it cannot tell you whether the graph is true.

    ## 5. Why this is not a sample-size problem

    "Not identified" means that two different worlds, one with a large POC effect and one with a
    small one, produce the same distribution over the columns you have. More rows from that
    distribution cannot separate them.

    The plot simulates the opportunity process at increasing sample sizes. Blue adjusts for the
    warehouse set. Orange adds the logged `urgency`. Move the slider to change how strongly
    urgency drives the POC decision.
    """)
    return


@app.cell
def _(mo):
    confounding_slider = mo.ui.slider(0, 1.5, 0.1, value=0.7, show_value=True,
                                      label="Strength of urgency → poc")
    confounding_slider
    return (confounding_slider,)


@app.cell
def _(adjusted_effect, confounding_slider, mo, plt, poc):
    def sample_size_plot(strength):
        sizes = [500, 2000, 8000, 32000]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        truth_big = None
        for offset, (label, adjust, color) in enumerate([
                ("segment + deal_size", ["segment", "deal_size"], "#2f6fde"),
                ("segment + deal_size + urgency", ["segment", "deal_size", "urgency"], "#d9822b")]):
            ests, ses = [], []
            for n in sizes:
                sim, sim_truth = poc.simulate(n=n, seed=5, confounding=strength, log_urgency=True)
                est, se = adjusted_effect(sim, adjust)
                ests.append(est)
                ses.append(1.96 * se)
                truth_big = sim_truth["ate_won"]
            ax.errorbar([n * (1 + 0.08 * offset) for n in sizes], ests, yerr=ses, fmt="o-", color=color,
                        capsize=3, label=label)
        ax.axhline(truth_big, color="#101828", ls=":", lw=1, label="true effect (largest sample)")
        ax.set_xscale("log")
        ax.set_xlabel("Number of opportunities")
        ax.set_ylabel("Estimated effect on win rate")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([
        sample_size_plot(confounding_slider.value),
        mo.md("The blue interval shrinks around the wrong number. A tight interval describes sampling "
              "noise only. Set the slider to 0 and the two analyses agree: with no arrow from urgency to the "
              "POC decision there is nothing to confound. Simulated data."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Bad controls: a catalogue

    Module 1 showed the mediator and the collider. There are more ways for a control to hurt,
    and two of them involve variables measured **before** treatment, where "it is pre-treatment,
    so it is safe" fails. In each toy below the true effect of $X$ on $Y$ is 0.5 and $U$ variables
    are latent.
    """)
    return


@app.cell
def _(mo):
    catalogue_choice = mo.ui.dropdown(
        ["Mediator", "Collider after treatment", "Descendant of the outcome", "M-bias (pre-treatment collider)",
         "Instrument as control (bias amplification)", "Proxy of a latent confounder", "Cause of the outcome only"],
        value="M-bias (pre-treatment collider)", label="Control Z is a")
    catalogue_strength = mo.ui.slider(0.2, 2, 0.1, value=1.0, show_value=True, label="Strength of the arrows touching Z")
    mo.hstack([catalogue_choice, catalogue_strength], justify="start", gap=2)
    return catalogue_choice, catalogue_strength


@app.cell
def _(catalogue_choice, catalogue_strength, ck, mo, np, plt):
    def catalogue_case(kind, s, n=40_000, seed=1):
        rng = np.random.default_rng(seed)
        e = lambda: rng.normal(size=n)
        b = 0.5
        if kind == "Mediator":
            x = e(); z = s * x + e(); y = b * x + 0.5 * z + e()
            edges, latent, total = [("X", "Z"), ("Z", "Y"), ("X", "Y")], [], b + 0.5 * s
            text = "Z carries part of the effect. Adjusting removes that part. The answer is the direct effect, a different query."
        elif kind == "Collider after treatment":
            u = e(); x = e(); z = s * x + s * u + e(); y = b * x + u + e()
            edges, latent, total = [("X", "Z"), ("U", "Z"), ("U", "Y"), ("X", "Y")], ["U"], b
            text = "Adjusting opens X → Z ← U → Y. In the case: `late_stage`."
        elif kind == "Descendant of the outcome":
            x = e(); y = b * x + e(); z = s * y + e()
            edges, latent, total = [("X", "Y"), ("Y", "Z")], [], b
            text = ("Z is a noisy copy of Y. Holding it fixed removes real variation in Y and shrinks the effect "
                    "toward zero. Example: adjusting for first-year expansion when the outcome is the win.")
        elif kind == "M-bias (pre-treatment collider)":
            u1, u2 = e(), e(); z = s * u1 + s * u2 + e(); x = u1 + e(); y = b * x + u2 + e()
            edges, latent, total = [("U1", "X"), ("U1", "Z"), ("U2", "Z"), ("U2", "Y"), ("X", "Y")], ["U1", "U2"], b
            text = ("Z is measured before treatment and causes neither X nor Y. Unadjusted is correct. Adjusting "
                    "opens X ← U1 → Z ← U2 → Y.")
        elif kind == "Instrument as control (bias amplification)":
            u = e(); z = e(); x = s * z + u + e(); y = b * x + u + e()
            edges, latent, total = [("Z", "X"), ("U", "X"), ("U", "Y"), ("X", "Y")], ["U"], b
            text = ("Both analyses are biased by U. Adjusting for Z removes the clean part of the variation in X, so "
                    "what is left is more confounded. In the case: `se_capacity`.")
        elif kind == "Proxy of a latent confounder":
            u = e(); z = u + e() / s; x = u + e(); y = b * x + u + e()
            edges, latent, total = [("U", "Z"), ("U", "X"), ("U", "Y"), ("X", "Y")], ["U"], b
            text = ("Adjusting helps and does not finish the job. The better the proxy, the less bias is left. "
                    "In the case: `intent_score`.")
        else:
            x = e(); z = e(); y = b * x + s * z + e()
            edges, latent, total = [("Z", "Y"), ("X", "Y")], [], b
            text = "No bias either way. Adjusting soaks up outcome noise, so the standard error falls. In the case: `incumbent`."
        ols = lambda cols: np.linalg.lstsq(np.column_stack([np.ones(n)] + cols), y, rcond=None)[0][1]
        return edges, latent, total, ols([x]), ols([x, z]), text

    def catalogue_view():
        edges, latent, total, without_z, with_z, text = catalogue_case(catalogue_choice.value, catalogue_strength.value)
        dag_fig = ck.dags.draw(edges, latent=latent, treatment="X", outcome="Y", adjusted=["Z"], figsize=(4.2, 2.6))
        fig, ax = plt.subplots(figsize=(4.8, 2.3))
        ax.barh(["True total effect", "Y ~ X", "Y ~ X + Z"], [total, without_z, with_z],
                color=["#101828", "#2f6fde", "#d9822b"])
        ax.axvline(total, color="#101828", lw=1, ls=":")
        ax.invert_yaxis()
        ax.set_xlabel("Estimated effect of X on Y")
        fig.tight_layout()
        return mo.vstack([mo.hstack([dag_fig, fig], justify="start", gap=1), mo.md(text)])

    catalogue_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | Control | Before treatment? | What adjusting does | Rule |
    |---|---|---|---|
    | Mediator | no | removes part of the effect | leave out for a total effect |
    | Collider / selected sample | no | opens a new non-causal path | leave out; watch your row filters |
    | Descendant of the outcome | no | shrinks the effect toward zero | leave out |
    | M-bias collider | **yes** | opens a path between two latents | leave out, unless it is also a confounder |
    | Instrument | **yes** | amplifies whatever confounding remains | leave out of adjustment; use it as an instrument |
    | Proxy of a confounder | yes | removes part of the bias | include, and report the result as partially adjusted |
    | Cause of outcome only | yes | lowers variance | include |

    The M-bias and instrument rows are the reason "adjust for all pre-treatment covariates" is
    not a safe default. The honest caveat on M-bias: when $Z$ is also a real confounder, you have
    to weigh two biases, and the confounding is usually the larger one. The DAG tells you which
    case you are in.

    ### The same catalogue on the opportunities

    Every row below is an analysis someone on a revenue team would run.
    """)
    return


@app.cell
def _(adjusted_effect, has_truth, mo, opps, pd, true_ate):
    def tempting_table():
        late = opps[opps.late_stage == 1]
        specs = [
            ("Dashboard gap", opps, [], "open backdoor through urgency"),
            ("segment + deal_size", opps, ["segment", "deal_size"], "urgency still open"),
            ("+ se_capacity", opps, ["segment", "deal_size", "se_capacity"], "instrument as control: bias amplified"),
            ("+ tech_validated", opps, ["segment", "deal_size", "tech_validated"], "mediator: part of the effect removed, urgency still open"),
            ("+ intent_score", opps, ["segment", "deal_size", "intent_score"], "proxy: part of the bias removed"),
            ("Late-stage deals only", late, ["segment", "deal_size"], "collider and mediator: selection on late_stage"),
            ("Everything in the warehouse", opps, ["segment", "deal_size", "intent_score", "se_capacity",
                                                   "incumbent", "tech_validated", "late_stage"], "several errors at once"),
        ]
        rows = []
        for name, data, adjust, reading in specs:
            est, se = adjusted_effect(data, adjust)
            rows.append({"analysis": name, "estimate": round(est, 3), "std err": round(se, 3),
                         "rows": len(data), "what the DAG says": reading})
        return pd.DataFrame(rows)

    tempting = tempting_table()
    mo.vstack([
        mo.md(f"True effect of a POC on win rate: **{true_ate:+.3f}**" if has_truth else "No answer key for your data."),
        tempting,
    ])
    return (tempting,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table against the DAG.

    - The first two rows overstate the effect by close to a factor of two. Urgent buyers get POCs
      and urgent buyers close.
    - Adding the instrument makes it **worse**. `se_capacity` explains POC decisions for reasons
      unrelated to the buyer. Remove that variation and the remaining POC decisions are more
      purely about urgency.
    - The proxy moves the estimate in the right direction and stops well short.
    - The late-stage analysis says POCs do almost nothing. Among deals that reached procurement,
      the ones without a POC got there on urgency alone, so they are the most urgent deals in the
      pipeline. The same data supports "POCs double our win rate" and "POCs do nothing", depending
      on a row filter.
    - "Everything" lands near zero. No column in the warehouse rescues it, because none of these
      analyses is identified. They are different wrong answers to a question the data cannot answer.

    ## 7. When the query is not identified

    You have four honest moves and one dishonest one.

    | Move | What it takes | What you can then say |
    |---|---|---|
    | **Stop** | Nothing | "This data cannot answer the question, and here is why." |
    | **Collect a confounder** | Log `urgency` at discovery | A point estimate by backdoor adjustment |
    | **Use other structure** | An instrument (`se_capacity`) or a front-door mediator | A point estimate under different assumptions |
    | **Bound** | Weaker assumptions you can defend | A range instead of a number |
    | *Edit the DAG* | Deleting the inconvenient arrow | Nothing. The software stops objecting and the number stays wrong. |

    ### Collect a confounder

    Suppose reps had scored urgency on every discovery call. The estimand exists, so we estimate it.
    """)
    return


@app.cell
def _(adjusted_effect, has_truth, has_urgency, mo, opps_logged, true_ate, warehouse_est):
    def collected_view():
        if not has_urgency:
            return None, mo.callout(mo.md("Your data has no `urgency` column, so the backdoor estimate cannot be computed. "
                                          "That is the finding: add the field to the discovery template."), kind="warn")
        est, se = adjusted_effect(opps_logged, ["segment", "deal_size", "urgency"])
        return est, mo.hstack([
            mo.stat(f"{warehouse_est:+.3f}", label="Warehouse set", caption="Not identified"),
            mo.stat(f"{est:+.3f}", label="With urgency logged", caption=f"95% interval {est - 1.96 * se:+.3f} to {est + 1.96 * se:+.3f}"),
            mo.stat(f"{true_ate:+.3f}" if has_truth else "unknown", label="True effect"),
        ], justify="start", gap=2)

    logged_est, logged_panel = collected_view()
    logged_panel
    return (logged_est,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One extra field on the discovery form turns an unanswerable question into a routine one.
    That is the most useful output an identification step can have: a **data collection request**
    with a reason attached.

    ### Lean on a proxy, and say so

    `intent_score` is a noisy measurement of urgency. Adjusting for it removes the part of the
    confounding it captures. The slider sets the measurement noise in the proxy.
    """)
    return


@app.cell
def _(mo):
    proxy_slider = mo.ui.slider(0, 3, 0.25, value=1.0, show_value=True, label="Noise in intent_score (sd)")
    proxy_slider
    return (proxy_slider,)


@app.cell
def _(adjusted_effect, mo, plt, poc, proxy_slider):
    def proxy_plot(noise):
        sim, sim_truth = poc.simulate(proxy_noise=noise, log_urgency=True)
        ests = {
            "True effect": sim_truth["ate_won"],
            "segment + deal_size": adjusted_effect(sim, ["segment", "deal_size"])[0],
            "+ intent_score (proxy)": adjusted_effect(sim, ["segment", "deal_size", "intent_score"])[0],
            "+ urgency (the real thing)": adjusted_effect(sim, ["segment", "deal_size", "urgency"])[0],
        }
        fig, ax = plt.subplots(figsize=(6.5, 2.5))
        ax.barh(list(ests), list(ests.values()), color=["#101828", "#2f6fde", "#7a5af8", "#d9822b"])
        ax.axvline(ests["True effect"], color="#101828", lw=1, ls=":")
        ax.invert_yaxis()
        ax.set_xlabel("Estimated effect on win rate")
        fig.tight_layout()
        reliability = 1 / (1 + noise ** 2)
        share = (ests["segment + deal_size"] - ests["+ intent_score (proxy)"]) / (ests["segment + deal_size"] - ests["+ urgency (the real thing)"])
        return mo.vstack([fig, mo.md(f"Proxy reliability (share of its variance that is urgency): **{reliability:.0%}**. "
                                     f"It removes about **{share:.0%}** of the bias. Simulated data.")])

    proxy_plot(proxy_slider.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At zero noise the proxy **is** the confounder and the bias is gone. At realistic noise it
    removes less than half. Two things follow. First, a proxy-adjusted estimate is still
    unidentified: report it as "partially adjusted" and state the direction of the remaining
    bias (here upward, since urgency raises both POC and win). Second, the fraction removed
    depends on the reliability, which you usually do not know.

    ### Use other structure: the instrument

    DoWhy listed an IV estimand. `se_capacity` shifts who gets a POC for reasons unrelated to the
    buyer. The ratio of its effect on `won` to its effect on `poc` (the Wald ratio) estimates the
    effect of a POC without measuring urgency.
    """)
    return


@app.cell
def _(has_truth, mo, np, opps, true_ate):
    def wald_ratio(reps=500, seed=0):
        y, t, z = (opps[c].to_numpy(float) for c in ("won", "poc", "se_capacity"))
        ratio = lambda idx: np.cov(y[idx], z[idx])[0, 1] / np.cov(t[idx], z[idx])[0, 1]
        rng = np.random.default_rng(seed)
        boot = [ratio(rng.integers(0, len(y), len(y))) for i in range(reps)]
        return ratio(np.arange(len(y))), np.percentile(boot, [2.5, 97.5])

    iv_est, iv_interval = wald_ratio()
    mo.hstack([
        mo.stat(f"{iv_est:+.3f}", label="IV (Wald) estimate", caption=f"95% bootstrap interval {iv_interval[0]:+.3f} to {iv_interval[1]:+.3f}"),
        mo.stat(f"{true_ate:+.3f}" if has_truth else "unknown", label="True effect"),
    ], justify="start", gap=2)
    return iv_est, iv_interval


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The instrument recovers the effect without the missing column. The price is visible in the
    interval, which is about three times wider than the backdoor interval, and in two assumptions
    you cannot test with this data: SE capacity is unrelated to buyer urgency, and it affects
    wins only through the POC. If SEs with free time also join more discovery calls, exclusion
    fails. Module 8 covers instruments in full, including what the estimate means when
    the effect differs across deals.

    ### Bound it

    If you cannot get a point, get a range. With a binary outcome, the unknown potential
    outcomes are at worst 0 and at best 1. Filling them in gives **no-assumption bounds**, which
    always have width 1. Two assumptions a sales leader can evaluate tighten them:

    - **Monotone response:** a POC never loses a deal that would have been won without it. Then the effect is at least 0.
    - **Positive selection:** the deals reps choose for a POC are, on average, no worse than the rest
      with or without a POC. Then the effect is at most the raw gap.
    """)
    return


@app.cell
def _(has_truth, mo, naive_gap, opps, plt, true_ate):
    def manski_bounds(data, treatment="poc", outcome="won"):
        t, y = data[treatment].to_numpy(), data[outcome].to_numpy()
        p1, p0, pt = y[t == 1].mean(), y[t == 0].mean(), t.mean()
        lower = p1 * pt - (p0 * (1 - pt) + pt)        # untreated all lose under POC, treated all win without
        upper = (p1 * pt + (1 - pt)) - p0 * (1 - pt)  # the reverse
        return float(lower), float(upper)

    bounds_none = manski_bounds(opps)
    bounds_assumed = (0.0, float(naive_gap))

    def bounds_plot():
        fig, ax = plt.subplots(figsize=(6.5, 1.9))
        ax.hlines(1, *bounds_none, color="#98a2b3", lw=6)
        ax.hlines(0, *bounds_assumed, color="#2f6fde", lw=6)
        if has_truth:
            ax.axvline(true_ate, color="#101828", ls=":", lw=1)
        ax.set_yticks([1, 0], ["No assumptions", "Monotone response +\npositive selection"])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel("Effect of a POC on win rate")
        fig.tight_layout()
        return fig

    mo.vstack([
        bounds_plot(),
        mo.md(f"No assumptions: **{bounds_none[0]:+.3f} to {bounds_none[1]:+.3f}**. With both assumptions: "
              f"**{bounds_assumed[0]:+.3f} to {bounds_assumed[1]:+.3f}**."
              + (f" The dotted line is the true effect, {true_ate:+.3f}." if has_truth else "")),
    ])
    return bounds_assumed, bounds_none, manski_bounds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The second range is not a point estimate, and it is still useful. If a POC costs an SE two
    weeks, the decision may only need to know whether the effect clears a threshold. It also
    reframes the dashboard gap honestly: under positive selection it is a **ceiling**.
    Both assumptions hold in this simulation by construction. On real data you would argue for
    them, and a deal desk that sometimes sees POCs expose a bad fit would reject the first one.

    ### Never edit the DAG to get identification

    In the path inspector you deleted `urgency → poc` and the backdoor criterion passed. Here is
    that move carried through. The edited DAG says POC assignment is as good as random given
    segment and deal size.
    """)
    return


@app.cell
def _(ck, has_truth, mo, poc, true_ate, warehouse_est, warehouse_se):
    DAG_AS_GOOD_AS_RANDOM = [e for e in poc.POC_DAG if e != ("urgency", "poc")]
    edited_is_identified = ck.dags.is_valid_backdoor_set(DAG_AS_GOOD_AS_RANDOM, "poc", "won", ["segment", "deal_size"])
    mo.callout(mo.md(
        f"Edited DAG: backdoor criterion with `segment, deal_size` holds: **{edited_is_identified}**. "
        f"Estimate: **{warehouse_est:+.3f}**, 95% interval {warehouse_est - 1.96 * warehouse_se:+.3f} to "
        f"{warehouse_est + 1.96 * warehouse_se:+.3f}."
        + (f" True effect: **{true_ate:+.3f}**, far outside the interval." if has_truth else "")
        + " Identification is a statement about the world. Changing the picture does not change the world."),
        kind="danger")
    return (DAG_AS_GOOD_AS_RANDOM,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The edit is tempting because every tool downstream goes quiet: DoWhy prints an estimand, the
    regression converges, the interval is tight. Section 9 shows that this particular edit can be
    caught by data. Many cannot, so the discipline has to come first.

    ## 8. Several valid sets: which one?

    With `urgency` logged there were eight valid sets. They all give the right answer in
    expectation. They differ in variance, and the pattern is general:

    - Variables that cause the **outcome** (and not the treatment) reduce outcome noise. Add them.
    - Variables that cause the **treatment** only (instruments) reduce the usable variation in
      treatment. Leave them out.
    - Between two sets that block the same paths, prefer the one closer to the outcome.

    The toy below has $Z_1 \to X$, $Z_1 \to Z_2 \to Y$, an instrument $I \to X$, and an outcome
    cause $P \to Y$. Either $Z_1$ or $Z_2$ blocks the only backdoor path. Pick a set and compare
    the spread of the estimate over 300 simulated datasets of 500 rows.
    """)
    return


@app.cell
def _(mo):
    efficiency_set = mo.ui.multiselect(options=["Z1", "Z2", "I", "P"], value=["Z1"], label="Your adjustment set")
    efficiency_set
    return (efficiency_set,)


@app.cell
def _(efficiency_set, mo, np, plt):
    def efficiency_draws(adjust, reps=300, n=500, seed=2):
        rng = np.random.default_rng(seed)
        out = []
        for rep in range(reps):
            z1, inst, p = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
            z2 = z1 + 0.7 * rng.normal(size=n)
            x = z1 + inst + rng.normal(size=n)
            y = 0.5 * x + z2 + 1.5 * p + rng.normal(size=n)
            cols = {"Z1": z1, "Z2": z2, "I": inst, "P": p}
            design = np.column_stack([np.ones(n), x] + [cols[a] for a in adjust])
            out.append(np.linalg.lstsq(design, y, rcond=None)[0][1])
        return np.array(out)

    def efficiency_view():
        chosen = tuple(efficiency_set.value)
        named = {"Z1": ("Z1",), "Z1 + I": ("Z1", "I"), "Z2": ("Z2",), "Z1 + Z2": ("Z1", "Z2"),
                 "Z2 + P": ("Z2", "P"), "Yours": chosen}
        draws = {k: efficiency_draws(v) for k, v in named.items()}
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
        axes[0].hist(draws["Yours"], bins=30, color="#2f6fde", alpha=0.8)
        axes[0].axvline(0.5, color="#101828", ls=":")
        axes[0].set_xlabel("Your estimate across 300 datasets (truth 0.5)")
        axes[0].set_xlim(0.2, 0.8)
        axes[1].barh(list(draws), [d.std() for d in draws.values()],
                     color=["#98a2b3"] * (len(draws) - 1) + ["#2f6fde"])
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Standard deviation of the estimate")
        fig.tight_layout()
        valid = bool({"Z1", "Z2"} & set(chosen))
        mean, sd = draws["Yours"].mean(), draws["Yours"].std()
        best = draws["Z2 + P"].std()
        msg = (f"Valid set. Mean **{mean:.3f}**, sd **{sd:.3f}**. To match the precision of `Z2 + P` you would need "
               f"about **{(sd / best) ** 2:.1f}x** the data." if valid else
               f"**Not a valid set**: the backdoor path through Z1 and Z2 is open. Mean {mean:.3f}, truth 0.5.")
        return mo.vstack([fig, mo.md(msg)])

    efficiency_view()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `Z2 + P` needs the fewest rows. `Z1 + I` is valid and wasteful. Minimal sets are popular
    because they are easy to defend, and they are often not the most precise. The formal result
    (the "optimal adjustment set") says: take the parents of the outcome and of the mediators
    on the causal paths, and drop anything that is a descendant of the treatment.

    On the opportunities with urgency logged, the same comparison:
    """)
    return


@app.cell
def _(adjusted_effect, has_truth, has_urgency, mo, opps_logged, pd, true_ate):
    def valid_set_table():
        base = ["segment", "deal_size", "urgency"] if has_urgency else ["segment", "deal_size"]
        specs = {
            "minimal: segment, deal_size, urgency": base,
            "+ incumbent (cause of outcome)": base + ["incumbent"],
            "+ se_capacity (instrument)": base + ["se_capacity"],
            "+ intent_score (proxy, now redundant)": base + ["intent_score"],
            "maximal: all four extras": base + ["incumbent", "se_capacity", "intent_score"],
        }
        rows = []
        for name, adjust in specs.items():
            est, se = adjusted_effect(opps_logged, adjust)
            rows.append({"valid set": name, "estimate": round(est, 4), "std err": round(se, 4)})
        out = pd.DataFrame(rows)
        out["rows needed vs minimal"] = ((out["std err"] / out["std err"].iloc[0]) ** 2).round(2)
        return out

    valid_sets_comparison = valid_set_table()
    mo.vstack([
        mo.md((f"True effect: **{true_ate:+.3f}**. " if has_truth else "") +
              ("" if has_urgency else "Your data has no `urgency` column, so none of these sets is valid. The table shows the mechanics only.")),
        valid_sets_comparison,
    ])
    return (valid_sets_comparison,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All the estimates agree, as they should. The direction of the precision differences matches
    the theory, and the sizes are honest for this dataset: the instrument costs noticeably more
    rows, while `incumbent` helps only a little, because most deals are lost before
    procurement and `incumbent` only matters after it. In the toy the outcome cause
    was strong and the gain was large. Check, do not assume.

    ## 9. Testing a DAG against data

    A DAG makes claims you can check. Every d-separation among **observed** variables is a
    promised conditional independence. If the data shows dependence where the DAG promises
    independence, the DAG is wrong somewhere.

    The test used here is a partial correlation with a Fisher-z p-value. It treats binary
    columns as numbers and only sees linear dependence. That is a limitation of the test and
    one of the caveats below.

    ### The accounts DAG from Module 1
    """)
    return


@app.cell
def _(accounts, ck, mo, numeric_frame, test_dag):
    account_tests = test_dag(ck.saas.ACCOUNT_DAG, numeric_frame(accounts))
    mo.vstack([
        mo.md(f"The accounts DAG implies **{len(account_tests)}** independencies among observed columns "
              f"(minimal conditioning sets, up to size 3). **{int(account_tests.fails.sum())}** fail at α = 0.01."),
        account_tests.round(4),
    ])
    return (account_tests,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notice what is **not** in the list. Nothing involving `onboarded` and `renewed` together, and
    nothing that could tell you whether `champion` also drives the onboarding decision. The
    testable implications live at the edges of the graph. The assumption your estimate depends on
    most, no unblocked latent confounder, is not among them.

    ### Three candidate DAGs for the opportunities

    | DAG | Story | Licenses |
    |---|---|---|
    | **A · Latent urgency** | The DAG from section 2 | No adjustment set. Not identified. |
    | **C · As good as random** | A without `urgency → poc` | Adjust for `segment, deal_size` |
    | **D · Intent is the confounder** | No latent. `intent_score` itself drives `poc`, `late_stage` and `won` | Adjust for `segment, deal_size, intent_score` |

    C and D are the two DAGs a team under deadline pressure would draw, because both make the
    problem go away.
    """)
    return


@app.cell
def _(DAG_AS_GOOD_AS_RANDOM, ck, mo, poc):
    DAG_INTENT_CONFOUNDER = [e for e in poc.POC_DAG if "urgency" not in e] + [
        ("intent_score", "poc"), ("intent_score", "late_stage"), ("intent_score", "won")]
    candidate_dags = {
        "A · Latent urgency": poc.POC_DAG,
        "C · As good as random": DAG_AS_GOOD_AS_RANDOM,
        "D · Intent is the confounder": DAG_INTENT_CONFOUNDER,
    }
    mo.ui.tabs({name: ck.dags.draw(edges, latent=poc.POC_LATENT, treatment="poc", outcome="won",
                                   pos=poc.POC_POS, figsize=(8.5, 4.4), title=name)
                for name, edges in candidate_dags.items()})
    return (candidate_dags,)


@app.cell
def _(mo):
    ci_n = mo.ui.slider(300, 6000, 300, value=6000, show_value=True, label="Opportunities used")
    ci_alpha = mo.ui.dropdown({"0.05": 0.05, "0.01": 0.01, "0.001": 0.001}, value="0.01", label="α")
    mo.hstack([ci_n, ci_alpha], justify="start", gap=2)
    return ci_alpha, ci_n


@app.cell
def _(candidate_dags, ci_alpha, ci_n, mo, numeric_frame, opps, pd, test_dag):
    def compare_dags(n, alpha):
        sample = numeric_frame(opps).sample(min(n, len(opps)), random_state=0)
        tests = {name: test_dag(edges, sample, alpha=alpha) for name, edges in candidate_dags.items()}
        summary = pd.DataFrame([{"DAG": name, "implied independencies tested": len(t), "failed": int(t.fails.sum()),
                                 "expected false alarms if DAG true": round(alpha * len(t), 2)}
                                for name, t in tests.items()])
        failures = pd.concat([t[t.fails].assign(DAG=name) for name, t in tests.items()])
        return summary, failures[["DAG", "claim", "partial_corr", "p_value"]].round(4)

    dag_summary, dag_failures = compare_dags(ci_n.value, ci_alpha.value)
    mo.vstack([dag_summary, mo.md("**Failed claims**"), dag_failures])
    return dag_failures, dag_summary


@app.cell
def _(adjusted_effect, has_truth, mo, opps, true_ate):
    intent_est, intent_se = adjusted_effect(opps, ["segment", "deal_size", "intent_score"])
    mo.callout(mo.md(
        "On all 6,000 simulated opportunities, DAG C fails several tests and is refuted: `intent_score` predicts who gets a POC, "
        "which C says is impossible. **DAG D passes every test, and D is false.** Under D you would adjust for "
        f"`segment, deal_size, intent_score` and report **{intent_est:+.3f}** (se {intent_se:.3f})"
        + (f" against a truth of **{true_ate:+.3f}**." if has_truth else ".")
        + " The data cannot tell a variable that causes things from a noisy readout of a latent variable that causes them."),
        kind="warn")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move the sliders. With 300 opportunities, C passes all but two or three of its 22 tests. At
    300 rows and α = 0.05 the true DAG A fails a test too, by chance. So:

    - **A failed test is informative. A passed test is weak.** Passing means "not refuted by the
      checks this DAG happens to expose, at this sample size, by this test".
    - **p-values are not verdicts.** Small samples pass everything. Very large samples reject
      on trivial departures. You are running dozens of tests, so expect some false alarms
      (last column). Compare the **proportion** failing across candidate DAGs.
    - **The test has its own assumptions.** Partial correlation misses non-linear dependence.
      A kernel or model-based test trades that for other assumptions and less power.
    - **Latent variables hide the important claims.** A and D differ in whether adjustment is
      enough. No test of observed independencies separates them here.
    - **Sparse wrong DAGs get tested hardest.** A DAG with more arrows promises fewer
      independencies and so has less to fail. Passing more tests can mean claiming less.

    Use the tests to throw out DAGs, then defend the survivors with domain knowledge. D dies in a
    conversation with a rep: "Does a third-party intent score make buyers buy? No, it measures
    something about them."

    ## 10. Causal discovery: exploration, with limits

    Discovery algorithms run this logic in reverse: start from the independencies in the data and
    work back to a graph. Two facts limit what they can deliver.

    **Fact 1: Markov equivalence.** Different DAGs imply the same independencies. Flip the
    arrows below and watch the data summary.
    """)
    return


@app.cell
def _(mo):
    equiv_left = mo.ui.dropdown(["X → Z", "X ← Z"], value="X → Z", label="First edge")
    equiv_right = mo.ui.dropdown(["Z → Y", "Z ← Y"], value="Z → Y", label="Second edge")
    mo.hstack([equiv_left, equiv_right], justify="start", gap=2)
    return equiv_left, equiv_right


@app.cell
def _(ck, equiv_left, equiv_right, mo, np, pd):
    def equivalence_view(left, right, n=50_000, seed=4):
        rng = np.random.default_rng(seed)
        e = lambda: rng.normal(size=n)
        a_into_z, y_into_z = left == "X → Z", right == "Z ← Y"
        if a_into_z and y_into_z:
            x, y = e(), e(); z = 0.8 * x + 0.8 * y + e()
            name = "collider"
        elif a_into_z:
            x = e(); z = 0.8 * x + e(); y = 0.8 * z + e()
            name = "chain"
        elif y_into_z:
            y = e(); z = 0.8 * y + e(); x = 0.8 * z + e()
            name = "chain (reversed)"
        else:
            z = e(); x = 0.8 * z + e(); y = 0.8 * z + e()
            name = "fork"
        frame = pd.DataFrame({"X": x, "Y": y, "Z": z})
        marginal = frame.X.corr(frame.Y)
        resid = lambda v: v - np.polyval(np.polyfit(frame.Z, v, 1), frame.Z)
        partial = float(np.corrcoef(resid(frame.X), resid(frame.Y))[0, 1])
        edges = [("X", "Z") if a_into_z else ("Z", "X"), ("Y", "Z") if y_into_z else ("Z", "Y")]
        fig = ck.dags.draw(edges, figsize=(4, 2.2), pos={"X": (0, 0), "Z": (1, 0), "Y": (2, 0)})
        cls = ("Its own class: X ⊥ Y, and X, Y dependent given Z. Data **can** orient these arrows."
               if name == "collider" else
               "Same class as the other two non-collider graphs: X, Y dependent, and X ⊥ Y | Z. Data **cannot** tell them apart.")
        return mo.hstack([fig, mo.md(f"**{name}**\n\ncorr(X, Y) = `{marginal:+.2f}`\n\ncorr(X, Y | Z) = `{partial:+.2f}`\n\n{cls}")],
                         justify="start", gap=2)

    equivalence_view(equiv_left.value, equiv_right.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three of the four graphs leave the same fingerprint. "X causes Y through Z", "Y causes X
    through Z" and "Z causes both" are different business stories and identical in observational
    data. Only colliders can be oriented from independencies. The best a discovery algorithm can
    return is an **equivalence class**, a partially directed graph.

    **Fact 2: latent variables and weak edges.** The algorithms assume every common cause is
    measured, and that every arrow leaves a detectable dependence (faithfulness). Below is a
    minimal PC-style search written by hand: start fully connected, delete an edge whenever some
    conditioning set (up to size 2) makes the pair look independent, then orient colliders.
    It runs on the observed opportunity columns.
    """)
    return


@app.cell
def _(combinations, numeric_frame, opps, partial_corr, poc):
    def pc_skeleton(data, alpha=0.01, max_given=2):
        nodes = list(data.columns)
        adjacent = {v: set(nodes) - {v} for v in nodes}
        separating = {}
        for size in range(max_given + 1):
            for x, y in combinations(nodes, 2):
                if y not in adjacent[x]:
                    continue
                for given in combinations(sorted((adjacent[x] | adjacent[y]) - {x, y}), size):
                    if partial_corr(data, x, y, given)[1] > alpha:
                        adjacent[x].discard(y)
                        adjacent[y].discard(x)
                        separating[frozenset((x, y))] = set(given)
                        break
        skeleton = {frozenset((a, b)) for a in adjacent for b in adjacent[a]}
        colliders = [(x, z, y) for z in nodes for x, y in combinations(sorted(adjacent[z]), 2)
                     if y not in adjacent[x] and z not in separating.get(frozenset((x, y)), set())]
        return skeleton, colliders

    found_skeleton, found_colliders = pc_skeleton(numeric_frame(opps))
    true_skeleton = {frozenset(e) for e in poc.POC_DAG if "urgency" not in e}
    return found_colliders, found_skeleton, true_skeleton


@app.cell
def _(found_colliders, found_skeleton, mo, nx, plt, poc, true_skeleton):
    def skeleton_plot():
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        pos = {k: v for k, v in poc.POC_POS.items() if k != "urgency"}
        groups = [(found_skeleton & true_skeleton, "#101828", "solid", "found, real edge"),
                  (found_skeleton - true_skeleton, "#d92d20", "solid", "found, no such causal edge"),
                  (true_skeleton - found_skeleton, "#98a2b3", "dashed", "real edge, missed")]
        g = nx.Graph()
        g.add_nodes_from(pos)
        for edge_set, color, style, label in groups:
            nx.draw_networkx_edges(g, pos, edgelist=[tuple(e) for e in edge_set], edge_color=color, style=style,
                                   width=1.8, ax=ax, label=label)
        for node, (px, py) in pos.items():
            ax.text(px, py, node.replace("_", "\n"), ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#667085"))
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        ax.margins(0.15)
        ax.axis("off")
        fig.tight_layout()
        return fig

    def edge_names(edge_set):
        return ", ".join(sorted("–".join(sorted(e)) for e in edge_set)) or "none"

    mo.vstack([
        skeleton_plot(),
        mo.md(f"""
    - **Edges with no causal counterpart:** {edge_names(found_skeleton - true_skeleton)}
    - **Real edges missed:** {edge_names(true_skeleton - found_skeleton)}
    - **Colliders it would orient:** {"; ".join(f"{a} → {m} ← {b}" for a, m, b in found_colliders) or "none"}
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On the simulated opportunities the search gets the strong, local structure right. It also
    connects `intent_score` directly to `poc`, `late_stage` and `won`. Those edges are the
    footprint of the latent `urgency`, and the algorithm has no way to say so. It misses several
    real but weak edges, including `segment → poc`. And some of the collider orientations point
    arrows **into** `intent_score` from `poc` and `won`, which claims that winning a deal causes
    a third-party intent signal recorded months earlier.

    How to use discovery, given that:

    - As **exploratory analysis**: a fast list of dependencies your DAG should be able to explain.
      "Why is intent linked to late stage even given POC?" is a good question to take to a sales leader.
    - Never as the DAG. A graph nobody argued for is not a set of assumptions anyone holds.
    - Do not tune the algorithm until the output looks sensible. At that point you are drawing
      the DAG by hand with extra steps and less transparency.

    Production algorithms (PC with better tests, FCI for latent variables, score-based and
    continuous-optimisation methods) improve the details. They face the same two facts.

    ## 11. Exercises

    ### Exercise 1 · Checking an instrument the wrong way
    A colleague wants to "validate" the instrument by checking, **among POC deals only**, that
    `se_capacity` is unrelated to `intent_score`. In DAG A, is `se_capacity` d-separated from
    `intent_score` given `poc`? Answer `True` or `False`. Use `ck.dags.dsep`.
    """)
    return


@app.cell
def _():
    # TODO: True (d-separated) or False (d-connected)
    ex1_dsep_given_poc = None
    return (ex1_dsep_given_poc,)


@app.cell(hide_code=True)
def _(ck, ex1_dsep_given_poc, mo, numeric_frame, opps, partial_corr, poc_truth):
    def ex1_evidence():
        frame = numeric_frame(opps)
        r_all = partial_corr(frame, "se_capacity", "intent_score")[0]
        r_poc = partial_corr(frame[frame.poc == 1], "se_capacity", "intent_score")[0]
        text = (f"In the data: corr(se_capacity, intent_score) is `{r_all:+.3f}` over all opportunities and "
                f"`{r_poc:+.3f}` among POC deals.")
        if poc_truth is not None:
            latent = frame.assign(urgency=poc_truth["latent"]["urgency"].to_numpy())
            u_all = partial_corr(latent, "se_capacity", "urgency")[0]
            u_poc = partial_corr(latent[latent.poc == 1], "se_capacity", "urgency")[0]
            text += (f" Peeking at the latent column: corr(se_capacity, urgency) is `{u_all:+.3f}` overall and "
                     f"`{u_poc:+.3f}` among POC deals. The proxy shows a diluted version of the same thing.")
        return mo.md(text)

    mo.vstack([
        ck.check.choice(ex1_dsep_given_poc, False, label="Exercise 1:",
                        why="`poc` is a collider on `se_capacity → poc ← urgency → intent_score`. Selecting POC deals opens it. "
                            "A perfectly good instrument fails this check."),
        ex1_evidence() if ex1_dsep_given_poc is not None else mo.md(""),
        ck.check.hint("List the paths from `se_capacity` to `intent_score`. There is one. What kind of junction is `poc` on it?"),
        ck.check.solution("""
    ck.dags.dsep(poc.POC_DAG, "se_capacity", "intent_score")            # True: test the instrument on ALL deals
    ck.dags.dsep(poc.POC_DAG, "se_capacity", "intent_score", ["poc"])   # False
    ex1_dsep_given_poc = False
    """, notes="Among POC deals, low SE capacity means the deal needed something else to get its POC, and that something "
               "is urgency. The right check uses all opportunities, where the DAG does promise independence."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · The most efficient valid set
    Reps now log `urgency`. Of the eight valid backdoor sets in section 4, give the one you would
    expect to be **most precise**. Use the rule from section 8: keep causes of the outcome, drop
    causes of the treatment only, drop redundant proxies.
    """)
    return


@app.cell
def _():
    # TODO: a list of column names
    ex2_efficient_set = None
    return (ex2_efficient_set,)


@app.cell(hide_code=True)
def _(ck, ex2_efficient_set, mo):
    mo.vstack([
        ck.check.choice(ex2_efficient_set, ["segment", "deal_size", "urgency", "incumbent"], label="Exercise 2:",
                        why="These are the parents of `won` and of the mediators, minus descendants of `poc`. "
                            "`se_capacity` only costs precision and `intent_score` adds nothing once urgency is in."),
        ck.check.hint("Start from the minimal set. For each optional extra (`incumbent`, `se_capacity`, `intent_score`) ask: "
                      "does it cause `won` directly? Does it only cause `poc`?"),
        ck.check.solution("""
    ex2_efficient_set = ["segment", "deal_size", "urgency", "incumbent"]
    ck.dags.is_valid_backdoor_set(poc.POC_DAG, "poc", "won", ex2_efficient_set)   # True
    """, notes="The table in section 8 confirms the ordering on this data, and shows the gain from `incumbent` is small here. "
               "The ranking comes from the graph. The size of the gain comes from the data."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Estimate the identified effect
    Use `adjusted_effect(opps_logged, your_set)` with the set from Exercise 2 and store the
    estimate (the first element of the returned tuple).
    """)
    return


@app.cell
def _():
    # TODO: the estimated effect of poc on won
    ex3_effect = None
    return (ex3_effect,)


@app.cell(hide_code=True)
def _(ck, ex3_effect, mo, true_ate):
    mo.vstack([
        ck.check.number(ex3_effect, true_ate, tol=0.025, label="Exercise 3:"),
        ck.check.hint("`adjusted_effect(opps_logged, [...])[0]`. If your data has no `urgency` column this cannot be done."),
        ck.check.solution("""
    ex3_effect = adjusted_effect(opps_logged, ["segment", "deal_size", "urgency", "incumbent"])[0]
    """, notes="The estimator did not change between the wrong answers in section 6 and this one. The adjustment set did."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 · Refute a DAG with one test
    DAG C ("as good as random") implies that `poc` and `intent_score` are independent with no
    conditioning at all. Compute their correlation with
    `partial_corr(numeric_frame(opps), "poc", "intent_score")` and store the correlation
    (first element). Then decide whether C survives.
    """)
    return


@app.cell
def _():
    # TODO: the correlation between poc and intent_score
    ex4_corr = None
    return (ex4_corr,)


@app.cell(hide_code=True)
def _(ck, ex4_corr, mo, numeric_frame, opps, partial_corr):
    ex4_reference, ex4_p = partial_corr(numeric_frame(opps), "poc", "intent_score")
    mo.vstack([
        ck.check.number(ex4_corr, ex4_reference, tol=0.005, label="Exercise 4:"),
        mo.md(f"The p-value is `{ex4_p:.1e}`. A correlation of this size with thousands of rows is not noise, so DAG C is refuted."
              if ex4_corr is not None else ""),
        ck.check.hint("`partial_corr` returns `(r, p_value)`. With an empty conditioning set it is the plain correlation."),
        ck.check.solution("""
    ex4_corr, ex4_p_value = partial_corr(numeric_frame(opps), "poc", "intent_score")
    ck.dags.dsep(DAG_AS_GOOD_AS_RANDOM, "poc", "intent_score")   # True: C promises independence
    ck.dags.dsep(poc.POC_DAG, "poc", "intent_score")             # False: A does not
    """, notes="The test refutes C. It does not confirm A: DAG D also predicts this dependence."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5 · Bounds for one segment
    Compute the no-assumption bounds on the POC effect for **Enterprise** opportunities only,
    using `manski_bounds`. Store the lower and upper bound.
    """)
    return


@app.cell
def _():
    # TODO: lower and upper no-assumption bounds for Enterprise
    ex5_lower = None
    ex5_upper = None
    return ex5_lower, ex5_upper


@app.cell(hide_code=True)
def _(ck, ex5_lower, ex5_upper, manski_bounds, mo, np, opps):
    ex5_reference = manski_bounds(opps[opps.segment == "Enterprise"])
    mo.vstack([
        ck.check.passed(None if ex5_lower is None or ex5_upper is None else
                        bool(np.allclose([ex5_lower, ex5_upper], ex5_reference, atol=0.005)),
                        label="Exercise 5:",
                        ok=f"Bounds {ex5_reference[0]:+.3f} to {ex5_reference[1]:+.3f}. The width is exactly 1, as it must be without assumptions.",
                        fail="Those are not the no-assumption bounds for Enterprise. Check the row filter."),
        ck.check.hint("`manski_bounds(opps[opps.segment == 'Enterprise'])` returns `(lower, upper)`."),
        ck.check.solution("""
    ex5_lower, ex5_upper = manski_bounds(opps[opps.segment == "Enterprise"])
    """, notes="The bounds are centred differently from the full-sample bounds because Enterprise has a different POC rate "
               "and win rate. Under monotone response and positive selection within Enterprise, the range would shrink to "
               "0 up to the Enterprise raw gap."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 6 · What is defensible on Friday
    Urgency is not logged. The CRO wants a number by Friday. Which of these are defensible?
    Give a set of letters, e.g. `{"a", "c"}`.

    - **a.** Report the estimate adjusted for segment and deal size as "the effect of a POC".
    - **b.** Report the bounds, with the two assumptions spelled out.
    - **c.** Remove `urgency` from the DAG, since there is no column for it, and proceed.
    - **d.** Report that the effect is not identified from current data, and propose logging urgency or randomising POC offers for borderline deals.
    - **e.** Report the `intent_score`-adjusted estimate, labelled as partially adjusted and likely still too high.
    """)
    return


@app.cell
def _():
    # TODO: a set of letters
    ex6_defensible = None
    return (ex6_defensible,)


@app.cell(hide_code=True)
def _(ck, ex6_defensible, mo):
    mo.vstack([
        ck.check.choice(ex6_defensible, {"b", "d", "e"}, label="Exercise 6:",
                        why="Each of these states what the data can support and what it assumes. (a) presents an unidentified "
                            "number as an effect. (c) edits the model to fit the warehouse."),
        ck.check.hint("Ask of each option: does it claim more than the identification step allows?"),
        ck.check.solution("""
    ex6_defensible = {"b", "d", "e"}
    """, notes="In practice you would send (d) with (b) and (e) attached: the range, the partially adjusted number with its "
               "direction of bias, and the request that fixes the problem. The IV estimate is a fourth honest option, with its "
               "own two assumptions stated."),
    ])
    return


@app.cell(hide_code=True)
def _(ck, mo):
    mo.vstack([
        ck.check.brief("The CRO has two slides that disagree", """
    Slide 1, from Sales Ops: *"POC deals win at more than twice the rate of non-POC deals. Make POCs mandatory above $50k."*

    Slide 2, from Finance: *"Among deals that reached procurement, POC deals win no more often than the rest.
    POCs burn SE time for nothing. Cut the program."*

    The CRO forwards both: *"Same CRM, opposite answers. Which one is right, and what do I do about SE headcount?"*

    Write the one-page reply. It should (1) state the query and its rung, (2) explain with the DAG why each slide is
    wrong and in which direction, naming the path responsible, (3) say plainly whether the effect is identified from
    the warehouse today, (4) give the most you can honestly say now (a range, a partially adjusted number, or an IV
    estimate, with assumptions), and (5) make one concrete request that would settle it.

    Work in new cells below. Compare with the reference after.
    """),
        mo.accordion({"Reference answer": mo.md(r"""
    **Query.** The effect on win rate of running a POC on an opportunity that would otherwise not get one. Rung 2.
    Both slides are rung-1 comparisons.

    **Slide 1 is too high.** Reps offer POCs to buyers who are ready to move, and those buyers close anyway.
    The open path is `poc ← urgency → won`. We have no urgency column, so no adjustment closes it. Adjusting
    for segment and deal size leaves the estimate near 24 points.

    **Slide 2 is too low.** Reaching procurement is caused by the POC and by urgency. Restricting to those deals
    conditions on a collider (`poc → late_stage ← urgency`) and also blocks the main route by which a POC works
    (getting the deal to procurement at all). A non-POC deal in procurement got there on urgency alone, so Finance is
    comparing POC deals with the most urgent deals we have.

    **Identified?** No. With the columns we have, no adjustment set satisfies the backdoor criterion. More
    quarters of the same data will not change that.

    **What I can say today.** (a) If a POC never loses a deal we would otherwise win, and reps pick deals that are
    at least as promising as average, the effect is between 0 and about 22 points. (b) Adjusting for the third-party
    intent score, a noisy stand-in for urgency, gives about 19 points, and the remaining bias is upward. (c) Using SE
    availability as a natural experiment gives about 14 points, with an interval from roughly 7 to 20. That needs SE
    availability to be unrelated to buyer urgency and to matter only through the POC. I believe the first more than
    the second. My working view: the effect is positive and probably between 7 and 20 points. Neither "mandatory" nor
    "cut" is supported.

    **Request.** Add a required 1-to-5 urgency field to the discovery-call template, filled in before the POC
    decision. After one or two quarters the effect is estimable by adjustment. Better: for deals where the rep is on
    the fence, let SE scheduling decide by lottery for a quarter. Either one answers the headcount question; another
    slide will not.

    (In this simulation the true effect is about 13 points.)
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    - Identification is a step with an output: an estimand, or a refusal. It uses the DAG and the
      list of columns, and no rows. If it fails, more data does not help.
    - d-separation is the one tool behind path checks, the backdoor criterion and the DAG's
      testable implications.
    - Valid sets are not unique. Prefer causes of the outcome, avoid instruments, and remember that
      some pre-treatment variables (M-bias colliders, instruments) are bad controls.
    - Data can refute a DAG and cannot confirm one. A wrong DAG passed every test here.
      Discovery output is exploration for the same reason.
    - When the query is not identified: stop, collect, use other structure, or bound. Never edit
      the DAG.

    **Make it yours.** Take the POC DAG and replace it with your own sales process. Which of your
    CRM fields are filled in before the treatment decision, and which after? Which dashboards
    filter on a stage that the treatment itself affects? For a sports version: does going for it
    on fourth down cause wins, when coaches go for it more often while trailing?

    **Next:** Module 4 takes an identified estimand, the effect of onboarding on renewal, and
    estimates it properly: Bayesian g-computation, propensity scores, and the refuter battery.
    """)
    return


if __name__ == "__main__":
    app.run()

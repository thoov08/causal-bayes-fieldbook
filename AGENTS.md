# AGENTS.md

Working notes for anyone (human or agent) changing this repo. Read this before editing.

## What this is

A hands-on course in causal inference and Bayesian modeling: 12 marimo notebooks and 2
capstones in `notebooks/`, a shared helper package in `coursekit/`, and a self-contained
companion web page in `site/`. See `README.md` for the module list.

## Commands

```bash
uv sync                                         # install (Python 3.12, pinned in .python-version)
uv run marimo edit notebooks/NN_slug.py         # work on a notebook interactively
uv run marimo check notebooks/NN_slug.py        # lint; must be clean
MPLBACKEND=Agg uv run python notebooks/NN_slug.py   # run top to bottom; must exit 0
python site/build.py                            # rebuild site/index.html from template + modules.json
```

Always use `uv run`. Do not add dependencies without a reason: there is deliberately no
`causalpy` or `pymc-marketing`, because the course builds those models by hand in PyMC.

Verify every notebook you touch with both `marimo check` and a script run. Wrap long runs in
`timeout`; a hung run otherwise blocks silently.

## Layout

- `notebooks/` one marimo `.py` file per module. `01_ladder_and_dags.py` is the template for
  structure and tone.
- `coursekit/saas.py` simulated B2B SaaS accounts with known ground truth
  (`load_accounts(path=None) -> (df, truth | None)`), plus `ACCOUNT_DAG`, `ACCOUNT_LATENT`.
- `coursekit/nfl.py` real nflverse play-by-play, cached under `data/nfl/` (git-ignored).
- `coursekit/pga.py` simulated strokes-gained rounds with known skill.
- `coursekit/dags.py` DAG drawing, d-separation, backdoor checks, DOT strings for DoWhy.
- `coursekit/check.py` exercise checkers, hints, solutions, briefs, MCMC diagnostics gate.
- `coursekit/scenarios/mNN_*.py` one simulator per module that needs its own data. Each has
  `simulate(...) -> (DataFrame, truth)` and `load(path=None)`.
- `video/make.py` records a narrated walkthrough from a scene script in `video/scripts/`
  (`uv run video/make.py m01`). Read `video/README.md` before writing or changing one. Output
  goes to `video/out/` (git-ignored); `coursekit/video.py` shows it inside the notebook.
  After changing what a notebook shows, re-record its video and check the stills (`--shots`).
- `site/template.html` + `site/modules.json` -> `site/index.html` via `site/build.py`.
  Edit the template or the JSON, never `index.html` directly.

## Notebook conventions

1. Header, concept sections with at least one interactive `mo.ui` cell each, a worked case,
   4 to 6 scaffolded exercises, one open stakeholder brief with a reference answer, a recap
   with a "Next" pointer.
2. Causal work follows five steps in order: query, model (DAG with latents drawn), identify,
   estimate, refute. Never skip identification, and never edit a DAG to obtain it.
3. Every Bayesian model: prior predictive check, fit, `ck.check.diagnostics(idata)`, posterior
   predictive check, then interpretation. Standard: 0 divergences, R-hat < 1.01, ESS > 400.
   If a model fails, reparameterise it; do not hide it.
4. An exercise is three cells: prompt, a TODO cell defining `exN_name = None`, and a checker
   cell using `ck.check.*` with a hint and a solution. The notebook must run with every TODO
   left as `None`. Verify each reference solution actually passes its checker.
5. Work-data modules have a `DATA_PATH = None` hook. With own data, loaders return
   `truth=None` and every downstream cell must still run.
6. Numbers in prose must match what the code produces. Run it, read the output, then write.
   Say clearly what is simulated and what is real.
7. Prose style: plain, direct, short sentences. No emoji.
8. Prose cells, the walkthrough player cell and cells that call `ck.check.hint`, `.solution`
   or `.brief` are `@app.cell(hide_code=True)`, so answers are not visible in folded code.

## marimo rules

- Each global is defined in exactly one cell. Use unique descriptive names, or wrap
  temporaries in a function. Do not use leading underscores to dodge collisions.
- No `print()`. Use `mo.md`, `mo.stat`, `mo.callout`, or return the object.
- `mo.md(r"""...""")` for LaTeX. Call `plt.tight_layout()` on figures.

## Library facts verified in this environment

Versions: PyMC 6.3, PyTensor 3.3, ArviZ 1.3, nutpie, DoWhy 0.14, EconML 0.17, pandas 3,
marimo 0.26. Older habits break here.

- `pm.sample` returns an `xarray.DataTree`. Use `idata["posterior"]["beta"]`, not
  `idata.posterior`. nutpie is selected automatically; do not pass `nuts_sampler`.
- `az.summary` columns are `mean, sd, eti89_lb, eti89_ub, ess_bulk, ess_tail, r_hat, ...`.
  Old plot names (`plot_trace`, `plot_posterior`, `plot_ppc`) are gone; check `dir(az)` or
  plot with matplotlib from the posterior arrays.
- Counterfactual prediction: `pm.Data` + `pm.set_data` +
  `pm.sample_posterior_predictive(idata, var_names=[...], predictions=True)`.
  `pm.do` and `pm.observe` also work.
- PyTensor: `pm.StudentT(..., sigma=s / np.sqrt(n))` with array `n` prints rewrite-bug
  tracebacks. Write `s * inv_sqrt_n` instead.
- Few groups (about 3) in a hierarchy: half-normal on the group sd gives divergences even
  non-centred. A boundary-avoiding prior or `ZeroSumNormal` deviations fix it.
- pymc-bart: `set_data` + posterior predictive silently returns the factual fit, and
  convergence was poor at course scale. Module 9 keeps BART behind `RUN_BART = False`.
- DoWhy `add_unobserved_common_cause` calls `plt.show()` and hangs a script run. Pass
  `plot_estimate=False` (partial-R2 method) or `plotmethod=None` (direct simulation).
- DoWhy placebo refuter with `backdoor.propensity_score_weighting` gives a false failure
  (reuses a stale `propensity_score` column). Passing array strengths to
  `add_unobserved_common_cause` is unreliable; call once per value.
- EconML meta-learners have no intervals unless inference is configured at fit time.
  `LinearDML` and `CausalForestDML` have them built in.
- pandas 3: Arrow-backed strings and copy-on-write. Avoid chained assignment.

## Data

- NFL: `ck.nfl.load_pbp` downloads each season from the nflverse release with a timeout and
  caches it. The 2024 `coach` column does not reflect mid-season firings, and there is no
  play-action column in the cached set.
- PGA data is simulated; there is no free redistributable strokes-gained feed.
- `coursekit/scenarios/m11_scm.py` mirrors the renewal equation in `coursekit/saas.py`.
  Change one and you must change the other.
- Changing a simulator's random draws changes exercise answers. Re-verify every notebook
  that uses it.

## Git

- Do not commit `data/`, the virtual environment, or the `Causal_AI.*` reference files.
- Commit messages are short and plain, written as the repo owner. No co-author trailers and
  no mention of tooling.

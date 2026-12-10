# Causal Bayes Fieldbook

A hands-on course in causal inference and Bayesian modeling: twelve marimo notebooks and two
capstones, worked on B2B SaaS questions (retention, pipeline, pricing, sales) and on NFL and
PGA Tour data.

![Module 1 notebook: the causal ladder, the simulated accounts, and the gap between the dashboard number and the true effect](docs/img/notebook-01-dags.png)

## Start

```bash
uv sync
uv run marimo edit notebooks/01_ladder_and_dags.py
```

Open `site/index.html` in a browser for the syllabus, quizzes, progress tracking and six
interactive concept labs.

## Companion page

`site/index.html` is a single self-contained page: the syllabus with objectives and launch
commands, a four-question quiz per module, progress tracking in the browser, and six labs
that simulate data as you move the sliders.

| Syllabus and the opening demo | Labs |
|---|---|
| ![Companion page: headline demo and the syllabus with module 1 open](docs/img/companion-syllabus.png) | ![Companion page: labs on confounding, partial pooling and parallel trends](docs/img/companion-labs.png) |

A later module, for scale: the marketing mix model in module 10.

![Module 10 notebook: marketing mix models and incrementality](docs/img/notebook-10-mmm.png)

## Walkthrough videos

Every notebook has a narrated walkthrough of two to three minutes: the question, the key
interactive moments, one exercise being solved, and where the module leads. Open
**Watch the walkthrough** at the top of a notebook, or play it on the companion page.

The videos are not stored in git. Get them with either of:

```bash
sh video/fetch.sh               # download all of them from the repository's release
uv run video/make.py m01        # record one from its scene script (first run downloads a speech model)
```

They are recorded automatically: `video/make.py` drives the notebook in a headless browser,
captures the screen, and adds synthetic narration and captions. See `video/README.md`.

## Modules

| # | Notebook | Case | Data |
|---|---|---|---|
| 1 | `01_ladder_and_dags.py` | Did onboarding cause renewals? | simulated |
| 2 | `02_bayesian_workflow_nfl.py` | How good is each quarterback? | real NFL |
| 3 | `03_identification.py` | Does a POC raise win rate? | simulated |
| 4 | `04_bayesian_causal_estimation.py` | Onboarding effect with a posterior | simulated |
| 5 | `05_fourth_down_nfl.py` | Effect of going for it on fourth down | real NFL |
| 6 | `06_hierarchical_skill_pga_nfl.py` | Strokes-gained skill; QB vs coach | simulated PGA, real NFL |
| 7 | `07_did_synthetic_control.py` | Pricing rollout; coaching change | simulated, real NFL |
| 8 | `08_iv_rd_frontdoor.py` | Email nudge, lead-score cutoff, tee-time draw | simulated, simulated PGA |
| 9 | `09_heterogeneous_effects_uplift.py` | Which deals get the sales play? | simulated |
| 10 | `10_mmm_incrementality.py` | Channel contribution to pipeline | simulated |
| 11 | `11_scm_counterfactuals.py` | Would this account have renewed? | simulated, real NFL |
| 12 | `12_sensitivity_decisions.py` | Should the CFO fund the program? | simulated |
| A | `capstone_work.py` | Your own work question | your data |
| B | `capstone_sports.py` | A sports question of your choice | real NFL, simulated PGA |

## How each notebook works

Concepts with live controls, then a worked case, then exercises. An exercise is a cell with
a `None` to replace; the cell below it checks your answer against the simulator's ground
truth and offers a hint and a solution. Each module ends with an open brief from a
stakeholder and a reference answer.

## Data

- **Work data is simulated** from a stated causal model (`coursekit/saas.py` and
  `coursekit/scenarios/`), so true effects are known. To use your own extract, set
  `DATA_PATH` near the top of a notebook to a CSV or Parquet file with the documented
  columns. Checkers then report your value without grading it.
- **NFL data is real**, from nflverse through `nflreadpy`, cached under `data/nfl/` on first use.
- **PGA data is simulated** (`coursekit/pga.py`) in the shape of a round-level strokes-gained
  export, because there is no free redistributable feed. `ck.pga.load_rounds(path)` takes your own.

## Rebuilding the companion page

```bash
python site/build.py   # merges site/modules.json into site/template.html
```

## Requirements

Python 3.12 and [uv](https://docs.astral.sh/uv/). Main libraries: PyMC 6, ArviZ 1.x, nutpie,
DoWhy, EconML, marimo, nflreadpy. Every notebook runs top to bottom in under a minute on a laptop.

## Layout

```
notebooks/            12 modules and 2 capstones (marimo .py files)
coursekit/            shared helpers: simulators, NFL loaders, DAG tools, exercise checkers
coursekit/scenarios/  one simulator per module that needs its own data
site/                 companion page (template, module data, build script, built index.html)
docs/img/             screenshots
```

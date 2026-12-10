"""Demo for module 7: difference-in-differences and synthetic control."""
import os

from make import Scene

NOTEBOOK = "07_did_synthetic_control.py"
TITLE = "Module 7 · Difference-in-differences and synthetic control"
SUBTITLE = "Did the new Team plan raise conversion, or was it going up anyway?"
READY = ["Exercise 5: Not attempted yet"]      # the last checker; only a finished run renders it
READY_TIMEOUT = 400

# Fold the long plotting and model cells, so each control sits next to its result.
HIDE = ["ck.check.", "def did_2x2", "def group_paths_figure", "def event_study_ols", "def violation_demo",
        "def twfe_weights_figure", "def staggered_demo", "def sc_data_figure", "def sc_results_figure",
        "def naive_case_did", "def rebound_figure", "ARR_PER_TEAM_CONVERSION", "violation_slider = mo.ui.slider",
        "growth_slider = mo.ui.slider", "stag_twfe = twfe_ols", "sc_wide = sc_panel.pivot"]

DEBUG = os.environ.get("DEMO_DEBUG")


async def snap(s, name):
    """Save a mid-scene still while authoring (DEMO_DEBUG=dir). Does nothing in a normal recording."""
    if DEBUG:
        await s.page.screenshot(path=f"{DEBUG}/m07_{name}.png")


async def go(s, target, top=90, settle=0.9):
    """s.show, repeated until the target really sits at `top` (long jumps can land short while cells lay out)."""
    loc = s.heading(target) if isinstance(target, str) else target
    await s.show(loc, top=top, settle=settle)
    for _ in range(3):
        box = await loc.bounding_box()
        if box and abs(box["y"] - top) < 8:
            break
        await s.show(loc, top=top, settle=0.6)


def stat(s, cell_text, label):
    """A mo.stat label inside one cell's output (the same words also appear in prose tables)."""
    return s.cell(cell_text).locator(".output-area").get_by_text(label).first


def thumb(s, label):
    """The slider handle. The marimo-slider host element has no box of its own to scroll to."""
    return s.page.locator("marimo-slider").filter(has_text=label).locator("[role=slider]").first


async def comparisons(s):
    cell = "def did_2x2"
    await go(s, stat(s, cell, "Treated vs control, after launch"), top=150)
    await s.point(stat(s, cell, "True ATT"), dy=-1.2)
    await s.wait(4.5)
    await s.point(stat(s, cell, "Treated vs control, after launch"), dy=-1.2)
    await s.wait(4.0)
    await s.point(stat(s, cell, "Treated regions, after vs before"), dy=-1.2)
    await s.wait(3.8)
    await s.point(stat(s, cell, "Difference-in-differences"), dy=-1.2)
    await s.wait(3.0)
    await snap(s, "comparisons")


async def paths(s):
    fig = s.cell("def group_paths_figure").locator(".output-area img").first
    await go(s, fig, top=60)
    await s.wait(2.0)
    await s.point(fig, dx=0.75, dy=0.52)
    await s.wait(6.5)
    await snap(s, "paths")


async def break_trends(s):
    await go(s, thumb(s, "Differential trend"), top=55)
    await s.wait(1.0)
    await s.slide("Differential trend", 2, pause=0.9)
    await s.wait(1.5)
    await s.point(s.out("Leads whose 95% interval excludes zero"), dx=0.3)
    await s.wait(4)
    await snap(s, "break1")


async def bayes_did(s):
    await go(s, "3. Bayesian DiD with unit and time effects", top=70)
    await s.wait(1.5)
    await go(s, s.cell("ck.check.diagnostics(did_idata)").locator(".output-area").first, top=70)
    await s.wait(3.0)
    await snap(s, "bayes0")
    await go(s, stat(s, "ARR_PER_TEAM_CONVERSION", "Posterior mean ATT"), top=150)
    await s.point(stat(s, "ARR_PER_TEAM_CONVERSION", "Posterior mean ATT"), dy=-1.2)
    await s.wait(5)
    await snap(s, "bayes1")


async def staggered(s):
    cell = "stag_twfe = twfe_ols"
    await go(s, "5. Staggered adoption: where two-way fixed effects goes wrong", top=60)
    await s.wait(1.5)
    await go(s, stat(s, cell, "TWFE coefficient on plan_live"), top=150)
    await s.point(stat(s, cell, "TWFE coefficient on plan_live"), dy=-1.2)
    await s.wait(2.5)
    await s.point(stat(s, cell, "True ATT"), dy=-1.2)
    await s.wait(1.5)
    await snap(s, "stag0")


async def staggered_fix(s):
    await go(s, thumb(s, "Effect growth per month"), top=55)
    await s.point(s.out("TWFE bias:"), dx=0.2)
    await s.wait(1.5)
    await snap(s, "stagfix0")
    await s.choose("Cohort effects", "All cohorts benefit equally")
    await s.wait(1.0)
    await s.slide("Effect growth per month", -5, pause=0.4)
    await s.wait(1.0)
    await s.point(s.out("TWFE bias:"), dx=0.2)
    await s.wait(4)
    await snap(s, "stagfix1")


async def synthetic(s):
    cell = "def sc_data_figure"
    await go(s, "6. Synthetic control: one treated unit and no parallel trends", top=60)
    await s.wait(0.5)
    await go(s, stat(s, cell, "DiD: cumulative new ARR effect"), top=420)
    await s.point(stat(s, cell, "DiD: cumulative new ARR effect"), dy=-1.2)
    await s.wait(4)
    await s.point(stat(s, cell, "True cumulative effect"), dy=-1.2)
    await s.wait(2)
    await snap(s, "sc0")


async def synthetic_result(s):
    cell = "def sc_results_figure"
    await go(s, stat(s, cell, "Cumulative new ARR effect, posterior mean"), top=420)
    await s.point(s.cell(cell).locator(".output-area img").first, dx=0.33, dy=0.4)
    await s.wait(6)
    await s.point(stat(s, cell, "Cumulative new ARR effect, posterior mean"), dy=-1.2)
    await s.wait(6)
    await snap(s, "sc1")


async def nfl(s):
    cell = "def rebound_figure"
    await go(s, "7. Real data: does firing the coach mid-season fix the offense?", top=60)
    await s.wait(6.5)
    await go(s, stat(s, cell, "Average effect of a mid-season change, EPA/play"), top=330)
    await s.point(stat(s, cell, "Dip in the last game before the firing"), dy=-1.2)
    await s.wait(4.5)
    await s.point(stat(s, cell, "Average effect of a mid-season change, EPA/play"), dy=-1.2)
    await s.wait(5.5)
    await snap(s, "nfl")


async def exercise(s):
    await go(s, "Exercise 3", top=90)
    await s.wait(3)
    await s.fill_blank("ex3_first_cohort_att", "did_2x2(stag_panel[stag_panel.adopt_month.isin([0, 9])], 9)")
    await s.until("Exercise 3: Correct")
    await s.point(s.out("Exercise 3:"))
    await s.wait(2.5)


async def recap(s):
    await go(s, "Recap", top=60)
    await s.wait(1.5)
    await s.point(s.out("Module 8 covers three more designs"), dx=0.02, dy=1.6)
    await s.wait(3)


SCENES = [
    Scene("Module seven uses time to handle confounders you cannot measure. "
          "A new pricing plan launched in some sales regions and not in others. Did it raise trial conversion?",
          title_card=True),
    Scene("This data is simulated, so the true effect is known. It is one point seven five conversion points. "
          "Comparing treated and control regions after launch gets the sign wrong. "
          "Before and after in the treated regions takes credit for the market. "
          "Difference-in-differences subtracts the control regions' change, and lands at one point seven eight.",
          comparisons,
          caption="This data is simulated, so the true effect is known. It is 1.75 conversion points. "
                  "Comparing treated and control regions after launch gets the sign wrong. "
                  "Before and after in the treated regions takes credit for the market. "
                  "Difference-in-differences subtracts the control regions' change, and lands at 1.78."),
    Scene("It works by assuming parallel trends. "
          "The dotted orange line is the control path, shifted to match the rollout regions before launch. "
          "Here it tracks the dashed line, the true path without the plan. On your own data you only get the orange line.",
          paths),
    Scene("So break the assumption. Give the rollout regions a small trend of their own. "
          "The estimate is now 29 percent too high, and none of the eleven pre-launch intervals flags it.",
          break_trends,
          caption="So break the assumption. Give the rollout regions a small trend of their own. "
                  "The estimate is now 29% too high, and none of the 11 pre-launch intervals flags it."),
    Scene("Next you fit the same design as a Bayesian model, with region and month effects. "
          "The diagnostics pass. The posterior mean is one point eight, "
          "with an 89 percent interval from one point six three to one point nine seven.",
          bayes_did,
          caption="Next you fit the same design as a Bayesian model, with region and month effects. "
                  "The diagnostics pass. The posterior mean is 1.80, with an 89% interval from 1.63 to 1.97."),
    Scene("Real rollouts happen in waves, and the usual two-way fixed effects regression breaks. "
          "It reports two point five four, when the truth is three point six six.",
          staggered,
          caption="Real rollouts happen in waves, and the usual two-way fixed effects regression breaks. "
                  "It reports 2.54, when the truth is 3.66."),
    Scene("The demo shows the same bias, 31 percent too low. "
          "Make every cohort's effect equal and constant, and it shrinks to 5 percent. "
          "When effects differ, you estimate each cohort and month separately, and average them yourself.",
          staggered_fix,
          caption="The demo shows the same bias, 31% too low. "
                  "Make every cohort's effect equal and constant, and it shrinks to 5%. "
                  "When effects differ, you estimate each cohort and month separately, and average them yourself."),
    Scene("Then a single treated region, London. "
          "Difference-in-differences puts the effect on new revenue at 288 thousand dollars. The truth is 147.",
          synthetic,
          caption="Then a single treated region, London. "
                  "Difference-in-differences puts the effect on new ARR at $288k. The truth is $147k."),
    Scene("A synthetic control builds London's missing path from a weighted mix of other regions. "
          "It tracks London before launch, then the paths separate. "
          "The estimate is 145 thousand, with an interval from 123 to 167.",
          synthetic_result,
          caption="A synthetic control builds London's missing path from a weighted mix of other regions. "
                  "It tracks London before launch, then the paths separate. "
                  "The estimate is $145k, with an interval from 123 to 167."),
    Scene("The last case is real N F L data. Six teams changed head coach mid-season in 2022 and 2023. "
          "Offenses dip just before a firing, by about zero point one nine E P A per play. "
          "With the dip in the model, the average effect is slightly negative, and its interval spans zero.",
          nfl,
          caption="The last case is real NFL data. Six teams changed head coach mid-season in 2022 and 2023. "
                  "Offenses dip just before a firing, by about 0.19 EPA per play. "
                  "With the dip in the model, the average effect is slightly negative, and its interval spans zero."),
    Scene("Then it is your turn. Exercise three asks for a clean comparison inside the staggered rollout. "
          "The first cohort, against regions that never got the plan. The checker confirms the answer.",
          exercise),
    Scene("Next, module eight covers three more designs for unmeasured confounding. "
          "Instruments, regression discontinuities, and the front door.", recap),
]

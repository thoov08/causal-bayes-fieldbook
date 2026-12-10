"""Demo for module 10: marketing mix models and incrementality."""
from pathlib import Path

from make import Scene

NOTEBOOK = "10_mmm_incrementality.py"
TITLE = "Module 10 · Marketing mix models and incrementality"
SUBTITLE = "What did marketing spend actually create?"
# Text that only a finished run produces: the budget view and the last exercise checker both need all four fits.
READY = ["P(new mix beats old)", "Exercise 5: Not attempted yet"]
READY_TIMEOUT = 400

# Fold the long plotting cells and the checker cells, so each control sits next to its result.
HIDE = ["def data_picture", "def spreadsheet_regression", "def identification_table", "transform_channel = mo.ui.dropdown",
        "def geometric_adstock", "def transform_view", "def mmm_ppc", "def roas_table", "Paid search is over-credited",
        "def geo_picture", "def did_results", "def roas_forest", "final_roas_table = ", "budget_from = mo.ui.dropdown",
        "def shift_multipliers", "def budget_view", "ck.check."]

# marimo restores the previous session's outputs when it reopens the working copy, and those stale
# outputs would satisfy READY before anything has run. Start from a clean copy every time.
(Path(__file__).resolve().parents[1] / ".work" / "__marimo__" / "session" / f"{NOTEBOOK}.json").unlink(missing_ok=True)


def area(s, text):
    """The whole rendered output that contains `text` (for reaching its figure or table)."""
    return s.page.locator(".output-area").filter(has_text=text).first


def control(s, label):
    """The visible part of a slider or dropdown. The marimo-* wrapper itself has no box to scroll to."""
    return s.page.locator("marimo-slider, marimo-dropdown").filter(has_text=label).locator("[role=slider], select").first


def stat(s, label):
    """A stat tile, found by its exact label. A loose match can land on a slider label far up the page."""
    return s.page.locator(".output-area").get_by_text(label, exact=True).first


async def prewarm(s):
    """Runs behind the title card. marimo mounts editors and outputs lazily as they near the window, which
    shifts everything below them. Walk the page once so that later scrolls land where they aim."""
    y, height = 0, 1
    while y < height:
        height = await s.page.evaluate("y => { const a = document.getElementById('App'); a.scrollTo(0, y); return a.scrollHeight; }", y)
        await s.wait(0.08)
        y += 650
    await s.page.evaluate("() => document.getElementById('App').scrollTo(0, 0)")


async def go(s, target, top=90):
    """s.show, repeated until the target really sits `top` pixels from the top of the window."""
    loc = s.heading(target) if isinstance(target, str) else target
    await s.show(loc, top=top)
    for _ in range(4):
        box = await loc.bounding_box()
        if box is None or abs(box["y"] - top) < 8:
            break
        await s.show(loc, top=top, settle=0.6)


async def gone(s, within, text):
    """Wait until a value shown in the output containing `within` has been replaced, after a control moved."""
    await area(s, within).get_by_text(text, exact=True).first.wait_for(state="detached", timeout=90_000)


async def regression(s):
    await go(s, s.out("The spreadsheet version."), top=90)
    table = area(s, "The spreadsheet version.")
    await s.wait(4.5)
    await s.point(table.get_by_text("true ROAS").first)
    await s.wait(5)
    await s.point(table.get_by_text("events", exact=True).first)
    await s.wait(5)


async def dag(s):
    fig = s.cell("ck.dags.draw").locator(".output-area img").first
    await go(s, fig, top=20)
    await s.point(fig, dx=0.5, dy=0.92)
    await s.wait(11)


async def transforms(s):
    await go(s, control(s, "Adstock decay"), top=70)
    await s.wait(8)
    await s.point(stat(s, "Effect landing in the week of spend"), dy=1.8)
    await s.wait(5)


async def transforms_decay(s):
    await s.slide("Adstock decay", 5, pause=0.5)
    await gone(s, "Carry-over half-life", "41%")
    await s.point(stat(s, "Carry-over half-life"), dy=1.8)
    await s.wait(5)


async def model1(s):
    await go(s, s.out("Max R-hat"), top=200)
    await s.point(s.out("Max R-hat"))
    await s.wait(5.5)
    await go(s, s.out("Paid search is over-credited"), top=330)
    await s.point(s.out("Paid search is over-credited"))
    await s.wait(7)


async def geo(s):
    await go(s, s.out("Pre-period gap between the groups"), top=420)
    await s.wait(6.5)
    await go(s, s.out("Experimental ROAS of paid search"), top=250)
    await s.point(stat(s, "Experimental ROAS of paid search"), dy=1.8)
    await s.wait(3.5)
    await s.point(stat(s, "True ROAS in the test"), dy=1.8)
    await s.wait(3)


async def forest(s):
    await go(s, s.out("Posterior mean and 89% interval of each channel"), top=400)
    fig = area(s, "Posterior mean and 89% interval of each channel").locator("img").first
    await s.wait(3.5)
    await s.point(fig, dx=0.29, dy=0.17)
    await s.wait(3)
    await s.point(fig, dx=0.23, dy=0.38)
    await s.wait(3)
    await s.point(fig, dx=0.22, dy=0.60)
    await s.wait(3)


async def budget(s):
    await go(s, control(s, "Share of the source channel"), top=70)
    await s.wait(5.5)
    await s.point(stat(s, "P(new mix beats old)"), dy=1.8)
    await s.wait(6)
    await s.point(stat(s, "True change"), dx=1.4, dy=1.8)
    await s.wait(4.5)


async def budget_far(s):
    thumb = control(s, "Share of the source channel")
    await s.point(thumb)
    await thumb.focus()
    await s.wait(0.4)
    await s.page.keyboard.press("End")             # one jump to 60%: a single re-run of the budget cell
    await gone(s, "P(new mix beats old)", "98%")
    await s.wait(0.8)
    await go(s, stat(s, "Expected change in pipeline"), top=60)
    await s.point(stat(s, "Expected change in pipeline"), dy=1.8)
    await s.wait(4.5)
    await s.point(stat(s, "True change"), dx=1.4, dy=1.8)
    await s.wait(3.5)
    await s.point(s.out("Extrapolation."))
    await s.wait(4.5)


async def exercise(s):
    await go(s, "Exercise 2", top=60)
    await s.wait(4)
    await s.fill_blank("ex2_branded_search_valid", "False")
    await s.until("Exercise 2: Correct")
    await s.point(s.out("Exercise 2:"))
    await s.wait(5.5)


async def recap(s):
    await go(s, "Recap", top=110)
    await s.point(s.out("Module 11 climbs to rung 3"), dx=0.02, dy=1.6)
    await s.wait(3)


SCENES = [
    Scene("Module ten asks what marketing spend actually created. "
          "The tool is a marketing mix model, built by hand in pie M C, and checked against an experiment.", prewarm,
          title_card=True,
          caption="Module ten asks what marketing spend actually created. "
                  "The tool is a marketing mix model, built by hand in PyMC, and checked against an experiment."),
    Scene("Start with the spreadsheet version, a regression of weekly pipeline on weekly spend. "
          "The data is simulated, so the true return per dollar is in the last column. "
          "Events gets zero point two six, against a true one point six five.", regression,
          caption="Start with the spreadsheet version, a regression of weekly pipeline on weekly spend. "
                  "The data is simulated, so the true return per dollar is in the last column. "
                  "Events gets 0.26, against a true 1.65."),
    Scene("A marketing mix model is a causal model, so draw its DAG. "
          "Demand has no column in the data, and it moves both paid search spend and pipeline. "
          "So the effect of paid search is confounded.", dag),
    Scene("Two transforms carry the marketing theory. "
          "Adstock spreads spend over the following weeks, and saturation gives diminishing returns. "
          "For events, with these settings, forty one percent of the effect lands in the week of spend.", transforms,
          caption="Two transforms carry the marketing theory. "
                  "Adstock spreads spend over the following weeks, and saturation gives diminishing returns. "
                  "For events, with these settings, 41% of the effect lands in the week of spend."),
    Scene("Raise the decay, and the lumpy event spend turns into a slow wave. The half life is now more than four weeks.",
          transforms_decay),
    Scene("Model one has both transforms and no control for demand. "
          "It passes the diagnostics, and the posterior predictive check. "
          "But it puts the return of paid search at seven, and the truth is three point two. "
          "Diagnostics and fit cannot see confounding.", model1,
          caption="Model one has both transforms and no control for demand. "
                  "It passes the diagnostics, and the posterior predictive check. "
                  "But it puts the return of paid search at 7.0, and the truth is 3.2. "
                  "Diagnostics and fit cannot see confounding."),
    Scene("One fix is an experiment. Paid search was switched off in six randomly chosen regions. "
          "The lift test puts the return at three point one, close to the true three point six.", geo,
          caption="One fix is an experiment. Paid search was switched off in six randomly chosen regions. "
                  "The lift test puts the return at 3.1, close to the true 3.6."),
    Scene("Here are four models side by side, with the truth as a dashed line. Model one is confidently wrong about search. "
          "A demand proxy moves it most of the way. The lift test pins it down.", forest),
    Scene("The last step is the budget decision. Move twenty percent of the events budget to search. "
          "The model gives a ninety eight percent chance that the new mix beats the old one. "
          "In the simulated truth the move does help, by less than the model expects.", budget,
          caption="The last step is the budget decision. Move twenty percent of the events budget to search. "
                  "The model gives a 98% chance that the new mix beats the old one. "
                  "In the simulated truth the move does help, by less than the model expects."),
    Scene("Push the move to sixty percent. "
          "The model now expects a gain of one point four million dollars. "
          "The simulated truth is seventy nine thousand. "
          "The warning says why. Most weeks of search spend are now above anything in the data.", budget_far,
          caption="Push the move to sixty percent. "
                  "The model now expects a gain of $1.4M. "
                  "The simulated truth is $79k. "
                  "The warning says why. Most weeks of search spend are now above anything in the data."),
    Scene("Then it is your turn. Is the company's own branded search volume a valid control? "
          "No. Social and event spend raise it, so it is a mediator. The checker explains why.", exercise),
    Scene("Next, module eleven climbs to rung three. Counterfactuals for a single account, or a single play.", recap),
]

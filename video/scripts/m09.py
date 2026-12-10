"""Demo for module 9: heterogeneous effects and uplift."""
from pathlib import Path

from make import Scene

NOTEBOOK = "09_heterogeneous_effects_uplift.py"
TITLE = "Module 9 · Heterogeneous effects and uplift"
SUBTITLE = "Which deals should get the executive-sponsor play?"
# Text that only a finished run produces. All three sit below the MCMC fits in the dependency graph.
READY = ["Calibration slope", "RMSE against the true per-rep effect", "Exercise 5: Not attempted yet"]
READY_TIMEOUT = 400

# Fold the long plotting cells and the checker cells, so each control sits next to its result.
HIDE = ["naive_gap = ", "def effect_picture", "stratum_segment = mo.ui.dropdown", "propensity_fit = ", "def stratum_view",
        "def ranking_demo", "def cate_table", "def policy_view", "ck.check."]

# marimo restores the previous session's outputs when it reopens the working copy, and those stale
# outputs would satisfy READY before anything has run. Start from a clean copy every time.
(Path(__file__).resolve().parents[1] / ".work" / "__marimo__" / "session" / f"{NOTEBOOK}.json").unlink(missing_ok=True)


def area(s, text):
    """The whole rendered output that contains `text` (for reaching its figure or table)."""
    return s.page.locator(".output-area").filter(has_text=text).first


def control(s, label):
    """The visible part of a slider or dropdown. The marimo-* wrapper itself has no box to scroll to."""
    return s.page.locator("marimo-slider, marimo-dropdown").filter(has_text=label).locator("[role=slider], select").first


def stat(s, label, within=None):
    """A stat tile, found by its exact label, optionally inside the output that contains `within`.
    A loose match can land on the same words far up the page, and the pointer then leaves the window."""
    scope = area(s, within) if within else s.page.locator(".output-area")
    return scope.get_by_text(label, exact=True).first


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


async def dashboard(s):
    await go(s, s.out("Rung 1: win-rate gap"), top=150)
    await s.point(s.out("+15.8%"), dy=1.75)
    await s.wait(4.5)
    await s.point(s.out("+5.5%"), dy=1.75)
    await s.wait(5.5)
    await s.point(s.out("36%"), dy=1.75)
    await s.wait(2.5)


async def picture(s):
    await go(s, s.out("The naive gap is about three times"), top=520)
    fig = area(s, "The naive gap is about three times").locator("img").first
    await s.wait(1.5)
    await s.point(fig, dx=0.87, dy=0.2)
    await s.wait(5)
    await s.point(fig, dx=0.61, dy=0.78)
    await s.wait(4)


async def stratum(s):
    await go(s, control(s, "Segment"), top=70)
    await s.wait(4.5)
    await s.point(stat(s, "Treated deals in stratum"), dy=1.6)
    await s.wait(5)


async def stratum_enterprise(s):
    await s.choose("Segment", "Enterprise")
    await s.wait(0.8)
    await s.choose("Engagement", "High third")
    await gone(s, "Treated deals in stratum", "102")
    await s.point(stat(s, "Treated deals in stratum"), dy=1.6)
    await s.wait(4)


async def ranking(s):
    await go(s, control(s, "Share of deals that get the play"), top=110)
    await s.wait(4.5)
    await s.point(stat(s, "Rank by win probability"), dy=1.8)
    await s.wait(6)
    await s.point(stat(s, "Rank by estimated uplift"), dy=1.8)
    await s.wait(3.5)


async def ranking_curve(s):
    fig = area(s, "Curves use the simulator").locator("img").first
    await go(s, fig, top=30)
    await s.point(fig, dx=0.45, dy=0.2)
    await s.wait(7)


async def diagnostics(s):
    await go(s, s.out("Max R-hat"), top=260)
    await s.wait(3)
    await s.point(s.out("Max R-hat"))
    await s.wait(6)


async def cates(s):
    await go(s, s.out("Effect of the play on win probability, by subgroup"), top=90)
    table = area(s, "Effect of the play on win probability, by subgroup")
    await s.wait(2)
    await s.point(table.get_by_text("Enterprise", exact=True).first)
    await s.wait(4)
    await s.point(s.out("SMB, no competitor"))
    await s.wait(9.5)


async def policy(s):
    await go(s, control(s, "Treat if P(net gain"), top=110)
    await s.wait(7)
    await s.point(stat(s, "Deals that get the play", within="P(beats treating every deal)"), dx=0.8, dy=1.8)
    await s.wait(5)
    await s.point(stat(s, "Expected policy value", within="P(beats treating every deal)"), dy=1.8)
    await s.wait(4)


async def policy_cost(s):
    thumb = control(s, "Cost per use of the play")
    await s.point(thumb)
    await thumb.focus()
    await s.wait(0.4)
    await s.page.keyboard.press("PageUp")          # one jump of ten steps: a single re-run of the policy cell
    await gone(s, "Deals that get the play", "1,538")
    await go(s, thumb, top=110)                    # the re-rendered output can nudge the page
    await s.point(stat(s, "Deals that get the play", within="P(beats treating every deal)"), dx=0.8, dy=1.8)
    await s.wait(5)


async def exercise(s):
    await go(s, "Exercise 2", top=110)
    await s.wait(5)
    await s.fill_blank("ex2_bad_subgroup", '"booked_acv"')
    await s.until("Exercise 2: Correct")
    await s.point(s.out("Exercise 2:"))
    await s.wait(5)


async def recap(s):
    await go(s, "Recap", top=110)
    await s.point(s.out("Module 10 moves from deals to dollars"), dx=0.02, dy=1.6)
    await s.wait(3)


SCENES = [
    Scene("Module nine is about targeting. Northwind has an executive sponsor play that costs money every time it is used. "
          "Which deals should get it?", prewarm, title_card=True),
    Scene("The dashboard says deals that got the play win about sixteen points more often. "
          "This data is simulated, so we know the true average effect. It is five and a half points. "
          "And for thirty six percent of deals, the play would hurt.", dashboard,
          caption="The dashboard says deals that got the play win about 16 points more often. "
                  "This data is simulated, so we know the true average effect. It is 5.5 points. "
                  "And for 36% of deals, the play would hurt."),
    Scene("The average hides the part that matters. The play helps most on Enterprise deals with a competitor in them. "
          "On small deals with no competitor, the true effect is negative.", picture),
    Scene("An effect for a subgroup needs treated and untreated deals inside that subgroup. "
          "Among small deals with a cold buyer, only one hundred and two got the play.", stratum,
          caption="An effect for a subgroup needs treated and untreated deals inside that subgroup. "
                  "Among SMB deals with a cold buyer, only 102 got the play."),
    Scene("Switch to well engaged Enterprise deals. Now both groups are large enough to compare.", stratum_enterprise),
    Scene("The tempting policy is to give the play to the deals most likely to win. "
          "With a quarter of deals treated, that ranking loses seventy three wins. It does worse than picking deals at random. "
          "Ranking by estimated uplift gains two hundred twenty four.", ranking,
          caption="The tempting policy is to give the play to the deals most likely to win. "
                  "With a quarter of deals treated, that ranking loses 73 wins. It does worse than picking deals at random. "
                  "Ranking by estimated uplift gains 224."),
    Scene("The curves show every budget at once. The uplift ranking rises, peaks, and comes back down. "
          "The peak says where to stop.", ranking_curve),
    Scene("For a decision you need uncertainty, so the module fits a Bayesian model in pie M C. "
          "It has to pass the diagnostics gate. No divergences, and R hat below one point zero one.", diagnostics,
          caption="For a decision you need uncertainty, so the module fits a Bayesian model in PyMC. "
                  "It has to pass the diagnostics gate. No divergences, and R-hat below 1.01."),
    Scene("The posterior finds the sign change. Enterprise deals gain about twenty points. "
          "Small deals with no competitor lose more than thirteen, and the model is sure that effect is negative. "
          "The truth column is there because the data is simulated.", cates,
          caption="The posterior finds the sign change. Enterprise deals gain about 20 points. "
                  "SMB deals with no competitor lose more than 13, and the model is sure that effect is negative. "
                  "The truth column is there because the data is simulated."),
    Scene("A posterior turns into a policy. Treat a deal when the probability of a net gain clears your threshold. "
          "At the real cost, one thousand five hundred thirty eight of four thousand deals get the play. "
          "The policy is worth thirty eight and a half million dollars, with an interval underneath.", policy,
          caption="A posterior turns into a policy. Treat a deal when the probability of a net gain clears your threshold. "
                  "At the real cost, 1,538 of 4,000 deals get the play. "
                  "The policy is worth $38.5M, with an interval underneath."),
    Scene("Triple the cost of the play, and only one thousand and twelve deals still qualify.", policy_cost,
          caption="Triple the cost of the play, and only 1,012 deals still qualify."),
    Scene("Then it is your turn. Exercise two asks which subgroup definition is not allowed. "
          "Booked A C V is zero for every lost deal, so the play itself affects it. The checker agrees.", exercise,
          caption="Then it is your turn. Exercise two asks which subgroup definition is not allowed. "
                  "Booked ACV is zero for every lost deal, so the play itself affects it. The checker agrees."),
    Scene("Next, module ten moves from deals to dollars of spend, with a marketing mix model and a lift test.", recap),
]

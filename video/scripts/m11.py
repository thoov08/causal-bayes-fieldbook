"""Demo for module 11: structural causal models and counterfactuals."""
from pathlib import Path

from make import Scene

NOTEBOOK = "11_scm_counterfactuals.py"
TITLE = "Module 11 · Structural causal models and counterfactuals"
SUBTITLE = "Acme churned without onboarding. Would it have renewed with it?"
# Text that only a finished run produces: these outputs sit below the model fit and the abduction step.
READY = ["Rung 3: P(Acme would have renewed)", "The three scores do not agree", "Exercise 3: Not attempted yet",
         "Exercise 5: Not attempted yet"]
READY_TIMEOUT = 400

# Fold the long plotting cells and the checker cells, so each control sits next to its result.
HIDE = ["def response_demo", "def gaussian_demo", "def abduction_figure", "def calibration_view", "def coupling_view",
        "def regret_view", "regret_inputs = {", "ck.check."]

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


async def to_bottom(s, loc):
    """marimo caps the height of a long output and scrolls it in place. Scroll the box that holds `loc` to its end."""
    await loc.evaluate(
        """el => { let p = el;
             while (p && !(p.id && p.id.startsWith('output-'))) p = p.parentElement || (p.getRootNode() && p.getRootNode().host);
             if (p) p.scrollTo({top: p.scrollHeight, behavior: 'smooth'}); }""")
    await s.wait(1.2)


async def query(s):
    await go(s, "1. The query", top=70)
    table = area(s, "The rung-3 query has a hypothetical part")      # the same sentence also opens the notebook
    await s.point(table.get_by_text("What share of accounts like Acme renew if onboarded?").first)
    await s.wait(4)
    await s.point(table.get_by_text("Acme was not onboarded and churned").first)
    await s.wait(6)


async def types(s):
    await go(s, control(s, "Share hurt"), top=110)
    await s.wait(7.5)
    await s.point(s.out("Share hurt ="))
    await s.wait(7)


async def types_hurt(s):
    fig = area(s, "Share hurt =").locator("img").first
    await s.slide("Share hurt", 20, pause=0.2)
    await gone(s, "Share hurt =", "0.50")
    await s.point(fig, dx=0.17, dy=0.5)
    await s.wait(2)
    await s.point(s.out("Share hurt ="))
    await s.wait(2.5)


async def gauss(s):
    await go(s, control(s, "Correlation of the noise"), top=110)
    await s.wait(9)
    await s.point(s.out("Counterfactual: mean"))
    await s.wait(5)


async def gauss_rho(s):
    await s.slide("Correlation of the noise", -20, pause=0.3)
    await s.wait(1)
    await s.point(s.out("Counterfactual: mean"))
    await s.wait(2.5)


async def abduction(s):
    await go(s, s.out("Diagnostics for the abduction step"), top=40)
    await s.wait(3)
    await s.point(area(s, "Diagnostics for the abduction step").get_by_text("Max R-hat").first)
    await s.wait(6.5)


async def abduction_answer(s):
    await to_bottom(s, stat(s, "Rung 3: P(Acme would have renewed)"))
    await go(s, stat(s, "Rung 3: P(Acme would have renewed)"), top=300)
    await s.wait(1)
    await s.point(stat(s, "Rung 2: P(renew | do(onboard))"), dy=1.8)
    await s.wait(4.5)
    await s.point(stat(s, "Rung 3: P(Acme would have renewed)"), dy=1.8)
    await s.wait(5.5)


async def jets(s):
    await go(s, s.out("Week 1, 2019. Jets against Bills."), top=70)
    await s.point(s.out("Week 1, 2019. Jets against Bills."))
    await s.wait(7)


async def regret(s):
    await go(s, control(s, "Share of rest-of-game luck"), top=110)
    await s.point(stat(s, "Decision regret (rung 2)"), dy=1.8)
    await s.wait(6)
    await s.point(stat(s, "Outcome counterfactual (rung 3)"), dy=1.8)
    await s.wait(7)


async def regret_fresh(s):
    await s.slide("Share of rest-of-game luck", -10, pause=0.4)
    await gone(s, "Outcome counterfactual (rung 3)", "0.39")
    await s.point(stat(s, "Outcome counterfactual (rung 3)"), dy=1.8)
    await s.wait(6)


async def exercise(s):
    await go(s, "Exercise 1", top=110)
    await s.wait(5)
    await s.fill_blank("ex1_ps", "(0.60 - 0.30) / (1 - 0.30)")
    await s.until("Exercise 1: Correct")
    await s.point(s.out("Exercise 1:"))
    await s.wait(3)


async def recap(s):
    await go(s, "Recap", top=110)
    await s.point(s.out("Module 12 takes the untestable assumptions"), dx=0.02, dy=1.6)
    await s.wait(3)


SCENES = [
    Scene("Module eleven is about one account, after the fact. Acme was not onboarded, and it churned. "
          "Would it have renewed if we had onboarded it?", prewarm, title_card=True),
    Scene("Rung two asks what share of accounts like Acme renew if onboarded. "
          "Rung three asks about Acme itself, given what actually happened. That is a counterfactual.", query),
    Scene("Start with a perfect experiment. Forty percent of units succeed untreated, and seventy percent succeed treated. "
          "If the treatment hurts nobody, a unit that failed untreated would have succeeded under treatment "
          "with probability one half.", types,
          caption="Start with a perfect experiment. 40% of units succeed untreated, and 70% succeed treated. "
                  "If the treatment hurts nobody, a unit that failed untreated would have succeeded under treatment "
                  "with probability 0.50."),
    Scene("Now let the treatment hurt some units. The experiment on the left does not move. "
          "The counterfactual answer goes all the way to one.", types_hurt),
    Scene("A structural causal model, or S C M, makes the mechanism explicit. "
          "Each outcome is a function of its causes and its own noise. "
          "With one noise term shared across worlds, the counterfactual is a single point.", gauss,
          caption="A structural causal model, or SCM, makes the mechanism explicit. "
                  "Each outcome is a function of its causes and its own noise. "
                  "With one noise term shared across worlds, the counterfactual is a single point."),
    Scene("Lower the correlation of the noise, and the point becomes a distribution. "
          "At zero, what happened tells you nothing, and rung three collapses to rung two.", gauss_rho),
    Scene("Now Acme. The accounts are simulated. In pie M C, abduction conditions on what happened and samples Acme's noise. "
          "It is an ordinary posterior, so it gets the same diagnostics.", abduction,
          caption="Now Acme. The accounts are simulated. In PyMC, abduction conditions on what happened and samples Acme's noise. "
                  "It is an ordinary posterior, so it gets the same diagnostics."),
    Scene("Then action and prediction. An account like Acme renews with onboarding about seventy percent of the time. "
          "Acme itself would have renewed with probability about one third. "
          "It churned, so we know it was one of the reluctant ones.", abduction_answer),
    Scene("The module ends on a real N F L play. The Jets lead by six, punt on fourth and two, and lose.", jets,
          caption="The module ends on a real NFL play. The Jets lead by six, punt on fourth and two, and lose."),
    Scene("Going for it was worth about four points before the snap. That is decision regret, and it is rung two. "
          "Would they have won this game? If all of their bad luck follows them, the probability is zero point three nine.",
          regret,
          caption="Going for it was worth about four points before the snap. That is decision regret, and it is rung two. "
                  "Would they have won this game? If all of their bad luck follows them, the probability is 0.39."),
    Scene("If none of the luck carries over, it is zero point eight six. "
          "The data cannot tell you which is right, so report the range.", regret_fresh,
          caption="If none of the luck carries over, it is 0.86. "
                  "The data cannot tell you which is right, so report the range."),
    Scene("Then it is your turn. Exercise one gives two numbers from an experiment and asks for a counterfactual. "
          "Under monotonicity it is one line. The checker confirms it.", exercise),
    Scene("Next, module twelve takes the untestable assumptions from the whole course and turns them into sensitivity analyses.",
          recap),
]

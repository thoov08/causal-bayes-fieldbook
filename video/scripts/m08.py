"""Demo for module 8: instruments, discontinuities and the front door."""
import os

from make import Scene

NOTEBOOK = "08_iv_rd_frontdoor.py"
TITLE = "Module 8 · Instruments, discontinuities and the front door"
SUBTITLE = "Three designs for a confounder you cannot measure"
READY = ["Exercise 6: Not attempted yet"]      # the last checker; only a finished run renders it
READY_TIMEOUT = 400

# Fold the long plotting and model cells, so each control sits next to its result.
HIDE = ["ck.check.", "iv_naive =", "def iv_ppc_figure", "def iv_posterior_view", "def weak_instrument_demo",
        "rd_naive =", "def rd_local_linear", "def rd_demo", "fd_naive =", "def frontdoor_plugin",
        "def wald_estimate", "def complier_profile", "weak_strength = mo.ui.slider", "rd_bandwidth = mo.ui.slider"]

DEBUG = os.environ.get("DEMO_DEBUG")


async def snap(s, name):
    """Save a mid-scene still while authoring (DEMO_DEBUG=dir). Does nothing in a normal recording."""
    if DEBUG:
        await s.page.screenshot(path=f"{DEBUG}/m08_{name}.png")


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
    """A mo.stat label inside one cell's output (the same words also appear in tables elsewhere)."""
    return s.cell(cell_text).locator(".output-area").get_by_text(label).first


def slider(s, label):
    """The slider handle. The marimo-slider host element has no box of its own to scroll to."""
    return s.page.locator("marimo-slider").filter(has_text=label).locator("[role=slider]").first


async def shrink(s, cell_text, percent):
    """Draw one cell's figure narrower, so the controls, the numbers and the plot fit on one screen."""
    await s.page.evaluate("""() => { if (!document.getElementById('demo-shrink')) {
        const css = document.createElement('style'); css.id = 'demo-shrink';
        css.textContent = '[data-demo-shrink] .output-area img{max-width:var(--demo-shrink) !important}';
        document.head.appendChild(css); } }""")
    await s.cell(cell_text).evaluate("(el, pct) => { el.setAttribute('data-demo-shrink', ''); "
                                     "el.style.setProperty('--demo-shrink', pct + '%'); }", percent)


async def iv_naive(s):
    cell = "iv_naive ="
    await go(s, "2. Instrumental variables: the workshop nudge", top=60)
    await s.point(stat(s, cell, "Known only in simulation"), dy=1.6)
    await s.wait(4.0)
    await s.point(stat(s, cell, "Attendees minus non-attendees"), dy=-1.2)
    await s.wait(5.0)
    await s.point(s.out("The design."), dx=3.0)
    await s.wait(3.5)
    await snap(s, "ivnaive")


async def iv_dag(s):
    fig = s.cell("m08_quasi.IV_DAG").locator(".output-area img").first
    await go(s, fig, top=60)
    await s.point(fig, dx=0.14, dy=0.52)
    await s.wait(1.5)
    await s.point(fig, dx=0.38, dy=0.52)
    await s.wait(3.0)
    await snap(s, "ivdag")


async def iv_posterior(s):
    fig = s.cell("def iv_posterior_view").locator(".output-area img").first
    await go(s, fig, top=30)
    await s.point(s.out("Posterior."), dx=1.5)
    await s.wait(9)
    await s.point(fig, dx=0.52, dy=0.3)
    await s.wait(2.0)
    await s.point(fig, dx=0.93, dy=0.3)
    await s.wait(2.5)
    await snap(s, "ivpost")


async def weak(s):
    cell = "def weak_instrument_demo"
    await shrink(s, cell, 70)
    await go(s, slider(s, "Instrument strength"), top=70)
    await s.wait(2.0)
    await s.slide("Instrument strength", -45, pause=0.05)
    await s.wait(0.8)
    await s.point(stat(s, cell, "First-stage F"), dy=-1.2)
    await s.wait(2.5)
    await s.point(stat(s, cell, "89% interval"), dy=-1.2)
    await s.wait(2.5)
    await snap(s, "weak1")
    await go(s, s.out("Unusable here."), top=540)
    await s.point(s.out("Unusable here."))
    await s.wait(2.5)
    await snap(s, "weak2")


async def exclusion(s):
    cell = "def weak_instrument_demo"
    await go(s, slider(s, "Instrument strength"), top=70)
    await s.slide("Instrument strength", 45, pause=0.04)
    await s.slide("Exclusion violation", 4, pause=0.4)
    await s.wait(1.0)
    await s.point(stat(s, cell, "89% interval"), dy=-1.2)
    await s.wait(3)
    await s.point(stat(s, cell, "True LATE"), dy=1.6)
    await s.wait(3.5)
    await snap(s, "excl")


async def rd_intro(s):
    cell = "rd_naive ="
    await go(s, "3. Regression discontinuity: the lead-score threshold", top=60)
    await s.wait(4.0)
    await s.point(stat(s, cell, "Contacted minus not contacted"), dy=-1.2)
    await s.wait(3.5)
    await s.point(stat(s, cell, "True effect at score 60"), dy=-1.2)
    await s.wait(3)
    await snap(s, "rd0")


async def rd_demo(s):
    cell = "def rd_demo"
    await shrink(s, cell, 80)
    await go(s, slider(s, "Bandwidth h"), top=45)
    fig = s.cell(cell).locator(".output-area img").first
    await s.point(fig, dx=0.3, dy=0.5)
    await s.wait(2)
    await s.wait(1.5)
    await s.point(stat(s, cell, "Estimated jump at 60"), dy=-1.2)
    await s.wait(4)
    await snap(s, "rd1")


async def rd_sorting(s):
    cell = "def rd_demo"
    await s.slide("Share of favourite leads", 4, pause=0.5)
    await s.wait(1.0)
    await s.point(stat(s, cell, "Estimated jump at 60"), dy=-1.2)
    await s.wait(3)
    await s.point(stat(s, cell, "Density ratio, above / below"), dy=-1.2)
    await s.wait(4)
    await snap(s, "rd2")


async def frontdoor(s):
    cell = "fd_naive ="
    await go(s, "4. The front door: a webinar that works through one feature", top=60)
    await s.wait(1.5)
    await go(s, stat(s, cell, "Attended minus did not"), top=100)
    await s.point(stat(s, cell, "Attended minus did not"), dy=-1.2)
    await s.wait(3.0)
    await s.point(stat(s, cell, "True average effect"), dy=-1.2)
    await s.wait(1.5)
    fig = s.cell(cell).locator(".output-area img").first
    await s.point(fig, dx=0.5, dy=0.86)
    await s.wait(3)
    await snap(s, "fd0")


async def frontdoor_table(s):
    await go(s, s.out("Step 1: webinar → activation"), top=230)
    await s.point(s.out("Step 1: webinar → activation"))
    await s.wait(1.0)
    await s.point(s.out("Step 2: activation → expansion"))
    await s.wait(1.0)
    await s.point(s.out("Step 3: product = front-door estimate"))
    await s.wait(4)
    await snap(s, "fd1")


async def exercise(s):
    await go(s, "Exercise 3", top=90)
    await s.wait(2.5)
    await s.fill_blank("ex3_rd_jump", "rd_local_linear(rd_leads, 6)[0]")
    await s.until("Exercise 3: Correct")
    await s.point(s.out("Exercise 3:"))
    await s.wait(3)


async def recap(s):
    await go(s, "Recap", top=60)
    await s.wait(1.5)
    await s.point(s.out("Module 9."), dx=0.02, dy=1.6)
    await s.wait(3)


SCENES = [
    Scene("Module eight covers three designs for a confounder you cannot measure. "
          "An instrument, a discontinuity, and the front door.", title_card=True),
    Scene("The work data in this module is simulated, so every case has an answer key. "
          "First, a workshop for trial users. "
          "Attendees convert about 31 points more often, but they are the leads who already meant to buy. "
          "So marketing emailed an invitation to a random half of the leads.", iv_naive),
    Scene("That email is the instrument. It moves attendance, and it reaches conversion no other way.", iv_dag),
    Scene("The Bayesian model puts the effect among compliers at zero point two zero four, "
          "with an 89 percent interval from zero point one five six to zero point two five two. "
          "The black line is the truth. The naive number, in orange, is far outside.", iv_posterior,
          caption="The Bayesian model puts the effect among compliers at 0.204, "
                  "with an 89% interval from 0.156 to 0.252. "
                  "The black line is the truth. The naive number, in orange, is far outside."),
    Scene("An instrument is only as good as its first stage. Make the email a tenth as persuasive. "
          "The first-stage F falls to 4, and the interval runs from minus zero point nine two to plus one point nine six. "
          "The design cannot answer the question, and the honest report says so.", weak,
          caption="An instrument is only as good as its first stage. Make the email a tenth as persuasive. "
                  "The first-stage F falls to 4, and the interval runs from -0.92 to +1.96. "
                  "The design cannot answer the question, and the honest report says so."),
    Scene("Now restore the email, and let it raise conversion directly by two points. "
          "The interval is tight again, from zero point two one to zero point three one. "
          "But the true value is zero point two, outside it, and nothing in the data warns you.", exclusion,
          caption="Now restore the email, and let it raise conversion directly by two points. "
                  "The interval is tight again, from 0.21 to 0.31. "
                  "But the true value is 0.20, outside it, and nothing in the data warns you."),
    Scene("The second design is a threshold. Leads with a score of 60 or more are routed to a sales rep. "
          "Contacted leads create opportunities about 26 points more often. "
          "The true effect at the cutoff is 12 points.", rd_intro),
    Scene("Fit a straight line on each side of the cutoff. The jump between them is the estimate. "
          "With honest scores it is zero point one two four, close to the truth.", rd_demo,
          caption="Fit a straight line on each side of the cutoff. The jump between them is the estimate. "
                  "With honest scores it is 0.124, close to the truth."),
    Scene("Then let reps bump their favourite leads over the line. "
          "The estimate climbs to zero point one seven nine, well above the truth. "
          "The density ratio of one point three six is the sign that someone is sorting.", rd_sorting,
          caption="Then let reps bump their favourite leads over the line. "
                  "The estimate climbs to 0.179, well above the truth. "
                  "The density ratio of 1.36 is the sign that someone is sorting."),
    Scene("The third case has no instrument and no cutoff. "
          "Webinar attendees expand by ten point six thousand dollars more. The true effect is four point three. "
          "But the webinar works through one thing, activating a feature.", frontdoor,
          caption="The third case has no instrument and no cutoff. "
                  "Webinar attendees expand by $10.6k more. The true effect is $4.3k. "
                  "But the webinar works through one thing, activating a feature."),
    Scene("So estimate the two steps separately and multiply them. "
          "The front-door estimate is four point two six, against a truth of four point three four.",
          frontdoor_table,
          caption="So estimate the two steps separately and multiply them. "
                  "The front-door estimate is 4.26, against a truth of 4.34."),
    Scene("Then it is your turn. Exercise three asks for your own discontinuity estimate, with a bandwidth of six points. "
          "The checker confirms the answer.", exercise),
    Scene("Next is module nine. The untestable assumptions named here come back in module twelve.", recap),
]

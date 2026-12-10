"""Demo for capstone B: a causal question in sports."""
from make import Scene

NOTEBOOK = "capstone_sports.py"
TITLE = "Capstone B · A causal question in sports"
SUBTITLE = "Three open projects, each with a baseline you are expected to improve"
READY = ["The posterior predictive check fails", "Project 1: Not attempted yet", "Rubric score"]
READY_TIMEOUT = 400

HIDE = ["ck.check.", "P_PASS = \"1", "mo.stop(project.value", "rubric_scores = mo.ui.array", "def rubric_total"]


async def go(s, target, top=90, hold=0.0):
    """Scroll to target, then correct once: outputs far down the page settle their height late."""
    await s.show(target, top=top, settle=1.0)
    await s.show(target, top=top, settle=0.5)
    if hold:
        await s.wait(hold)


async def expand(s):
    """marimo clips tall outputs in edit mode; open them all while the title card is up."""
    n = await s.page.evaluate("""() => { const b = [...document.querySelectorAll('[data-testid="expand-output-button"]')];
        b.forEach(el => el.click()); return b.length; }""")
    if not n:
        import sys
        html = await s.cell("Draft DAG.").evaluate("el => [...el.querySelectorAll('button')].map(b => b.outerHTML.slice(0, 200)).join('\\n')")
        sys.stderr.write("NO EXPAND BUTTONS\n" + html + "\n")


async def projects(s):
    await go(s, "Capstone B", top=40, hold=2)
    select = s.page.locator("marimo-dropdown").filter(has_text="Project").locator("select").first
    await go(s, select, top=150)
    await s.point(select)
    await s.wait(3)
    await s.point(s.out("Simulated, truth known"))
    await s.wait(4)
    await s.point(s.out("Where the difficulty is"))


async def query(s):
    await go(s, "Project 1 · Does passing on early downs cause more EPA?", top=30)
    await s.point(s.out("Query."))
    await s.wait(7)
    await s.point(s.out("44,478 plays"))


async def dag(s):
    img = s.cell("Draft DAG.").locator(".output-area img").first
    await go(s, img, top=20)
    await s.point(img, dx=0.3, dy=0.3)
    await s.wait(3)
    await go(s, s.out("Weakest link."), top=200)
    await s.point(s.out("Weakest link."))
    await s.wait(3)
    await s.point(s.out("The baseline below is therefore an adjusted association"), dx=0.02)


async def ladder(s):
    await go(s, s.out("Raw gap (the analyst's chart)"), top=200)
    await s.point(s.out("Raw gap (the analyst's chart)"))
    await s.wait(4)
    await s.point(s.out("+ offence and defence team-season effects"))


async def baseline(s):
    await go(s, s.out("Baseline model."), top=60)
    await s.point(s.out("Max R-hat"))
    await s.wait(2.5)
    await s.point(s.out("Dropback premium, EPA per play"), dy=1.6)


async def ppc(s):
    img = s.cell("The posterior predictive check fails").locator(".output-area img").first
    await go(s, img, top=60)
    await s.point(img, dx=0.5, dy=0.5)
    await s.wait(5)
    await s.point(s.out("The posterior predictive check fails"))


async def improve(s):
    await go(s, "What to improve, in rough order of value", top=30, hold=5)
    line = s.page.locator(".cm-line").filter(has_text="p1_improved, p1_improved_lo").first
    await go(s, line, top=260)
    await s.point(line, dx=0.2)
    await s.wait(2)
    await s.point(s.out("Project 1:"))


async def rubric(s):
    await go(s, "Self-grading rubric", top=30, hold=6)
    await go(s, s.out("Rubric score"), top=400)
    first = s.page.locator("marimo-dropdown").filter(has_text="Query stated as an estimand").locator("select").first
    await s.point(first)
    await s.wait(0.5)
    await first.select_option(label="2 · done and defensible")
    await s.wait(1.5)
    await s.point(s.out("Rubric score"), dy=1.6)


async def closing(s):
    await go(s, "Where this leaves you", top=80)
    await s.point(s.out("In all three, the baseline looked like an answer."), dx=0.02)


SCENES = [
    Scene("Capstone B is an open project in sports. Most of it runs on real N F L play by play.", expand, title_card=True,
          caption="Capstone B is an open project in sports. Most of it runs on real NFL play-by-play."),
    Scene("You pick one of three projects. "
          "Two use real N F L data, and one uses simulated P G A rounds where the truth is known. "
          "Each comes with a working baseline that you are expected to improve.", projects,
          caption="You pick one of three projects. "
                  "Two use real NFL data, and one uses simulated PGA rounds where the truth is known. "
                  "Each comes with a working baseline that you are expected to improve."),
    Scene("Project one asks whether passing on early downs causes more expected points added, or E P A. "
          "You get the query, the treatment, and about forty four thousand real plays.", query,
          caption="Project 1 asks whether passing on early downs causes more expected points added, or EPA. "
                  "You get the query, the treatment, and about 44,000 real plays."),
    Scene("You also get a draft DAG and its weakest link. "
          "The defensive look is an open backdoor path, so the baseline is an adjusted association.", dag),
    Scene("The raw gap is about a tenth of a point per play. "
          "Adjusting for situation and team quality does not shrink it, and that still does not make it causal.", ladder),
    Scene("The Bayesian baseline passes its diagnostics, and puts the premium at about point one four E P A per play.",
          baseline,
          caption="The Bayesian baseline passes its diagnostics, and puts the premium at about 0.14 EPA per play."),
    Scene("Then the posterior predictive check fails, on purpose. "
          "Real E P A has a sharp peak and long tails. "
          "Fixing the likelihood is your first improvement.", ppc,
          caption="Then the posterior predictive check fails, on purpose. "
                  "Real EPA has a sharp peak and long tails. "
                  "Fixing the likelihood is your first improvement."),
    Scene("A list says what to improve, in rough order of value. "
          "You store your improved estimate here, and the checker waits for it.", improve),
    Scene("There is no answer key for the N F L projects. "
          "So you grade the write-up with a rubric, two points for each step you can defend, out of fourteen.", rubric,
          caption="There is no answer key for the NFL projects. "
                  "So you grade the write-up with a rubric, two points for each step you can defend, out of 14."),
    Scene("The baseline looked like an answer. It was a starting point with named flaws. "
          "Treat the first estimate in your own work the same way.", closing),
]

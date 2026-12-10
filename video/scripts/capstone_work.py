"""Demo for capstone A: a causal question from your own work."""
from make import Scene

NOTEBOOK = "capstone_work.py"
TITLE = "Capstone A · A causal question from your own work"
SUBTITLE = "One real question, five steps, and gates that tell you when to stop"
READY = ["probability the net is positive", "Checklist items ticked"]
READY_TIMEOUT = 400

HIDE = ["q_question = mo.ui.text_area", "def triage_gate", "def load_extract", "s1_population = mo.ui.text_area",
        "s2_who = mo.ui.text_area", "def identification_report", "s3_weakest = mo.ui.text_area", "def simulate_from_dag",
        "def design_matrix", "def simulate_first", "def overlap_check", "PROCEED_WITHOUT_IDENTIFICATION = False",
        "real_fit = fit_backdoor_model(raw", "def workflow_plots", "naive_gap = ", "def refutation_battery",
        "s5_direction = mo.ui.text_area", "memo_value = mo.ui.number", "def decision_memo", "def progress"]


async def go(s, target, top=90, hold=0.0):
    """Scroll to target, then correct once: outputs far down the page settle their height late."""
    await s.show(target, top=top, settle=1.0)
    await s.show(target, top=top, settle=0.5)
    if hold:
        await s.wait(hold)


def dropdown(s, label):
    return s.page.locator("marimo-dropdown").filter(has_text=label).locator("select").first


async def intro(s):
    await go(s, "Capstone A", top=60)
    await s.point(s.out("Run it once as shipped."))


async def triage(s):
    await go(s, "Triage: what kind of question do you have?", top=40, hold=4.2)
    await go(s, s.out("The question, in the stakeholder's words"), top=120, hold=1)
    rung = dropdown(s, "Rung")
    await s.point(rung)
    await s.wait(0.5)
    await rung.select_option(label="1 · Association")
    await s.until("A rung-1 question needs a predictive model")
    await s.wait(0.6)
    await s.point(s.out("A rung-1 question needs a predictive model"))


async def hook(s):
    rung = dropdown(s, "Rung")
    await s.point(rung)
    await rung.select_option(label="2 · Intervention")
    await s.until("The skeleton below runs as is.")
    await s.wait(1)
    await go(s, "Step 0 · Data hook", top=40)
    line = s.page.locator(".cm-line").filter(has_text="DATA_PATH = None").first
    await go(s, line, top=300)
    await s.point(line, dx=0.3)


async def identify(s):
    await go(s, "Step 3 · Identify", top=40, hold=3)
    await s.point(s.out("Identified by backdoor adjustment for"))


async def simulate(s):
    await go(s, s.out("99% interval covers"), top=80, hold=6)
    await s.point(s.out("99% interval covers"), dy=2.6)
    await s.wait(3)
    await s.point(s.out("Simulate-first gate (99% interval):"))


async def estimate(s):
    await go(s, s.out("Posterior mean ATE"), top=260)
    await s.point(s.out("Naive gap"), dy=1.6)
    await s.wait(4.5)
    await s.point(s.out("Posterior mean ATE"), dy=1.6)
    await s.wait(3)
    await s.point(s.out("stand-in only"), dy=-1.2)


async def refute(s):
    await go(s, "Step 5 · Refute", top=40, hold=3)
    await s.point(s.out("Robustness value"))


async def memo(s):
    await go(s, s.out("Units the decision would treat"), top=40, hold=1)
    await s.point(s.out("Draft memo"), dy=3.6)
    await s.wait(4.5)
    box = s.page.locator("marimo-number").filter(has_text="Cost of treating one unit").locator("input").first
    await s.click(box)
    await s.page.keyboard.press("ControlOrMeta+a")
    await s.page.keyboard.type("6500", delay=120)
    await s.page.keyboard.press("Tab")
    await s.until("Do not fund it")
    await s.wait(0.6)
    await s.point(s.out("Do not fund it"))


async def closing(s):
    await go(s, "Before you send it", top=60)
    await s.point(s.out("Checklist items ticked"), dy=1.6)
    await s.wait(5)
    await s.point(s.out("runs the same workflow on real NFL data"), dx=0.05)


SCENES = [
    Scene("Capstone A is a project, not a lesson. You bring one causal question from your own work.", title_card=True),
    Scene("Run it once as shipped. Every cell runs on a simulated stand-in, so you can see a finished pass "
          "before you swap in your own question, DAG and data.", intro),
    Scene("Start with triage. A table maps typical questions to the design that fits. "
          "Set the rung to one, and a gate tells you to stop, because prediction does not need this workflow.", triage),
    Scene("Your data comes in through one hook. "
          "Leave the path as none until the notebook says you may load real data.", hook),
    Scene("Step three is a gate. It checks the backdoor criterion on your DAG before any outcome data is used. "
          "If it is red, you do not estimate.", identify,
          caption="Step 3 is a gate. It checks the backdoor criterion on your DAG before any outcome data is used. "
                  "If it is red, you do not estimate."),
    Scene("Then simulate first. The notebook builds data with your DAG's structure and a known effect. "
          "With the adjustment set, the interval covers the truth, and with no adjustment it misses.", simulate),
    Scene("Only now does the real outcome enter. "
          "On the stand-in, the naive gap is about five points, the posterior mean is nine point seven, "
          "and the simulated truth is nine point eight.", estimate,
          caption="Only now does the real outcome enter. "
                  "On the stand-in, the naive gap is about 5 points, the posterior mean is 9.7, "
                  "and the simulated truth is 9.8."),
    Scene("Step five tries to break the result. The last rows do not pass or fail. "
          "You must judge how much hidden confounding is plausible.", refute,
          caption="Step 5 tries to break the result. The last rows do not pass or fail. "
                  "You must judge how much hidden confounding is plausible."),
    Scene("Last, the notebook drafts a decision memo from your numbers and your answers. "
          "Raise the cost per unit, and the recommendation changes to do not fund.", memo),
    Scene("A counter tracks the fourteen checklist items, and none are ticked for you. "
          "Next, Capstone B runs the same workflow on real N F L data.", closing,
          caption="A counter tracks the 14 checklist items, and none are ticked for you. "
                  "Next, Capstone B runs the same workflow on real NFL data."),
]

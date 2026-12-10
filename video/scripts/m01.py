"""Demo for module 1: the ladder and the DAG."""
from make import Scene

NOTEBOOK = "01_ladder_and_dags.py"
TITLE = "Module 1 · The ladder and the DAG"
SUBTITLE = "Did guided onboarding cause more renewals?"
READY = ["Exercise 4: Not attempted yet"]      # text that only a finished run produces


# Fold the long simulation cell and the checker cells, so each control sits next to its result.
HIDE = ["def simulate_junction", "ck.check."]


async def dashboard(s):
    await s.show(s.out("Rung 1: renewal gap"), top=330)
    await s.point(s.out("+2.8%"))
    await s.wait(3.4)
    await s.point(s.out("+11.5%"))


async def dag(s):
    await s.show("2. Draw the process", top=70)
    await s.wait(4.5)
    await s.show(s.cell("ck.dags.draw").locator(".output-area img").first, top=40)
    await s.point(s.cell("ck.dags.draw").locator(".output-area img").first, dx=0.22, dy=0.1)


async def fork(s):
    await s.show("3. Three junctions", top=40)
    await s.point(s.page.locator("marimo-dropdown select").first)


async def chain(s):
    await s.choose("Junction", "Chain: X → Z → Y (mediator)")


async def collider(s):
    await s.choose("Junction", "Collider: X → Z ← Y")
    await s.wait(3.4)
    await s.slide("Strength of the arrows", 8)


async def table(s):
    await s.show("4. Worked example", top=70)
    await s.wait(1.6)
    await s.show(s.out("True average effect on NRR"), top=150)
    await s.point(s.out("Backdoor set: segment + usage_pre"))


async def exercise(s):
    await s.show("Exercise 1", top=110)
    await s.wait(1.4)
    await s.fill_blank("ex1_adjustment_set", '["segment", "usage_pre"]')
    await s.point(s.out("Exercise 1:"))


async def solution(s):
    await s.open("Show solution")
    await s.show("Exercise 1", top=40, settle=0.6)


async def brief(s):
    await s.show(s.out("Brief: The VP of Customer Success"), top=90)


async def recap(s):
    await s.show("Recap", top=110)
    await s.point(s.out("Module 2 rebuilds the Bayesian workflow"), dx=0.02, dy=1.6)


SCENES = [
    Scene("Module one starts with a question from Customer Success. "
          "Did the guided onboarding program actually cause more renewals?", title_card=True),
    Scene("The dashboard says onboarded accounts renew about three points more often. "
          "This data is simulated, so we also know the real effect. It is more than eleven points.", dashboard),
    Scene("The reason is in the process that made the data. "
          "Managers pick accounts whose early usage looks weak, and weak usage predicts churn on its own. "
          "The dashed nodes are causes with no column in the warehouse. They belong in the graph anyway.", dag),
    Scene("Every path in a graph is built from three shapes. "
          "In a fork, Z is a common cause, and adjusting for it removes the bias.", fork),
    Scene("In a chain, Z is how X works. Adjust for it, and you throw away part of the effect you wanted.", chain),
    Scene("In a collider, Z is a common effect. Adjusting for it creates bias that was never there. "
          "The stronger the arrows, the worse it gets.", collider),
    Scene("On the accounts data, five regressions give five answers. "
          "Only the backdoor set, segment and early usage, lands near the truth.", table),
    Scene("Then it is your turn. Each exercise has a blank to fill, and a checker that tells you if you are right.",
          exercise),
    Scene("Hints and worked solutions are there when you need them.", solution),
    Scene("The module ends with an open brief. A vice president has a chart and a wrong conclusion, "
          "and you write the reply.", brief,
          caption="The module ends with an open brief. A VP has a chart and a wrong conclusion, "
                  "and you write the reply."),
    Scene("Next, module two rebuilds the Bayesian workflow on real N F L data.", recap,
          caption="Next, module two rebuilds the Bayesian workflow on real NFL data."),
]

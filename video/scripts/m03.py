"""Demo for module 3: identification."""
from make import Scene

NOTEBOOK = "03_identification.py"
TITLE = "Module 3 · Identification"
SUBTITLE = "Can this question be answered at all?"
READY = ["The CRO has two slides that disagree", "Exercise 6: Not attempted yet"]
READY_TIMEOUT = 400

# Fold the long helper and plotting cells so each control sits next to its result.
HIDE = ["def design_matrix", "def inspect_paths", "def search_backdoor_sets", "def sample_size_plot",
        "from dowhy import", "naive_gap = ", "ck.dags.draw(poc.POC_DAG", "ck.check."]


def adjust_box(s):
    return s.page.locator("marimo-multiselect").first.locator("button[aria-haspopup]").first


def checkbox(s, label):
    return s.page.locator("marimo-checkbox").filter(has_text=label).get_by_role("checkbox").first


async def add_option(s, option):
    """Open the 'Adjust for' multiselect, search for one option, tick it, close the list."""
    await s.click(adjust_box(s))
    await s.wait(0.4)
    await s.page.keyboard.type(option, delay=60)
    await s.wait(0.6)
    await s.page.keyboard.press("Enter")
    await s.wait(0.6)
    await s.page.keyboard.press("Escape")
    await s.wait(0.3)


async def unclip(s):
    """Runs under the title card. marimo caps tall outputs at a fixed height with an inner scrollbar;
    lift the cap so a figure and the table under it can be filmed with one page scroll."""
    await s.page.add_style_tag(content=".output-area { max-height: none !important; overflow: visible !important; }")
    await s.wait(1.0)


async def go(s, target, top):
    """Scroll twice: tables and figures that render on the way can shift a long jump."""
    await s.show(target, top=top)
    await s.show(target, top=top, settle=0.5)


async def stats(s):
    await go(s, s.out("Win-rate gap, POC minus no POC"), 260)
    await s.wait(4.0)
    await s.point(s.out("Win-rate gap, POC minus no POC"))
    await s.wait(3.5)
    await s.point(s.out("Adjusted for segment and deal size"))
    await s.wait(3.5)
    await s.point(s.out("True effect of a POC on win rate"))
    await s.wait(4.0)


async def dag(s):
    figure = s.cell("ck.dags.draw(poc.POC_DAG").locator(".output-area img").first
    await go(s, figure, 40)
    await s.point(figure, dx=0.5, dy=0.15)
    await s.wait(9.0)


async def inspector(s):
    await go(s, adjust_box(s), 60)
    await s.wait(3.0)
    await s.show(s.out("Backdoor criterion fails"), top=50)
    await s.point(s.out("Backdoor criterion fails"))
    await s.wait(5.0)


async def edit_dag(s):
    await go(s, adjust_box(s), 60)
    await s.wait(1.0)
    await s.click(checkbox(s, "Keep the arrow"))
    await s.until("Backdoor criterion holds")
    await s.wait(1.5)
    await s.show(s.out("Backdoor criterion holds"), top=50)
    await s.point(s.out("Backdoor criterion holds"))
    await s.wait(1.5)
    await s.point(s.out("Estimate from the data with this analysis"), dx=0.2)
    await s.wait(3.5)


async def logged(s):
    await go(s, adjust_box(s), 60)
    await s.wait(0.5)
    await s.click(checkbox(s, "Keep the arrow"))
    await s.wait(0.5)
    await s.click(checkbox(s, "Reps logged urgency"))
    await s.wait(0.5)
    await add_option(s, "urgency")
    await s.until("Backdoor criterion holds")
    await s.wait(0.8)
    await s.show(s.out("Backdoor criterion holds"), top=50)
    await s.point(s.out("Estimate from the data with this analysis"), dx=0.2)
    await s.wait(4.0)


async def brute(s):
    await go(s, "4. Identify", 40)
    await s.wait(1.0)
    await s.show(s.out("Valid backdoor sets, warehouse columns"), top=120)
    await s.point(s.out("Valid backdoor sets, warehouse columns"))
    await s.wait(3.5)
    await s.point(s.out("Valid backdoor sets, urgency logged"))
    await s.wait(3.0)


async def sample_size(s):
    await go(s, "5. Why this is not a sample-size problem", 40)
    await s.wait(1.0)
    await s.show(s.page.locator("marimo-slider").filter(has_text="Strength of urgency").locator("[role=slider]").first, top=80)
    figure = s.cell("def sample_size_plot").locator(".output-area img").first
    await s.point(figure, dx=0.8, dy=0.3)
    await s.wait(5.5)
    await s.point(figure, dx=0.8, dy=0.6)
    await s.wait(3.5)


async def exercise(s):
    await go(s, "Exercise 3", 70)
    await s.wait(3.5)
    await s.fill_blank("ex3_effect", 'adjusted_effect(opps_logged, ["segment", "deal_size", "urgency", "incumbent"])[0]')
    await s.until("Exercise 3: Correct")
    await s.point(s.out("Exercise 3:"))
    await s.wait(3.0)


async def recap(s):
    await go(s, "Recap", -170)
    await s.wait(2.0)
    await s.point(s.out("Module 4 takes an identified estimand"), dx=0.05, dy=0.5)
    await s.wait(4.0)


SCENES = [
    Scene("Module three is about the step that most analyses skip. "
          "Before you estimate anything, can the question be answered at all?", unclip, title_card=True),
    Scene("The case is a sales question. Does running a proof of concept raise the win rate? "
          "The dashboard shows a gap of twenty two points. "
          "Adjusting for segment and deal size gives twenty four. "
          "The data is simulated, so we know the true effect. It is thirteen points.", stats),
    Scene("The graph shows why. "
          "Urgent buyers ask for a proof of concept, and urgent buyers also close. "
          "Urgency is drawn dashed, because it is a real cause with no column in the warehouse.", dag),
    Scene("The path inspector lists every path between treatment and outcome. "
          "With the default adjustment set, the backdoor criterion fails. "
          "Two non-causal paths stay open, and both run through urgency.", inspector),
    Scene("There is a tempting shortcut. Delete the arrow from urgency to the P O C decision. "
          "The criterion now holds, but the estimate has not moved. "
          "Changing the picture does not change the world.", edit_dag,
          caption="There is a tempting shortcut. Delete the arrow from urgency to the POC decision. "
                  "The criterion now holds, but the estimate has not moved. "
                  "Changing the picture does not change the world."),
    Scene("The honest fix is to collect the confounder. "
          "Put the arrow back, tick the box that says reps logged urgency, and add urgency to the set. "
          "Every non-causal path closes, and the estimate lands next to the truth.", logged),
    Scene("Identification can also be checked by brute force. "
          "With the warehouse columns, zero of one hundred twenty eight adjustment sets are valid. "
          "Once urgency is logged, eight are.", brute,
          caption="Identification can also be checked by brute force. "
                  "With the warehouse columns, 0 of 128 adjustment sets are valid. "
                  "Once urgency is logged, eight are."),
    Scene("And this is not a sample size problem. "
          "In blue, the warehouse analysis gets more precise as the data grows, around the wrong number. "
          "In orange, with urgency logged, it closes in on the truth.", sample_size),
    Scene("Then it is your turn. "
          "Exercise three asks you to estimate the effect with a valid adjustment set. "
          "Call the helper with segment, deal size, urgency and incumbent, and run the cell. "
          "The checker compares your number with the truth.", exercise),
    Scene("Next, module four takes an identified effect and estimates it properly, "
          "with Bayesian G computation and propensity scores.", recap,
          caption="Next, module four takes an identified effect and estimates it properly, "
                  "with Bayesian g-computation and propensity scores."),
]

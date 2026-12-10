"""Demo for module 6: hierarchical models for skill, and crossed effects."""
from make import Scene

NOTEBOOK = "06_hierarchical_skill_pga_nfl.py"
TITLE = "Module 6 · Hierarchical models for skill"
SUBTITLE = "How good is each golfer at each part of the game? And is it the quarterback, or the coach?"
READY = ["Exercise 6: Not attempted yet"]      # the last checker; only a finished run produces it
READY_TIMEOUT = 400

# Fold the long cells that sit between a control and its result.
HIDE = ["def thin_schedule", "def regress_plot", "def cut_demo", "CUT_DAG = [", "matchup_a = mo.ui.dropdown",
        "def matchup_probability", "def joint_plot", "def ppc_skill_text", "def correlation_summary", "ck.check."]


# ---------------------------------------------------------------- helpers

async def warm(s):
    """Behind the title card: scroll once through the notebook, so that lazily mounted editors
    reach their final height and later scrolls land where they aim."""
    await s.page.evaluate("""async () => { const app = document.getElementById('App');
        for (let y = 0; y < app.scrollHeight; y += 900) { app.scrollTo(0, y); await new Promise(r => setTimeout(r, 70)); }
        app.scrollTo(0, 0); }""")
    await s.wait(0.5)


async def go(s, target, top=90):
    """s.show, then a small correction if the layout moved during the scroll."""
    await s.show(target, top=top)
    box = await (s.heading(target) if isinstance(target, str) else target).bounding_box()
    if box and abs(box["y"] - top) > 6:
        await s.show(target, top=top, settle=0.6)


def thumb(s, label):
    return s.page.locator("marimo-slider").filter(has_text=label).locator("[role=slider]").first


def select(s, label):
    return s.page.locator("marimo-dropdown").filter(has_text=label).locator("select").first


async def fill_and_run(s, variable, code, todo):
    """Type the answer, then press the cell's own run button."""
    await s.fill_blank(variable, code, run=False)
    await s.page.keyboard.press("Escape")
    await s.wait(0.3)
    cell = s.page.locator(".marimo-cell").filter(has_text=todo).first
    await s.click(cell.locator('[data-testid="run-button"]').first)


# ---------------------------------------------------------------- scenes

async def data(s):
    await go(s, s.out("Player-rounds used"), top=200)
    await s.point(s.out("using simulated rounds with a known answer key"), dx=0.3)
    await s.wait(6)
    await s.point(s.out("159"))
    await s.wait(2.5)
    await s.point(s.out("Players with under 30 rounds"))
    await s.wait(5)


async def gate(s):
    await go(s, s.out("Model 1: gate"), top=190)   # keeps the stderr warning under the table off screen
    await s.wait(4)
    await s.point(s.out("Divergences"))
    await s.wait(1.5)
    await s.point(s.out("Max R-hat"))
    await s.wait(3)


async def regress(s):
    await go(s, thumb(s, "Rounds played"), top=60)
    await s.point(thumb(s, "Rounds played"))
    await s.wait(5)
    plot = s.cell("def regress_plot").locator(".output-area img").first
    await s.point(plot, dx=0.75, dy=0.78)
    await s.wait(3.5)
    await s.point(plot, dx=0.6, dy=0.2)
    await s.wait(4)


async def regress_move(s):
    await s.slide("Rounds played", 48, pause=0.06)
    await s.wait(1.2)
    plot = s.cell("def regress_plot").locator(".output-area img").first
    await s.point(plot, dx=0.55, dy=0.78)
    await s.wait(2.5)


async def cut(s):
    await go(s, "5. A collider in the data: the cut", top=30)
    await s.wait(1.5)
    # The DAG layout can change from run to run, so the pointer rests beside the graph, not on a node.
    img = s.cell("CUT_DAG = [").locator(".output-area img").first
    await s.point(img, dx=0.03, dy=0.5)
    await s.wait(6.5)
    await go(s, s.out("Average inflation from keeping made-cut events only"), top=270)
    await s.point(s.out("+1.10"))
    await s.wait(6)


async def matchup(s):
    await go(s, select(s, "Player A"), top=200)
    await s.point(select(s, "Player A"))
    await s.wait(4)
    await s.point(s.out("57.2%"))
    await s.wait(3.5)


async def matchup_move(s):
    await s.click(s.page.locator("marimo-radio").get_by_text("72 holes").first)
    await s.until("64.1%")
    await s.wait(1)
    await s.point(s.out("64.1%"))
    await s.wait(2.5)


async def crossed(s):
    await go(s, select(s, "Quarterback"), top=60)
    await s.point(select(s, "Quarterback"))
    await s.wait(8)
    img = s.cell("def joint_plot").locator(".output-area img").first
    await s.point(img, dx=0.2, dy=0.05)
    await s.wait(7)


async def crossed_sum(s):
    img = s.cell("def joint_plot").locator(".output-area img").first
    await s.point(img, dx=0.78, dy=0.3)
    await s.wait(5.5)
    await s.point(img, dx=0.3, dy=0.5)
    await s.wait(4)


async def exercise(s):
    await go(s, "Exercise 1", top=110)
    await s.wait(3)
    await fill_and_run(s, "ex1_putt_regress_share", "1 - tau_skill[3]**2 / (tau_skill[3]**2 + sigma_skill[3]**2 / 12)",
                       "# TODO: a share between 0 and 1")
    await s.until("Exercise 1: Correct")
    await s.point(s.out("Exercise 1:"))
    await s.wait(2.5)


async def recap(s):
    await go(s, "Recap", top=110)
    await s.point(s.out("Module 7 leaves cross-sectional adjustment"), dx=0.02, dy=1.6)
    await s.wait(5)


SCENES = [
    Scene("Module six is about skill. How good is each golfer at each part of the game? "
          "And how much of a quarterback's production belongs to his coach?", warm, title_card=True),
    Scene("The golf data is simulated, because there is no free strokes-gained feed. "
          "That means the true skills are known. "
          "There are one hundred fifty-nine players, and thirty-six of them have played fewer than thirty rounds. "
          "Those are the players a hierarchical model is for.", data,
          caption="The golf data is simulated, because there is no free strokes-gained feed. "
                  "That means the true skills are known. "
                  "There are 159 players, and 36 of them have played fewer than 30 rounds. "
                  "Those are the players a hierarchical model is for."),
    Scene("Model one treats skill as four correlated categories. Before anything is read, it passes the gate. "
          "Zero divergences, and an R hat of one point zero zero eight.", gate,
          caption="Model one treats skill as four correlated categories. Before anything is read, it passes the gate. "
                  "Zero divergences, and an R-hat of 1.008."),
    Scene("So how far should you regress a player toward the tour average? "
          "After twelve rounds, fifty-nine percent of the way for putting, "
          "and only thirty-two percent off the tee. One round of putting is mostly noise.", regress,
          caption="So how far should you regress a player toward the tour average? "
                  "After 12 rounds, 59% of the way for putting, "
                  "and only 32% off the tee. One round of putting is mostly noise."),
    Scene("Give him sixty rounds, and the model trusts his own record. "
          "Twenty-two percent for putting, and nine percent off the tee.", regress_move,
          caption="Give him 60 rounds, and the model trusts his own record. "
                  "22% for putting, and 9% off the tee."),
    Scene("The data also hides a collider. Making the cut depends on skill, and on luck in the first two rounds. "
          "Keep only the events where a player made the cut, "
          "and the average player looks one point one strokes a round better than he is.", cut,
          caption="The data also hides a collider. Making the cut depends on skill, and on luck in the first two rounds. "
                  "Keep only the events where a player made the cut, "
                  "and the average player looks 1.1 strokes a round better than he is."),
    Scene("A skill model earns its keep when it prices a bet. "
          "Over one round, the best player on the board beats the second best "
          "only fifty-seven percent of the time.", matchup,
          caption="A skill model earns its keep when it prices a bet. "
                  "Over one round, the best player on the board beats the second best "
                  "only 57% of the time."),
    Scene("Over seventy-two holes, that rises to sixty-four percent. Golf is noisy.", matchup_move,
          caption="Over 72 holes, that rises to 64%. Golf is noisy."),
    Scene("The second case is real N F L data, from twenty twenty-two to twenty twenty-four. "
          "The model gives every quarterback an effect, and every head coach an effect. "
          "For Goff and Dan Campbell, the two are correlated at minus zero point seven seven.", crossed,
          caption="The second case is real NFL data, from 2022 to 2024. "
                  "The model gives every quarterback an effect, and every head coach an effect. "
                  "For Goff and Dan Campbell, the two are correlated at -0.77."),
    Scene("The data pins down their sum, the black outline. It cannot say how to split it. "
          "Every draw that gives Goff more gives Campbell less.", crossed_sum),
    Scene("Then it is your turn. Exercise one asks how much of a rookie's hot putting to regress after twelve rounds. "
          "Apply the shrinkage formula to the posterior means. "
          "It is the putting bar from earlier, about fifty-nine percent.", exercise,
          caption="Then it is your turn. Exercise one asks how much of a rookie's hot putting to regress after 12 rounds. "
                  "Apply the shrinkage formula to the posterior means. "
                  "It is the putting bar from earlier, about 59%."),
    Scene("Next, module seven moves to designs that use time. Difference in differences, and synthetic control.",
          recap,
          caption="Next, module seven moves to designs that use time. Difference-in-differences, and synthetic control."),
]

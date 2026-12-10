"""Demo for module 5: fourth down, a causal question on real data."""
from make import Scene

NOTEBOOK = "05_fourth_down_nfl.py"
TITLE = "Module 5 · Fourth down"
SUBTITLE = "Does going for it add win probability? A causal question on real NFL data."
READY = ["Exercise 5: Not attempted yet"]      # the last checker; only a finished run produces it
READY_TIMEOUT = 400

# Fold the long cells that sit between a control and its result.
HIDE = ["raw_gap = fourth.loc", "decision_table = ", "def identification_table", "def overlap_view",
        "def recovery_figure", "def ppc_figure", "def effects_figure", "def sensitivity_view", "ck.check."]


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


def range_thumbs(s, label):
    return s.page.locator("marimo-range-slider").filter(has_text=label).locator("[role=slider]")


async def drag_range(s, label, which, target):
    """Drag one thumb (0 = lower, 1 = upper) of a range slider to `target`.
    The range slider only sends its value on pointer release, so arrow keys are not enough."""
    t = range_thumbs(s, label).nth(which)
    geo = await t.evaluate("""el => { const r = el.parentElement.closest('[data-orientation]').getBoundingClientRect();
        return {left: r.left, width: r.width, min: +el.getAttribute('aria-valuemin'), max: +el.getAttribute('aria-valuemax')}; }""")
    per_unit = geo["width"] / (geo["max"] - geo["min"])
    for attempt in range(4):
        now = int(float(await t.get_attribute("aria-valuenow")))
        if now == target:
            break
        await s.point(t)
        x0, y0 = s.xy
        x1 = geo["left"] + (target - geo["min"]) * per_unit if attempt == 0 else x0 + (target - now) * per_unit
        await s.page.mouse.down()
        steps = max(int(abs(x1 - x0) / 3), 6)
        for i in range(1, steps + 1):
            await s.page.mouse.move(x0 + (x1 - x0) * i / steps, y0)
            await s.page.wait_for_timeout(22)
        await s.page.mouse.up()
        s.xy = (x1, y0)
        await s.wait(0.5)
    now = int(float(await t.get_attribute("aria-valuenow")))
    assert now == target, f"range slider {label!r} thumb {which} is at {now}, wanted {target}"


async def fill_and_run(s, variable, code, todo):
    """Type the answer, then press the cell's own run button."""
    await s.fill_blank(variable, code, run=False)
    await s.page.keyboard.press("Escape")
    await s.wait(0.3)
    cell = s.page.locator(".marimo-cell").filter(has_text=todo).first
    await s.click(cell.locator('[data-testid="run-button"]').first)


# ---------------------------------------------------------------- scenes

async def stats(s):
    await go(s, s.out("Fourth-down decisions"), top=250)
    await s.wait(3.5)
    await s.point(s.out("26,263"))
    await s.wait(4)
    await s.point(s.out("+0.48 pts"))
    await s.wait(6)


async def dag(s):
    img = s.cell("FOURTH_DOWN_DAG").locator(".output-area img").first
    await go(s, img, top=30)
    # The DAG layout changes from run to run, so the pointer rests beside the graph, not on a node.
    await s.point(img, dx=0.03, dy=0.5)
    await s.wait(7)


async def identify(s):
    await go(s, s.out("satisfies backdoor criterion"), top=150)
    await s.point(s.out("Observed only: situation, team strength, weather"), dx=1.1)
    await s.wait(5)
    await s.point(s.out("Backdoor paths that the observed set leaves open"), dx=0.3, dy=3)
    await s.wait(5)


async def overlap(s):
    await go(s, range_thumbs(s, "Yards to go").first, top=50)
    await s.point(range_thumbs(s, "Yards to go").first)
    await s.wait(3.5)
    await s.point(s.out("58%"))
    await s.wait(4)


async def overlap_move(s):
    await drag_range(s, "Yards to go", 1, 20)
    await drag_range(s, "Yards to go", 0, 15)
    await s.until("802")
    view = s.page.locator(".marimo-cell").filter(has_text="Share that went").first.locator(".output-area")
    await s.point(view.get_by_text("Went for it").first)
    await s.wait(2)
    await s.point(view.get_by_text("Kicked").first)
    await s.wait(3.5)


async def semi(s):
    text = s.out("The pipeline recovers what was planted")
    await go(s, text, top=400)
    await s.wait(5.5)
    await s.point(text, dx=0.6, dy=0.25)
    await s.wait(3.5)


async def real_diag(s):
    await go(s, "6. The real outcome", top=60)
    gate = s.page.locator(".marimo-cell").filter(has_text="for the real-data fit").first.locator(".output-area")
    await s.wait(2.5)
    await s.point(gate.get_by_text("Divergences").first)
    await s.wait(1.2)
    await s.point(gate.get_by_text("Max R-hat").first)
    await s.wait(2)


async def real(s):
    await go(s, s.out("Result, conditional on the adjustment set being sufficient"), top=60)
    await s.wait(4.5)
    await s.point(s.out("ATT, points"))
    await s.wait(3)
    await s.point(s.out("ATU, points"))
    await s.wait(4)


async def sens(s):
    await go(s, thumb(s, "Hidden conversion edge"), top=60)
    await s.wait(3.5)
    await s.point(thumb(s, "Hidden conversion edge"))
    await s.wait(4)
    await s.point(s.out("Adjusted ATU, points"))
    await s.wait(2)


async def sens_move(s):
    await s.slide("Hidden conversion edge", 6, pause=0.4)
    await s.until("+0.06")
    await s.wait(1)
    await s.point(s.out("Adjusted ATU, points"))
    await s.wait(7)


async def exercise(s):
    await go(s, "Exercise 4", top=110)
    await s.wait(3)
    await fill_and_run(s, "ex4_prob_att_above_atu", '(real_effects["ATT"] > real_effects["ATU"]).mean()',
                       "# TODO: a number between 0 and 1")
    await s.until("Exercise 4: Correct")
    await s.point(s.out("Exercise 4:"))
    await s.wait(2)


async def recap(s):
    await go(s, "Recap", top=110)
    await s.point(s.out("Module 6 goes deeper"), dx=0.02, dy=1.6)
    await s.wait(5)


SCENES = [
    Scene("Module five takes on a football argument. Are coaches too conservative on fourth down? "
          "This time the data is real, and there is no answer key.", warm, title_card=True),
    Scene("This is real N F L play by play, from twenty eighteen to twenty twenty-four. "
          "More than twenty-six thousand fourth-down decisions. "
          "Pooled together, going beats kicking by about half a point of win probability. "
          "That compares different situations, so it is not an effect.", stats,
          caption="This is real NFL play-by-play, from 2018 to 2024. "
                  "More than 26,000 fourth-down decisions. "
                  "Pooled together, going beats kicking by about half a point of win probability. "
                  "That compares different situations, so it is not an effect."),
    Scene("The graph says why. The coach also acts on things with no column, "
          "like his short-yardage package. Those are the dashed nodes.", dag),
    Scene("So the backdoor check fails. With the observed columns alone, the effect is not identified. "
          "Everything after this is an estimate under a stated assumption, and then an attempt to break it.",
          identify),
    Scene("Next, overlap. On fourth and short near midfield, coaches go for it fifty-eight percent of the time. "
          "Both choices are common, so a comparison exists.", overlap,
          caption="Next, overlap. On fourth and short near midfield, coaches go for it 58% of the time. "
                  "Both choices are common, so a comparison exists."),
    Scene("Move the window to fourth and fifteen or longer. "
          "Seventy-three attempts, against eight hundred and two kicks. "
          "An estimate here would be extrapolation, so the module leaves these plays out of the question.",
          overlap_move,
          caption="Move the window to fourth and 15 or longer. "
                  "73 attempts, against 802 kicks. "
                  "An estimate here would be extrapolation, so the module leaves these plays out of the question."),
    Scene("Before the real outcome, test the estimator. Keep every real row, "
          "and plant a known effect of one point eight two points. "
          "The posterior mean comes back at one point eight two.", semi,
          caption="Before the real outcome, test the estimator. Keep every real row, "
                  "and plant a known effect of 1.82 points. "
                  "The posterior mean comes back at 1.82."),
    Scene("Then the real outcome, with the same model. "
          "Zero divergences, and an R hat of one point zero zero six.", real_diag,
          caption="Then the real outcome, with the same model. "
                  "Zero divergences, and an R-hat of 1.006."),
    Scene("Where both choices are live, going for it is worth about two points of win probability. "
          "Two point one three on the attempts coaches made. "
          "One point nine two on the kicks, and that is the number a claim of conservatism needs.", real,
          caption="Where both choices are live, going for it is worth about 2 points of win probability. "
                  "2.13 on the attempts coaches made. "
                  "1.92 on the kicks, and that is the number a claim of conservatism needs."),
    Scene("It is also the number most exposed to what the coach saw. "
          "Give the attempted plays a hidden five point edge in conversion, "
          "and it falls to one point zero seven.", sens,
          caption="It is also the number most exposed to what the coach saw. "
                  "Give the attempted plays a hidden 5 point edge in conversion, "
                  "and it falls to 1.07."),
    Scene("At eleven points, it is close to zero. "
          "So the claim survives unless coaches read their chances that much better "
          "than the recorded situation does.", sens_move,
          caption="At 11 points, it is close to zero. "
                  "So the claim survives unless coaches read their chances that much better "
                  "than the recorded situation does."),
    Scene("Then it is your turn. Exercise four asks how likely it is that the effect on attempts "
          "is larger than the effect on kicks. Compare the paired draws, and take the mean.", exercise),
    Scene("Next, module six goes deeper on hierarchical models. Golf skill on simulated P G A Tour rounds, "
          "and the quarterback against his coach.", recap,
          caption="Next, module six goes deeper on hierarchical models. Golf skill on simulated PGA Tour rounds, "
                  "and the quarterback against his coach."),
]

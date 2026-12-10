"""Demo for module 2: the Bayesian workflow on real NFL play-by-play."""
from make import Scene

NOTEBOOK = "02_bayesian_workflow_nfl.py"
TITLE = "Module 2 · The Bayesian workflow, generatively"
SUBTITLE = "How good is each NFL quarterback, really?"
# Text that only a finished run produces: the last checker, plus cells downstream of every fit.
READY = ["Three readings", "The head coach wants to keep the hot hand", "Exercise 3: Not attempted yet",
         "Exercise 6: Not attempted yet"]
READY_TIMEOUT = 400

# Fold the long plotting and model cells so each control sits next to its result.
HIDE = ["def simulate_league", "def make_games", "def data_plot", "def prior_predictive_plot", "def build_qb_model",
        "def prior_story_plot", "fit_qb_model(build_qb_model(", "def predictive_draws", "def parameterization_table",
        "def shrinkage_plot", "nu_mean = float", "def qb_card", "def confounded_league", "QB_DAG = [", "ck.check."]

async def unclip(s):
    """Runs under the title card. marimo caps tall outputs at a fixed height with an inner scrollbar;
    lift the cap so a figure and the table under it can be filmed with one page scroll."""
    await s.page.evaluate("""() => { for (const out of document.querySelectorAll('.output-area')) {
        let el = out; for (let i = 0; i < 3 && el; i++, el = el.parentElement) {
          const cs = getComputedStyle(el);
          if (cs.maxHeight !== 'none' && cs.overflowY !== 'visible') { el.style.maxHeight = 'none'; el.style.overflow = 'visible'; }
        } } }""")
    await s.wait(1.0)


def thumb(s, label):
    return s.page.locator("marimo-slider").filter(has_text=label).locator("[role=slider]").first


async def go(s, target, top):
    """Scroll twice: tables and figures that render on the way can shift a long jump."""
    await s.show(target, top=top)
    await s.show(target, top=top, settle=0.5)


async def slide_to(s, label, steps, expect, pause=0.3):
    """Move a slider, then make sure the output shown belongs to the final value.
    Fast key presses can leave the output one update behind; a nudge away and back re-sends the value."""
    await s.slide(label, steps, pause=pause)
    for _ in range(3):
        try:
            await s.until(expect, timeout=2.5)
            return
        except Exception:
            back, forth = ("ArrowLeft", "ArrowRight") if steps > 0 else ("ArrowRight", "ArrowLeft")
            await s.page.keyboard.press(back)
            await s.wait(0.5)
            await s.page.keyboard.press(forth)
    await s.until(expect, timeout=5)


async def story(s):
    await go(s, thumb(s, "Dropbacks per QB"), 150)
    await s.wait(8.0)
    await s.point(s.out("Share of leaderboard variance that is real"))
    await s.wait(4.5)
    await slide_to(s, "Dropbacks per QB", -5, "21%", pause=0.35)
    await s.wait(0.6)
    await s.point(s.out("Share of leaderboard variance that is real"), dx=0.1, dy=3.0)
    await s.wait(2.5)


async def data(s):
    await go(s, s.out("QB-games with 5+ dropbacks"), 150)
    await s.point(s.out("QB-games with 5+ dropbacks"))
    await s.wait(3.5)
    figure = s.cell("def data_plot").locator(".output-area img").first
    await s.show(figure, top=40)
    await s.point(figure, dx=0.84, dy=0.45)
    await s.wait(4.3)


async def prior(s):
    await go(s, thumb(s, "s_τ"), 110)
    await s.wait(4.0)
    await slide_to(s, "s_τ", 17, "Too wide.", pause=0.12)
    await s.wait(0.8)
    figure = s.cell("def prior_predictive_plot").locator(".output-area img").first
    await s.show(figure, top=30)
    await s.point(figure, dx=0.3, dy=0.06)
    await s.wait(2.5)
    await s.point(s.out("Too wide."))
    await s.wait(2.0)


async def gate(s):
    await go(s, "5. Three likelihoods", 40)
    await s.wait(1.2)
    await s.show(s.out("Normal, σ/√n (the story)"), top=120)
    await s.point(s.out("Normal, σ/√n (the story)"))
    await s.wait(5.5)


async def ppc(s):
    figure = s.cell("def predictive_draws").locator(".output-area img").first
    await s.show(figure, top=20)
    await s.point(figure, dx=0.36, dy=0.3)
    await s.wait(6.5)
    await s.show(s.out("p(spread ratio)"), top=110)
    await s.point(s.out("p(spread ratio)"))
    await s.wait(4.5)


async def shrinkage(s):
    figure = s.cell("def shrinkage_plot").locator(".output-area img").first
    await go(s, figure, 30)
    await s.wait(1.0)
    await s.point(figure, dx=0.2, dy=0.55)
    await s.wait(6.0)
    await s.point(figure, dx=0.85, dy=0.25)
    await s.wait(3.0)


async def card(s):
    await s.show(s.page.locator("marimo-dropdown").filter(has_text="Compare with").locator("select").first, top=90)
    await s.wait(1.0)
    await s.point(s.out("better than P.Mahomes"))
    await s.wait(4.5)
    await s.choose("Compare with", "Z.Wilson")
    await s.until("better than Z.Wilson")
    await s.wait(0.8)
    await s.point(s.out("better than Z.Wilson"))
    await s.wait(2.0)


async def causes(s):
    await go(s, thumb(s, "Supporting cast"), 150)
    await s.wait(6.0)
    await slide_to(s, "Supporting cast", 8, "True QB skill SD is 0.037", pause=0.4)
    await s.wait(0.5)
    await s.point(s.out("RMSE of the estimate as a measure of QB skill"))
    await s.wait(2.0)


async def exercise(s):
    await go(s, "Exercise 6", 60)
    await s.wait(4.5)
    await s.fill_blank("ex6_licensed_question", '"B"')
    await s.until("Exercise 6: Correct")
    await s.point(s.out("Exercise 6:"))
    await s.wait(3.0)


async def recap(s):
    await go(s, "Recap", 90)
    await s.wait(1.0)
    await s.point(s.out("Module 3 picks the causal thread back up"), dx=0.05, dy=0.5)
    await s.wait(3.0)


SCENES = [
    Scene("Module two asks a question every football fan argues about. "
          "How good is each N F L quarterback, really?", unclip, title_card=True,
          caption="Module two asks a question every football fan argues about. "
                  "How good is each NFL quarterback, really?"),
    Scene("Before loading any data, the module writes down how a stat line comes to exist. "
          "Each quarterback has a true level, and every dropback is a noisy draw around it. "
          "With three hundred dropbacks each, about sixty percent of the leaderboard's spread is real. "
          "Cut that to fifty dropbacks, and most of the leaderboard is noise.", story),
    Scene("The data is real N F L play by play from three seasons, one row per quarterback per game. "
          "The right panel shows the funnel the story predicted. "
          "Short games are far noisier than long ones.", data,
          caption="The data is real NFL play-by-play from three seasons, one row per quarterback per game. "
                  "The right panel shows the funnel the story predicted. "
                  "Short games are far noisier than long ones."),
    Scene("Next comes the prior predictive check. "
          "The sliders set the prior scales, and the plot shows the league they imply. "
          "Push the spread to one, and sixty two percent of prior quarterbacks fall outside the plausible grey band. "
          "The callout turns to a warning.", prior,
          caption="Next comes the prior predictive check. "
                  "The sliders set the prior scales, and the plot shows the league they imply. "
                  "Push the spread to 1, and 62% of prior quarterbacks fall outside the plausible grey band. "
                  "The callout turns to a warning."),
    Scene("Then three models are fitted with pie M C. "
          "Each must pass the same gate before anything is read. "
          "Divergences, R hat, and effective sample size.", gate,
          caption="Then three models are fitted with PyMC. "
                  "Each must pass the same gate before anything is read. "
                  "Divergences, R-hat, and effective sample size."),
    Scene("The posterior predictive check asks each model to reproduce two features of the data. "
          "The black line is the observed value, and the histogram is what the model generates. "
          "The one sigma Normal misses both. "
          "The Student T fixes the heavy tails, but still treats short and long games alike. "
          "Only the story model passes both.", ppc,
          caption="The posterior predictive check asks each model to reproduce two features of the data. "
                  "The black line is the observed value, and the histogram is what the model generates. "
                  "The one-σ Normal misses both. "
                  "The Student-t fixes the heavy tails, but still treats short and long games alike. "
                  "Only the story model passes both."),
    Scene("Now the parameters can be read. "
          "Each orange dot is a raw average, and each blue dot is the model's estimate. "
          "Quarterbacks with few dropbacks are pulled hard toward the league mean. "
          "Those with thousands barely move.", shrinkage),
    Scene("The posterior also answers questions a coach would ask. "
          "The probability that Purdy is better than Mahomes is eighty six percent. "
          "Swap in another quarterback, and every number updates.", card,
          caption="The posterior also answers questions a coach would ask. "
                  "The probability that Purdy is better than Mahomes is 86%. "
                  "Swap in another quarterback, and every number updates."),
    Scene("A model that fits well still says nothing about causes. "
          "In this simulation, each quarterback's supporting cast is correlated with his own skill. "
          "As the cast matters more, the blue bar holds. "
          "But the estimate gets worse as a measure of the quarterback himself.", causes),
    Scene("Then it is your turn. "
          "Exercise six asks which question the fitted model can answer without more assumptions. "
          "Only B is a prediction under the same conditions. "
          "The checker confirms it.", exercise),
    Scene("Next, module three picks the causal thread back up, and asks whether a question can be answered at all.",
          recap),
]

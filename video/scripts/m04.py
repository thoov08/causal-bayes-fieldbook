"""Demo for module 4: Bayesian estimation of causal effects."""
from make import Scene

NOTEBOOK = "04_bayesian_causal_estimation.py"
TITLE = "Module 4 · Bayesian estimation of causal effects"
SUBTITLE = "What did guided onboarding do to renewals, and what would extending it be worth?"
READY = ["Exercise 6: Not attempted yet"]      # the last checker; only a finished run produces it
READY_TIMEOUT = 400

# Fold the long cells that sit between a control and its result.
HIDE = ["raw_gap = accounts.loc", "def ols_weight_toy", "def summarise_effects", "def estimand_plot",
        "def weight_toy", "def extension_value", "def decision_view", "ck.check."]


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


async def fill_and_run(s, variable, code, todo):
    """Type the answer, then press the cell's own run button."""
    await s.fill_blank(variable, code, run=False)
    await s.page.keyboard.press("Escape")
    await s.wait(0.3)
    cell = s.page.locator(".marimo-cell").filter(has_text=todo).first
    await s.click(cell.locator('[data-testid="run-button"]').first)


# ---------------------------------------------------------------- scenes

async def gap(s):
    await go(s, s.out("Raw renewal gap"), top=250)
    await s.wait(2.5)
    await s.point(s.out("+2.8%"))
    await s.wait(3)
    await s.point(s.out("+11.5%"))
    await s.wait(3)
    await s.point(s.out("+12.5%"))
    await s.wait(2.5)


async def toy(s):
    await go(s, thumb(s, "Effect in stratum A"), top=70)
    await s.wait(1.5)
    await s.point(thumb(s, "Effect in stratum A"))
    await s.wait(1.6)
    await s.point(thumb(s, "Effect in stratum B"))
    await s.wait(4.5)
    await s.point(s.out("OLS puts weight"), dx=0.82, dy=0.25)
    await s.wait(3)


async def toy_move(s):
    await s.point(thumb(s, "Share treated in A"))
    await s.wait(4)
    await s.slide("Share treated in A", 8, pause=0.3)
    await s.wait(1.2)
    await go(s, s.out("OLS puts weight"), top=520)
    await s.point(s.out("OLS puts weight"), dx=0.82, dy=0.25)
    await s.wait(2.5)


async def diag(s):
    await go(s, "Fit and diagnostics", top=110)
    await s.wait(6)
    await s.point(s.out("Divergences"))
    await s.wait(1.5)
    await s.point(s.out("Max R-hat"))
    await s.wait(3)


async def estimands(s):
    await go(s, s.out("posterior mean"), top=70)
    await s.wait(8)
    await s.point(s.out("0.099"))
    await s.wait(2.5)
    await s.point(s.out("0.075"))
    await s.wait(1.5)
    await s.point(s.out("0.126"))
    await s.wait(2)
    await s.point(s.out("covered"))
    await s.wait(2)


async def weights(s):
    await go(s, thumb(s, "Selection strength k"), top=60)
    await s.point(thumb(s, "Selection strength k"))
    await s.wait(3)
    await s.point(s.out("Effective sample size"), dx=0.93)
    await s.wait(3.5)
    await s.slide("Selection strength k", -6, pause=0.3)
    await s.wait(1.2)
    await s.point(s.out("Effective sample size"), dx=0.93)
    await s.wait(2.5)


async def decide(s):
    await go(s, thumb(s, "Accounts to add"), top=60)
    await s.wait(1.5)
    await s.point(thumb(s, "Accounts to add"))
    await s.wait(3)
    await s.point(s.out("Extra renewals"))
    await s.wait(2.5)
    await s.point(s.out("$3.03M"))
    await s.wait(2)


async def decide_move(s):
    await s.choose("Chosen", "Highest expected ARR gain")
    await s.until("$7.33M")
    await s.wait(1.5)
    await s.point(s.out("Extra renewals"))
    await s.wait(2)
    await s.point(s.out("$7.33M"))
    await s.wait(3)


async def exercise(s):
    await go(s, "Exercise 1", top=110)
    await s.wait(5.5)
    await fill_and_run(s, "ex1_att", "effect_draws[:, treated].mean()", "# TODO: posterior mean of the average effect")
    await s.until("Exercise 1: Correct")
    await s.point(s.out("Exercise 1:"))
    await s.wait(2)


async def recap(s):
    await go(s, "Recap", top=110)
    await s.point(s.out("Module 5 takes the same workflow"), dx=0.02, dy=1.6)
    await s.wait(5)


SCENES = [
    Scene("Module four is about estimation. What did guided onboarding do to renewals, "
          "and what would extending it be worth?", warm, title_card=True),
    Scene("The accounts are simulated, so the answer key is on screen. The raw renewal gap is under three points. "
          "The true average effect is eleven and a half, and it is larger for the accounts that were onboarded.", gap,
          caption="The accounts are simulated, so the answer key is on screen. The raw renewal gap is under 3 points. "
                  "The true average effect is 11.5, and it is larger for the accounts that were onboarded."),
    Scene("First, a warning about regression. The effect is fourteen points in stratum A and two in stratum B, "
          "so the average effect is eight. The regression adjusts for the stratum correctly, "
          "and still reports five point two.", toy,
          caption="First, a warning about regression. The effect is 14 points in stratum A and 2 in stratum B, "
                  "so the average effect is 8. The regression adjusts for the stratum correctly, "
                  "and still reports 5.2."),
    Scene("It weights each stratum by how close treatment is to a coin flip. "
          "Set both treated shares to one half, and the coefficient lands next to the average effect. "
          "Eight point one, against eight.", toy_move,
          caption="It weights each stratum by how close treatment is to a coin flip. "
                  "Set both treated shares to one half, and the coefficient lands next to the average effect. "
                  "8.1, against 8."),
    Scene("So the module computes the estimand from a model's predictions instead. "
          "A pie M C model for renewal has to pass the diagnostics gate first. "
          "Zero divergences, and an R hat of one point zero zero two.", diag,
          caption="So the module computes the estimand from a model's predictions instead. "
                  "A PyMC model for renewal has to pass the diagnostics gate first. "
                  "Zero divergences, and an R-hat of 1.002."),
    Scene("Then predict every account with onboarding switched on, and again with it switched off. "
          "One fit gives a posterior for every estimand. "
          "The average effect is about ten points, with an interval from seven and a half to twelve point six. "
          "Every interval covers the truth.", estimands,
          caption="Then predict every account with onboarding switched on, and again with it switched off. "
                  "One fit gives a posterior for every estimand. "
                  "The average effect is about 10 points, with an interval from 7.5 to 12.6. "
                  "Every interval covers the truth."),
    Scene("The module also covers propensity weights, and how they fail. "
          "With strong selection into treatment, the effective sample size is two hundred sixty-two out of a thousand. "
          "Weaken the selection, and it rises to seven hundred sixty-two.", weights,
          caption="The module also covers propensity weights, and how they fail. "
                  "With strong selection into treatment, the effective sample size is 262 out of 1,000. "
                  "Weaken the selection, and it rises to 762."),
    Scene("Last, the posterior becomes a decision. Onboard eight hundred more accounts at random, "
          "and the model expects seventy-three extra renewals, and about three million dollars of renewed revenue.",
          decide,
          caption="Last, the posterior becomes a decision. Onboard 800 more accounts at random, "
                  "and the model expects 73 extra renewals, and about $3 million of renewed revenue."),
    Scene("Choose the accounts with the highest expected revenue gain instead. "
          "Ninety extra renewals, and more than seven million dollars.", decide_move,
          caption="Choose the accounts with the highest expected revenue gain instead. "
                  "90 extra renewals, and more than $7 million."),
    Scene("Then it is your turn. Exercise one asks for the average effect on the onboarded accounts. "
          "Take their columns of the effect matrix, and average. "
          "The checker compares your answer with the simulated truth.", exercise),
    Scene("Next, module five takes the same workflow to real N F L fourth-down decisions, "
          "where there is no answer key.", recap,
          caption="Next, module five takes the same workflow to real NFL fourth-down decisions, "
                  "where there is no answer key."),
]

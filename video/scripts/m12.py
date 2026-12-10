"""Demo for module 12: sensitivity analysis and Bayesian decisions."""
from make import Scene

NOTEBOOK = "12_sensitivity_decisions.py"
TITLE = "Module 12 · Sensitivity analysis and Bayesian decisions"
SUBTITLE = "Should we fund onboarding for everyone, and how sure are you?"
READY = ["Exercise 6: Not attempted yet", "Draft memo to the CFO"]
READY_TIMEOUT = 400

# Fold long code so each control sits next to its result.
HIDE = ["ck.check.", "label=\"Naive gap\"", "def sensitivity_contour", "r2_t_slider = mo.ui.slider",
        "full_benchmark_table = ", "sens_model = build_outcome_model", "ate_sens_draws = ", "def sensitivity_draws",
        "prior_scale = mo.ui.slider", "def sensitivity_prior_plot", "COST_DEFAULT = {", "def net_dollars",
        "mo.hstack([cost_smb, cost_mid, cost_ent]", "def decision_table", "def executive_memo"]


async def go(s, target, top=90, hold=0.0):
    """Scroll to target, then correct once: outputs far down the page settle their height late."""
    await s.show(target, top=top, settle=1.0)
    await s.show(target, top=top, settle=0.5)
    if hold:
        await s.wait(hold)


def dropdown(s, label, nth=0):
    return s.page.locator("marimo-dropdown").filter(has_text=label).locator("select").nth(nth)


def thumb(s, label):
    return s.page.locator("marimo-slider").filter(has_text=label).locator("[role=slider]").first


async def estimate(s):
    await go(s, s.out("Backdoor-adjusted"), top=250)
    await s.point(s.out("Backdoor-adjusted"), dy=1.6)
    await s.wait(8)
    await s.point(s.out("True ATE"), dy=1.6)


async def confounder(s):
    await go(s, "Move the confounder yourself", top=24, hold=4)
    await s.slide("R² of U with treatment", 14, pause=0.2)
    await s.wait(1.5)
    await s.slide("R² of U with outcome", 30, pause=0.12)
    await s.wait(1.5)
    await s.point(s.out("Estimate if U inflated it"), dy=1.6)
    await s.wait(3)
    await s.point(s.out("Estimate if U masked it"), dy=1.6)


async def benchmark(s):
    await go(s, "Reading it", top=40)
    await s.point(s.out("Robustness value:"))
    await s.wait(11)
    await s.point(s.out("1× usage_pre"))


async def bayes(s):
    await go(s, "4b. Add the hidden confounder", top=30, hold=1.5)
    await s.point(s.out("Max R-hat").last)
    await s.wait(2.5)
    plot = s.cell("sens_model = build_outcome_model").locator(".output-area img").first
    await go(s, plot, top=150)
    await s.point(plot, dx=0.5, dy=0.4)


async def prior(s):
    k = "Sensitivity prior scale k"
    await go(s, thumb(s, k), top=14, hold=2)
    await s.slide(k, 5, pause=0.7)
    await s.wait(1.5)
    await s.point(s.out("Posterior mean ATE"), dx=2.2, dy=1.7)
    await s.wait(6)
    await s.slide(k, -5, pause=0.6)
    await s.wait(1.5)


async def decision(s):
    await go(s, s.out("Cost per SMB account"), top=30, hold=6)
    await s.point(s.out("effect is 'significant'"))
    await s.wait(4)
    await s.point(s.page.locator(".output-area").get_by_text("do not fund", exact=True).first)


async def direction(s):
    select = dropdown(s, "What you believe about hidden selection", 1)
    await s.point(select)
    await s.wait(3)
    await select.select_option(label="CSMs pick strugglers (hidden selection masks the effect)")
    await s.wait(4)
    await s.point(s.out("fund?"), dy=7.0)


async def exercise(s):
    await go(s, "Exercise 6", top=40, hold=9)
    await s.fill_blank("ex6_arr_threshold", 'COST_DEFAULT["Enterprise"] / (beta_draws[:, 2].mean() / 100)')
    await s.until("Exercise 6: Correct")
    await s.point(s.out("Exercise 6:"))


async def memo(s):
    await go(s, s.out("Draft memo to the CFO"), top=50)
    await s.point(s.out("Draft memo to the CFO"), dx=0.5, dy=2.5)


async def recap(s):
    await go(s, "Recap", top=60)
    await s.point(s.out("the capstones."), dx=0.1, dy=1.5)


SCENES = [
    Scene("Module twelve goes back to the onboarding program, with the question the C F O asks. "
          "Should we fund it for everyone, and how sure are you?", title_card=True,
          caption="Module 12 goes back to the onboarding program, with the question the CFO asks. "
                  "Should we fund it for everyone, and how sure are you?"),
    Scene("Start with the estimate we are about to stress. "
          "Adjusted for segment and early usage, onboarding adds about nine point seven points of net revenue retention. "
          "The data is simulated, so a third tile shows the truth, and with real data you would not have it.", estimate,
          caption="Start with the estimate we are about to stress. "
                  "Adjusted for segment and early usage, onboarding adds about 9.7 points of net revenue retention. "
                  "The data is simulated, so a third tile shows the truth, and with real data you would not have it."),
    Scene("How strong would a hidden confounder have to be to change that? "
          "Drag its link to treatment, and its link to the outcome. "
          "The blue star moves, and the tiles show the estimate if the confounder had inflated it, or masked it.", confounder),
    Scene("The robustness value is thirty eight percent. "
          "A hidden confounder would have to explain that share of the leftover variance in both onboarding and retention "
          "to take the effect to zero. "
          "One as strong as early usage would still leave about four point four points.", benchmark,
          caption="The robustness value is 38%. "
                  "A hidden confounder would have to explain that share of the leftover variance in both onboarding and retention "
                  "to take the effect to zero. "
                  "One as strong as early usage would still leave about 4.4 points."),
    Scene("The Bayesian version puts the hidden confounder in the model. "
          "The diagnostics pass. "
          "But the posterior of the bias is its prior, because the data cannot inform it.", bayes),
    Scene("So the sensitivity prior is yours to state. "
          "Widen it, and the posterior of the effect widens with it. "
          "At k equals one, the ninety percent interval runs from one point seven to eighteen points.", prior,
          caption="So the sensitivity prior is yours to state. "
                  "Widen it, and the posterior of the effect widens with it. "
                  "At k = 1, the 90% interval runs from 1.7 to 18 points."),
    Scene("The C F O asked for a decision, not an effect. "
          "So give each segment a cost, and average the dollars over the posterior. "
          "Every segment has a significant effect, and Enterprise still should not be funded.", decision,
          caption="The CFO asked for a decision, not an effect. "
                  "So give each segment a cost, and average the dollars over the posterior. "
                  "Every segment has a significant effect, and Enterprise still should not be funded."),
    Scene("Now suppose you believe managers pick struggling accounts, so hidden selection can only mask the effect. "
          "Enterprise flips to fund, with a fifty two percent chance of paying off. "
          "That decision hangs on a belief these data cannot settle.", direction,
          caption="Now suppose you believe managers pick struggling accounts, so hidden selection can only mask the effect. "
                  "Enterprise flips to fund, with a 52% chance of paying off. "
                  "That decision hangs on a belief these data cannot settle."),
    Scene("Then it is your turn. "
          "Exercise six asks for the contract size above which onboarding an Enterprise account pays. "
          "Divide the cost by the effect, run the cell, and the checker turns to correct.", exercise,
          caption="Then it is your turn. "
                  "Exercise 6 asks for the contract size above which onboarding an Enterprise account pays. "
                  "Divide the cost by the effect, run the cell, and the checker turns to correct."),
    Scene("The module ends with a draft memo to the C F O. "
          "Decision first, then the estimand, the assumptions, and what would change the answer.", memo,
          caption="The module ends with a draft memo to the CFO. "
                  "Decision first, then the estimand, the assumptions, and what would change the answer."),
    Scene("Next come the capstones. "
          "One walks the full workflow on a question from your own company. "
          "The other does the same on real N F L data.", recap,
          caption="Next come the capstones. "
                  "One walks the full workflow on a question from your own company. "
                  "The other does the same on real NFL data."),
]

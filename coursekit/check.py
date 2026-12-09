"""Exercise helpers: answer checkers, hints and revealable solutions for marimo."""
from __future__ import annotations

import marimo as mo
import numpy as np


def _todo(label):
    return mo.callout(mo.md(f"**{label}** Not attempted yet. Replace the `None` in the cell above."),
                      kind="neutral")


def number(value, truth, tol, label="Check:", fmt=".3f"):
    """Compare a numeric answer with the known truth, within +/- tol."""
    if value is None:
        return _todo(label)
    if truth is None:
        return mo.callout(mo.md(f"**{label}** You got `{float(value):{fmt}}`. This is your own "
                                "data, so there is no answer key. Sanity-check it instead."),
                          kind="info")
    value = float(value)
    if not np.isfinite(value):
        return mo.callout(mo.md(f"**{label}** Your answer is not a finite number."), kind="danger")
    if abs(value - truth) <= tol:
        return mo.callout(mo.md(f"**{label}** Correct. You got `{value:{fmt}}`; the truth is "
                                f"`{truth:{fmt}}`."), kind="success")
    direction = "high" if value > truth else "low"
    return mo.callout(mo.md(f"**{label}** `{value:{fmt}}` is too {direction} (more than {tol:g} "
                            "from the truth). Re-read the hint, then try again."), kind="warn")


def interval(lo, hi, truth, label="Check:", max_width=None, fmt=".3f"):
    """Check that a credible interval covers the truth (and is not uselessly wide)."""
    if lo is None or hi is None:
        return _todo(label)
    lo, hi = float(lo), float(hi)
    if truth is None:
        return mo.callout(mo.md(f"**{label}** Interval `[{lo:{fmt}}, {hi:{fmt}}]`. No answer key "
                                "for your own data."), kind="info")
    if not lo <= truth <= hi:
        return mo.callout(mo.md(f"**{label}** `[{lo:{fmt}}, {hi:{fmt}}]` misses the true value. "
                                "Something is biasing the estimate."), kind="warn")
    if max_width is not None and hi - lo > max_width:
        return mo.callout(mo.md(f"**{label}** The interval covers the truth but is wider than "
                                f"{max_width:g}. Check the model before trusting it."), kind="warn")
    return mo.callout(mo.md(f"**{label}** Correct. `[{lo:{fmt}}, {hi:{fmt}}]` covers the truth, "
                            f"`{truth:{fmt}}`."), kind="success")


def choice(value, correct, label="Check:", why=""):
    """Check a multiple-choice or set-valued answer."""
    if value is None:
        return _todo(label)
    norm = lambda v: {v} if isinstance(v, (str, int, bool)) else set(v)
    if norm(value) == norm(correct):
        return mo.callout(mo.md(f"**{label}** Correct. {why}"), kind="success")
    return mo.callout(mo.md(f"**{label}** Not that one. Try again before opening the solution."),
                      kind="warn")


def passed(condition, label="Check:", ok="Correct.", fail="Not yet."):
    """Check an arbitrary condition. Pass None for 'not attempted'."""
    if condition is None:
        return _todo(label)
    return mo.callout(mo.md(f"**{label}** {ok if condition else fail}"),
                      kind="success" if condition else "warn")


def hint(text, title="Hint"):
    return mo.accordion({title: mo.md(text)})


def solution(code, notes="", title="Show solution"):
    """A collapsed reference solution. `code` is shown as Python, `notes` as markdown."""
    body = f"```python\n{code.strip()}\n```"
    if notes:
        body += f"\n\n{notes}"
    return mo.accordion({title: mo.md(body)})


def brief(title, body):
    """An open-ended, stakeholder-style brief."""
    return mo.callout(mo.md(f"### Brief: {title}\n\n{body}"), kind="info")


def diagnostics(idata, var_names=None):
    """Pass/fail table for the checks that must pass before reading any parameter."""
    import arviz as az

    try:
        summ = az.summary(idata, var_names=var_names)
    except ValueError as err:
        return mo.callout(mo.md(f"Could not summarise the fit ({err}). A zero-length parameter "
                                "causes this; pass `var_names` to leave it out."), kind="danger")
    n_div = int(idata["sample_stats"]["diverging"].sum().item())
    rhat, ess_b, ess_t = float(summ["r_hat"].max()), float(summ["ess_bulk"].min()), float(summ["ess_tail"].min())
    rows = [
        ("Divergences", f"{n_div}", n_div == 0),
        ("Max R-hat", f"{rhat:.3f}", rhat < 1.01),
        ("Min bulk ESS", f"{ess_b:.0f}", ess_b > 400),
        ("Min tail ESS", f"{ess_t:.0f}", ess_t > 400),
    ]
    ok = all(r[2] for r in rows)
    table = "| Check | Value | Pass |\n|---|---|---|\n" + "\n".join(
        f"| {a} | {b} | {'yes' if c else '**NO**'} |" for a, b, c in rows)
    return mo.callout(mo.md(table), kind="success" if ok else "danger")

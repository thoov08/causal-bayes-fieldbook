# Demo videos

One narrated walkthrough per notebook. A demo is a scene script in `video/scripts/`; the
recorder in `video/make.py` turns it into `video/out/<key>.mp4` and `<key>.vtt`.

```bash
uv run video/make.py m01            # record one demo
uv run video/make.py m01 --shots    # also save a still at the end of every scene
```

The first run downloads the Kokoro speech model (about 350 MB) into `video/.models/`. The
recorder copies the notebook into `video/.work/`, opens it with `marimo edit` in a headless
browser, runs every cell, then plays the scenes while capturing frames. Nothing it types
reaches the real notebook.

## Writing a scene script

`video/scripts/m01.py` is the reference. A script defines:

- `NOTEBOOK`, `TITLE`, `SUBTITLE` for the title card.
- `READY`: text that appears in rendered output only once the whole notebook has run. Recording
  starts when all of it is present. Set `READY_TIMEOUT` (seconds) for slow notebooks.
- `HIDE` (optional): substrings of cells whose code should be folded in the recording copy, so
  a control and its result fit on one screen.
- `SCENES`: a list of `Scene(say, do, caption=None, title_card=False)`.

`say` is spoken one sentence at a time and shown as captions. Give `caption` when the spoken
form is spelled out for the voice ("N F L", "pie M C", "do why", "R hat"); it must have the same
number of sentences as `say`. `do` is an async function that receives a `Stage`:

| Call | Effect |
|---|---|
| `s.show(target, top=90)` | smooth-scroll a heading (string) or locator to `top` px from the top |
| `s.out(text)` | locator for rendered output containing text (never the code editor) |
| `s.cell(text)` | the cell whose code or output contains text |
| `s.point(locator)` / `s.click(locator)` | move the pointer, optionally click |
| `s.choose(label, option)` | pick a dropdown option |
| `s.slide(label, steps)` | nudge a slider by a number of steps |
| `s.fill_blank(variable, code)` | replace the `None` in an exercise cell and run it |
| `s.open(text)` | open an accordion such as "Show solution" |
| `s.until(text)` | wait until output contains text, after something re-runs |
| `s.wait(seconds)` | hold |

`s.page` is the Playwright page for anything else. marimo widgets live in shadow roots under
`marimo-slider`, `marimo-dropdown`, `marimo-radio`, `marimo-switch` and so on; Playwright
locators reach inside them.

## Things that bite

- Widget host elements (`marimo-slider`, `marimo-dropdown`) have no box. Scroll or point to the
  inner `[role=slider]` or `select`.
- A long scroll can land short, because marimo mounts off-screen cells lazily and the layout
  shifts. The existing scripts walk the page once behind the title card and re-check each scroll.
- `s.out(text)` takes the first match in the notebook. Scope repeated labels to their cell.
- `mo.ui.range_slider` only reports a value on pointer release, so drag it; arrow keys do nothing.
- Tall outputs are capped with an inner scrollbar. Some scripts lift the cap or click expand.

## Rules

- Every number spoken must be on screen at that moment and match it. Record with `--shots`
  and read the stills before trusting a script.
- A scene's actions and its narration run together. The scene ends when both have finished,
  so add `s.wait` if the picture should hold while a long sentence plays.
- Keep what is being described in the upper two thirds of the frame; captions cover the bottom.
- Do not trigger a slow re-run on camera. Changing a value upstream of an MCMC fit re-runs it.

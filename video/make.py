# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["playwright==1.57.0", "kokoro-onnx", "soundfile", "numpy", "imageio-ffmpeg"]
# ///
"""Record a narrated demo of one course notebook.

    uv run video/make.py m01            # writes video/out/m01.mp4 and m01.vtt
    uv run video/make.py m01 --shots    # also saves a still at the end of every scene

A demo is a Python file in video/scripts/ that defines NOTEBOOK, TITLE, SUBTITLE, READY and SCENES,
and optionally HIDE (substrings of cells whose code should be folded so the output is on screen).
The notebook is copied to video/.work/ first, so typing into cells never touches the original.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib.util
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS, WORK, OUT = HERE / ".models", HERE / ".work", HERE / "out"
MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
VOICE, SPEED, SR = "af_heart", 0.93, 24_000
VIEW_W, VIEW_H, SCALE, FPS = 1280, 720, 1.5, 30
SENTENCE_GAP, SCENE_GAP, LEAD = 0.45, 0.9, 0.4


@dataclass
class Scene:
    say: str                      # narration; also the captions unless `caption` is given
    do: Callable[["Stage"], Awaitable[None]] | None = None
    caption: str | None = None    # on-screen text when the spoken form is spelled phonetically
    title_card: bool = False


# ---------------------------------------------------------------- narration

def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+", " ".join(text.split())) if s.strip()]


class Voice:
    def __init__(self):
        MODELS.mkdir(exist_ok=True)
        for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
            if not (MODELS / name).exists():
                sys.stderr.write(f"downloading {name}\n")
                urllib.request.urlretrieve(MODEL_URL + name, MODELS / name)
        from kokoro_onnx import Kokoro
        self.tts = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))
        self.cache = WORK / "tts"
        self.cache.mkdir(parents=True, exist_ok=True)

    def speak(self, text: str) -> np.ndarray:
        key = hashlib.sha1(f"{VOICE}|{SPEED}|{text}".encode()).hexdigest()[:16]
        path = self.cache / f"{key}.wav"
        if path.exists():
            return sf.read(path, dtype="float32")[0]
        audio, sr = self.tts.create(text, voice=VOICE, speed=SPEED, lang="en-us")
        assert sr == SR
        audio = trim(np.asarray(audio, dtype="float32"))
        sf.write(path, audio, SR)
        return audio


def trim(audio: np.ndarray, floor: float = 0.01, keep: float = 0.04) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > floor)
    if loud.size == 0:
        return audio
    pad = int(keep * SR)
    return audio[max(loud[0] - pad, 0): loud[-1] + pad]


# ---------------------------------------------------------------- browser helpers

OVERLAY_JS = r"""
() => {
  const css = document.createElement('style');
  css.textContent = `
    #demo-cursor{position:fixed;z-index:100000;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;
      background:rgba(47,111,222,.28);border:2px solid rgba(47,111,222,.95);pointer-events:none;left:640px;top:360px;
      transition:transform .12s ease}
    #demo-cursor.down{transform:scale(.6);background:rgba(47,111,222,.6)}
    #demo-caption{position:fixed;z-index:99999;left:50%;bottom:26px;transform:translateX(-50%);max-width:880px;
      padding:10px 18px;border-radius:10px;background:rgba(16,24,40,.88);color:#fff;font:500 17px/1.4 system-ui,sans-serif;
      text-align:center;pointer-events:none;opacity:0;transition:opacity .18s ease}
    #demo-caption.on{opacity:1}
    #demo-title{position:fixed;z-index:99998;inset:0;background:#101828;color:#fff;display:flex;flex-direction:column;
      justify-content:center;padding:0 110px;font-family:system-ui,sans-serif;transition:opacity .6s ease}
    #demo-title .k{font:600 15px/1 system-ui;letter-spacing:.16em;text-transform:uppercase;color:#8fb4ff;margin-bottom:18px}
    #demo-title h1{font:650 52px/1.1 system-ui;margin:0 0 16px}
    #demo-title p{font:400 22px/1.4 system-ui;color:#c9d3e6;margin:0;max-width:820px}
    #demo-title.off{opacity:0}
  `;
  document.head.appendChild(css);
  for (const id of ['demo-cursor', 'demo-caption']) {
    const el = document.createElement('div'); el.id = id; document.body.appendChild(el);
  }
  const cur = document.getElementById('demo-cursor');
  addEventListener('mousemove', e => { cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', () => cur.classList.add('down'), true);
  addEventListener('mouseup', () => cur.classList.remove('down'), true);
}
"""


class Stage:
    """What a scene can do to the page. Every method is paced for a viewer, not for speed."""

    def __init__(self, page):
        self.page = page
        self.xy = (VIEW_W / 2, VIEW_H / 2)

    def cell(self, text: str):
        """The notebook cell (output and editor) containing `text`."""
        return self.page.locator(".marimo-cell").filter(has_text=text).first

    def out(self, text: str):
        """Rendered output containing `text` (never the code editor)."""
        return self.page.locator(".output-area").get_by_text(text).first

    def heading(self, text: str):
        return self.page.locator("h1, h2, h3").filter(has_text=text).first

    async def wait(self, seconds: float):
        await self.page.wait_for_timeout(int(seconds * 1000))

    async def until(self, text: str, timeout: float = 120):
        """Wait until rendered output contains `text`, for example after a cell re-runs."""
        await self.out(text).wait_for(state="attached", timeout=timeout * 1000)

    async def show(self, target, top: int = 90, settle: float = 0.9):
        """Scroll smoothly until `target` sits `top` pixels below the top of the window."""
        loc = self.heading(target) if isinstance(target, str) else target
        await loc.wait_for(state="attached", timeout=30_000)
        await loc.evaluate(
            """(el, top) => { const app = document.getElementById('App');
                 app.scrollTo({top: app.scrollTop + el.getBoundingClientRect().top - top, behavior: 'smooth'}); }""", top)
        await self.wait(settle)

    async def point(self, loc, dx: float = 0.5, dy: float = 0.5):
        box = await loc.bounding_box()
        x, y = box["x"] + box["width"] * dx, box["y"] + box["height"] * dy
        dist = ((x - self.xy[0]) ** 2 + (y - self.xy[1]) ** 2) ** 0.5
        steps = max(int(dist / 14), 8)
        for i in range(1, steps + 1):
            f = i / steps
            f = f * f * (3 - 2 * f)
            await self.page.mouse.move(self.xy[0] + (x - self.xy[0]) * f, self.xy[1] + (y - self.xy[1]) * f)
            await self.page.wait_for_timeout(12)
        self.xy = (x, y)

    async def click(self, loc, **kw):
        await self.point(loc, **kw)
        await self.wait(0.15)
        await self.page.mouse.down()
        await self.wait(0.09)
        await self.page.mouse.up()
        await self.wait(0.25)

    async def choose(self, label: str, option: str):
        """Pick an option in the dropdown labelled `label`."""
        select = self.page.locator("marimo-dropdown").filter(has_text=label).locator("select").first
        await self.point(select)
        await self.wait(0.2)
        await select.select_option(label=option)
        await self.wait(0.4)

    async def slide(self, label: str, steps: int, pause: float = 0.11):
        """Move the slider labelled `label` by `steps` increments (negative moves left)."""
        thumb = self.page.locator("marimo-slider").filter(has_text=label).locator("[role=slider]").first
        await self.point(thumb)
        await thumb.focus()
        for _ in range(abs(steps)):
            await self.page.keyboard.press("ArrowRight" if steps > 0 else "ArrowLeft")
            await self.wait(pause)

    async def fill_blank(self, variable: str, code: str, run: bool = True):
        """Replace the `None` in an exercise cell's `variable = None` line with `code`, then run it."""
        line = self.page.locator(".cm-line").filter(has_text=f"{variable} = None").first
        await self.point(line, dx=0.3)
        token = line.get_by_text("None", exact=True).first
        await self.point(token)
        await self.page.mouse.dblclick(*self.xy)
        await self.wait(0.4)
        await self.page.keyboard.type(code, delay=42)
        await self.wait(0.5)
        if run:
            await self.page.keyboard.press("ControlOrMeta+Enter")
            await self.wait(0.6)

    async def open(self, text: str, within=None):
        """Click an accordion header such as a hint or a solution."""
        scope = within or self.page
        await self.click(scope.get_by_role("button", name=text).first)


# ---------------------------------------------------------------- recording

def prepare_notebook(name: str, hide: list[str]) -> Path:
    """Copy the notebook, also folding the code of any cell that contains a HIDE string."""
    WORK.mkdir(exist_ok=True)
    head, *cells = re.split(r"(?m)^@app\.cell(?:\(hide_code=True\))?\n", (ROOT / "notebooks" / name).read_text())
    marks = re.findall(r"(?m)^@app\.cell(?:\(hide_code=True\))?\n", (ROOT / "notebooks" / name).read_text())
    out = [head]
    for mark, cell in zip(marks, cells):
        out.append(("@app.cell(hide_code=True)\n" if any(h in cell for h in hide) else mark) + cell)
    copy = WORK / name
    copy.write_text("".join(out))
    # marimo restores saved outputs on reopen, which would satisfy READY before anything has run.
    (WORK / "__marimo__" / "session" / f"{name}.json").unlink(missing_ok=True)
    return copy


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def record(demo, key: str, shots: bool):
    from playwright.async_api import async_playwright

    voice = Voice()
    spoken = [[voice.speak(s) for s in sentences(sc.say)] for sc in demo.SCENES]
    shown = [sentences(sc.caption or sc.say) for sc in demo.SCENES]
    for sc, a, b in zip(demo.SCENES, spoken, shown):
        assert len(a) == len(b), f"caption and narration differ in sentence count: {sc.say[:50]}"

    copy = prepare_notebook(demo.NOTEBOOK, demo.HIDE)
    port = free_port()
    log = open(WORK / f"{key}_marimo.log", "w")
    server = subprocess.Popen(["uv", "run", "marimo", "edit", str(copy), "--headless", "--no-token", "--port", str(port)],
                              cwd=ROOT, stdout=log, stderr=log)
    frames_dir = WORK / f"{key}_frames"
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir()
    frames: list[tuple[float, str]] = []
    cues: list[tuple[float, float, str]] = []
    clips: list[tuple[float, np.ndarray]] = []
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=[f"--force-device-scale-factor={SCALE}"])  # 1080p frames
            ctx = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=SCALE)
            page = await ctx.new_page()
            for _ in range(60):
                try:
                    await page.goto(f"http://localhost:{port}", wait_until="networkidle")
                    break
                except Exception:
                    await asyncio.sleep(1)
            await page.locator(".marimo-cell").first.wait_for(timeout=60_000)
            await page.wait_for_timeout(2500)
            if await page.locator(".marimo-cell.needs-run").count():       # autorun on startup is off
                await page.locator('[data-testid="run-button"]').last.click()
            for text in demo.READY:
                await page.locator(".output-area").get_by_text(text).first.wait_for(state="attached", timeout=demo.READY_TIMEOUT * 1000)
            await page.wait_for_timeout(1500)
            await page.evaluate(OVERLAY_JS)
            await page.evaluate("""() => { for (const el of document.querySelectorAll('input, [class*=filename]'))
                 if ((el.value || el.textContent || '').includes('.work/')) el.style.visibility = 'hidden';
                 document.activeElement && document.activeElement.blur(); }""")
            if demo.SCENES[0].title_card:
                await page.evaluate("""([t, s, k]) => { const d = document.createElement('div'); d.id = 'demo-title';
                     d.innerHTML = `<div class="k"></div><h1></h1><p></p>`; d.children[0].textContent = k;
                     d.children[1].textContent = t; d.children[2].textContent = s; document.body.appendChild(d); }""",
                                    [demo.TITLE, demo.SUBTITLE, demo.KICKER])
                await page.evaluate("() => document.getElementById('demo-cursor').style.opacity = 0")
            stage = Stage(page)
            await page.mouse.move(*stage.xy)

            cdp = await ctx.new_cdp_session(page)
            t0 = None

            def on_frame(event):
                nonlocal t0
                now = time.monotonic()
                t0 = t0 or now
                path = frames_dir / f"{len(frames):06d}.jpg"
                path.write_bytes(base64.b64decode(event["data"]))
                frames.append((now - t0, path.name))
                asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]}))

            cdp.on("Page.screencastFrame", on_frame)
            await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "everyNthFrame": 1,
                                                    "maxWidth": int(VIEW_W * SCALE), "maxHeight": int(VIEW_H * SCALE)})
            await page.mouse.move(stage.xy[0] + 1, stage.xy[1])      # force a first frame
            while t0 is None:
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.5)

            async def narrate(start: float, audio: list[np.ndarray], text: list[str]):
                at = start + LEAD
                for clip, line in zip(audio, text):
                    await asyncio.sleep(max(at - (time.monotonic() - t0), 0))
                    dur = len(clip) / SR
                    clips.append((at, clip))
                    cues.append((at, at + dur, line))
                    await page.evaluate("t => { const c = document.getElementById('demo-caption'); c.textContent = t; c.classList.add('on'); }", line)
                    at += dur + SENTENCE_GAP
                await asyncio.sleep(max(at - SENTENCE_GAP - (time.monotonic() - t0), 0))
                await page.evaluate("() => document.getElementById('demo-caption').classList.remove('on')")

            async def act(sc: Scene):
                if sc.do:
                    await asyncio.sleep(LEAD)
                    await sc.do(stage)

            for i, (sc, audio, text) in enumerate(zip(demo.SCENES, spoken, shown)):
                start = time.monotonic() - t0
                await asyncio.gather(narrate(start, audio, text), act(sc))
                if sc.title_card:
                    await page.evaluate("() => { document.getElementById('demo-title').classList.add('off'); document.getElementById('demo-cursor').style.opacity = 1; }")
                    await asyncio.sleep(0.7)
                    await page.evaluate("() => document.getElementById('demo-title').remove()")
                if shots:
                    await page.screenshot(path=str(OUT / f"{key}_scene{i + 1:02d}.png"))
                sys.stderr.write(f"scene {i + 1}/{len(demo.SCENES)} done at {time.monotonic() - t0:5.1f}s\n")
                await asyncio.sleep(SCENE_GAP)
            await asyncio.sleep(0.8)
            total = time.monotonic() - t0
            await cdp.send("Page.stopScreencast")
            await browser.close()
    finally:
        server.terminate()
        log.close()
    return frames_dir, frames, clips, cues, total


def assemble(key: str, frames_dir: Path, frames, clips, cues, total: float):
    import imageio_ffmpeg

    track = np.zeros(int((total + 0.5) * SR), dtype="float32")
    for at, clip in clips:
        i = int(at * SR)
        track[i:i + len(clip)] += clip[: len(track) - i]
    wav = WORK / f"{key}.wav"
    sf.write(wav, track, SR)

    listing = WORK / f"{key}_frames.txt"
    lines = ["ffconcat version 1.0"]
    for (t, name), nxt in zip(frames, [f[0] for f in frames[1:]] + [total]):
        lines += [f"file '{frames_dir / name}'", f"duration {max(nxt - t, 0.001):.4f}"]
    lines.append(f"file '{frames_dir / frames[-1][1]}'")
    listing.write_text("\n".join(lines))

    out = OUT / f"{key}.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
           "-i", str(wav), "-vf", f"fps={FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=lanczos,format=yuv420p",
           "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
           "-tune", "stillimage", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-t", f"{total:.2f}", str(out)]
    subprocess.run(cmd, check=True)

    def stamp(t):
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"
    (OUT / f"{key}.vtt").write_text("WEBVTT\n\n" + "\n\n".join(f"{stamp(a)} --> {stamp(b)}\n{line}" for a, b, line in cues) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key", help="script name in video/scripts, for example m01")
    ap.add_argument("--shots", action="store_true", help="save a still at the end of each scene")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location(args.key, HERE / "scripts" / f"{args.key}.py")
    demo = importlib.util.module_from_spec(spec)
    sys.modules["make"] = sys.modules[__name__]
    spec.loader.exec_module(demo)
    for attr, default in (("KICKER", "Causal Bayes Fieldbook"), ("READY_TIMEOUT", 180), ("HIDE", [])):
        if not hasattr(demo, attr):
            setattr(demo, attr, default)
    OUT.mkdir(exist_ok=True)
    result = asyncio.run(record(demo, args.key, args.shots))
    out = assemble(args.key, *result)
    sys.stderr.write(f"wrote {out} ({result[-1]:.1f}s, {len(result[1])} frames, {out.stat().st_size / 1e6:.1f} MB)\n")


if __name__ == "__main__":
    main()

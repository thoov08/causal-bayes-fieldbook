"""Show a module's narrated walkthrough inside its notebook.

The videos are not stored in git. `video/fetch.sh` downloads them from the repository's
release, and `uv run video/make.py <key>` records one from scratch.
"""
from __future__ import annotations

from pathlib import Path

import marimo as mo

VIDEO_DIR = Path(__file__).resolve().parent.parent / "video" / "out"


def player(key: str):
    """A collapsed player for `video/out/<key>.mp4`, or a note on how to get the file."""
    path = VIDEO_DIR / f"{key}.mp4"
    if not path.exists():
        return mo.accordion({"Watch the walkthrough": mo.md(
            f"The video for this notebook is not on this machine. Run `sh video/fetch.sh` to download "
            f"all of them, or `uv run video/make.py {key}` to record this one.")})
    return mo.accordion({"Watch the walkthrough": mo.lazy(lambda: mo.video(src=path, controls=True, width="100%", rounded=True))})

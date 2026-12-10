#!/bin/sh
# Download the narrated walkthroughs from the repository's release into video/out/.
# Needs the GitHub CLI, signed in to an account that can read this repository.
set -e
cd "$(dirname "$0")/.."
mkdir -p video/out
gh release download demo-videos --pattern '*.mp4' --pattern '*.vtt' --dir video/out --clobber
echo "Videos are in video/out/. Each notebook shows its own under 'Watch the walkthrough'."

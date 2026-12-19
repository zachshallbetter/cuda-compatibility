#!/bin/sh
set -eu

cd "$(git rev-parse --show-toplevel)"
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT
dest=docs/diagrams/launcher-flow

projections show -p launcher-flow --trust --theme dark --fit \
    --max-width 720 --max-height 480 --png "$scratch/launcher-still.png"
for route in native fallback unsupported; do
    projections show -p launcher-flow --trust --theme dark --fit \
        --max-width 720 --max-height 480 --entity "$route" --png "$scratch/$route.png"
done

python3 - "$scratch" "$dest" <<'PY'
from pathlib import Path
from PIL import Image
import sys

scratch, dest = map(Path, sys.argv[1:])
names = ["launcher-still", "native", "fallback", "unsupported"]
frames = [Image.open(scratch / f"{name}.png").convert("RGBA") for name in names]
size = (max(frame.width for frame in frames), max(frame.height for frame in frames))
canvases = []
for frame in frames:
    canvas = Image.new("RGBA", size)
    offset = ((size[0] - frame.width) // 2, (size[1] - frame.height) // 2)
    canvas.alpha_composite(frame, offset)
    canvases.append(canvas)

canvases[0].save(dest / "launcher.png", save_all=True, append_images=canvases[1:],
                 duration=[2600, 2000, 2000, 2000], loop=0)
canvases[0].save(dest / "launcher-still.png")
PY

#!/usr/bin/env python3
"""Render the site's raster assets from their SVG sources with a headless Chromium.

Sources:  site-src/assets/social-card.svg (hand-drawn), site/favicon.svg, and a wireframe projection derived here
          from site/assets/titan-edges.json with the same camera the hero animation uses.
Outputs (committed, served):  site/assets/social-card.png (1200x630), site/assets/icon-180.png,
                              site/assets/icon-512.png, site/assets/titan-wireframe.webp (the no-script hero figure)

Needs Playwright with Chromium (``pip install playwright && playwright install chromium``). This is a
developer step, not a CI gate: the rasters are committed and ``make check`` only verifies they exist.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE = PROJECT_ROOT / "site"
SRC = PROJECT_ROOT / "site-src"


def wireframe_svg(width: int = 1440, height: int = 720) -> str:
    """Project every edge with the hero camera (yaw 0.62, pitch -0.5, f 3.2, anchor 0.67/0.44) into one SVG."""
    data = json.loads((SITE / "assets" / "titan-edges.json").read_text(encoding="utf-8"))
    q, n, e = data["q"], data["n"], data["e"]
    ox, oy, yaw, pitch, f = 0.67, 0.44, 0.62, -0.5, 3.2
    k = min(width * 2.0, height * 3.3)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)

    def rot(x: float, y: float, z: float) -> tuple[float, float, float]:
        x2, z2 = cy * x + sy * z, -sy * x + cy * z
        return x2, cp * y - sp * z2, sp * y + cp * z2

    def proj(x: float, y: float, z: float) -> tuple[float, float]:
        return width * ox + x * (k / (f + z)), height * oy - y * (k / (f + z))

    buckets: list[list[str]] = [[] for _ in range(7)]
    for i in range(n):
        b = i * 6
        a, c = rot(e[b] / q, e[b + 1] / q, e[b + 2] / q), rot(e[b + 3] / q, e[b + 4] / q, e[b + 5] / q)
        depth = max(0.0, min(1.0, ((a[2] + c[2]) / 2 + 1.1) / 2.2))
        (x1, y1), (x2, y2) = proj(*a), proj(*c)
        buckets[min(6, int((1 - depth) * 7))].append(f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}")
    paths = "".join(f'<path d="{"".join(seg)}" stroke="#FFFFFF" stroke-opacity="{0.14 + (i / 6) * 0.5:.3f}" stroke-width="1" fill="none"/>' for i, seg in enumerate(buckets) if seg)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}"><rect width="{width}" height="{height}" fill="#000000"/>{paths}</svg>'


JOBS = [
    (SRC / "assets" / "social-card.svg", SITE / "assets" / "social-card.png", 1200, 630, "png"),
    (SITE / "favicon.svg", SITE / "assets" / "icon-180.png", 180, 180, "png"),
    (SITE / "favicon.svg", SITE / "assets" / "icon-512.png", 512, 512, "png"),
    (None, SITE / "assets" / "titan-wireframe.webp", 1440, 720, "webp"),
]


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed; see the module docstring", file=sys.stderr)
        return 2
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for source, target, width, height, kind in JOBS:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            svg = source.read_text(encoding="utf-8") if source else wireframe_svg(width, height)
            fonts = SITE / "fonts"
            css = (f'@font-face{{font-family:"Archivo";font-weight:400 900;font-stretch:62% 125%;src:url("{(fonts / "archivo-variable-latin.woff2").as_uri()}") format("woff2")}}'
                   f'@font-face{{font-family:"Martian Mono";font-weight:400 500;src:url("{(fonts / "martian-mono-variable-latin.woff2").as_uri()}") format("woff2")}}')
            scratch = target.with_suffix(".render.html")
            scratch.write_text(f'<!doctype html><html><head><style>{css}body{{margin:0;background:#000}}</style></head><body>{svg}</body></html>', encoding="utf-8")
            page.goto(scratch.as_uri())
            page.evaluate("() => document.fonts.ready")
            scratch.unlink()
            page.evaluate("() => { const s = document.querySelector('svg'); s.setAttribute('width', innerWidth); s.setAttribute('height', innerHeight); s.style.display = 'block'; }")
            options = {"path": str(target), "type": kind, "clip": {"x": 0, "y": 0, "width": width, "height": height}}
            if kind == "webp":
                options["quality"] = 82
            page.screenshot(**options)
            page.close()
            print(f"wrote {target.relative_to(PROJECT_ROOT)} ({target.stat().st_size} bytes)")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

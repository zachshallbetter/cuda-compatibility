#!/usr/bin/env python3
"""Mechanical prose checks for the public site, after the Authored Prose Protocol section 5.

Hard failures (APP section 2, rules V1 and V11): an em dash in body prose, or a banned term.
Reported, not failed (V3 is a SHOULD): mean sentence length per page above 14 words.

Tables, code, and preformatted text are excluded from the em-dash rule, as V1 allows them there.
The check reads rendered text only; it does not judge whether a claim is true (that is the canon check)
or whether a page states what would check a claim (V7 is read by a person).
"""
from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE_ROOT = PROJECT_ROOT / "site"
BANNED = ("however", "moreover", "furthermore", "seamless", "leverage", "robust", "delve")
SKIP = {"script", "style", "code", "pre", "table", "nav", "header", "footer", "noscript", "svg"}
BLOCKS = {"p", "li", "h1", "h2", "h3", "h4", "dd", "dt", "summary", "figcaption"}


class ProseParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._skip = 0
        self._buf: list[str] = []
        self._open = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP:
            self._skip += 1
        elif tag in BLOCKS and not self._skip:
            self._open += 1
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in BLOCKS and not self._skip and self._open:
            self._open -= 1
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if text:
                self.blocks.append(text)
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._open and not self._skip:
            self._buf.append(data)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", text)
    return [p for p in parts if len(p.split()) >= 2]


def audit_prose(site_root: Path = SITE_ROOT) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    for page in sorted(site_root.rglob("*.html")):
        parser = ProseParser()
        parser.feed(page.read_text(encoding="utf-8"))
        parser.close()
        label = page.relative_to(site_root).as_posix()
        words = 0
        count = 0
        for block in parser.blocks:
            if "—" in block:
                errors.append(f"{label}: em dash in body prose: {block[:80]!r}")
            for term in BANNED:
                if re.search(rf"\b{term}\b", block, flags=re.IGNORECASE):
                    errors.append(f"{label}: banned term {term!r}: {block[:80]!r}")
            for sentence in _sentences(block):
                words += len(sentence.split())
                count += 1
        if count:
            mean = words / count
            if mean > 14:
                notes.append(f"{label}: mean sentence length {mean:.1f} words over {count} sentences (APP V3 suggests under 14)")
    return errors, notes


def main() -> int:
    errors, notes = audit_prose()
    for note in notes:
        print(f"note: {note}")
    if errors:
        print("INVALID SITE PROSE\n" + "\n".join(f"- {error}" for error in errors), file=sys.stderr)
        return 1
    print("OK site prose: no em dashes in body prose, no banned terms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

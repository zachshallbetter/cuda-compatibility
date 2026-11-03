#!/usr/bin/env python3
"""Check that the public site expresses only canonical state and that every claim it makes resolves to a record.

The site is an expression layer. ``site/data/site-canon.json`` is the canonical state it may express.
This check refuses three kinds of drift:

* a state word that is not in the declared vocabulary;
* an evidence reference that does not resolve to ``records/evidence.jsonl`` or ``records/negative-results.jsonl``;
* a canonical fact or hardware family that the home page no longer carries, or a page figure that the canon does not.

It does not validate prose quality (see ``check_site_prose.py``) and it does not grant any claim authority.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANON_PATH = PROJECT_ROOT / "site" / "data" / "site-canon.json"
EVIDENCE_PATH = PROJECT_ROOT / "records" / "evidence.jsonl"
NEGATIVE_PATH = PROJECT_ROOT / "records" / "negative-results.jsonl"
HOME_PATH = PROJECT_ROOT / "site" / "index.html"
RESEARCH_PROGRAM = PROJECT_ROOT / "docs" / "research" / "RESEARCH_PROGRAM.md"

STATE_SECTIONS = ("capabilities", "layers", "hardware", "roadmap", "presence")


def _record_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.is_file():
        return ids
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key in ("evidence_id", "id"):
            value = record.get(key)
            if isinstance(value, str) and value:
                ids.add(value)
    return ids


def _format_number(value: object) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _figure_on_page(text: str, rendered: str, label: str) -> bool:
    """A figure counts as present only when it sits within 240 characters of a word from its label.

    A bare substring match would accept any digit anywhere on the page.
    """
    words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", label)]
    pattern = re.compile(rf"(?<![\w.,]){re.escape(rendered)}(?![\w.,])")
    for match in pattern.finditer(text):
        window = text[max(0, match.start() - 240): match.end() + 240].lower()
        if not words or any(w in window for w in words):
            return True
    return False


def audit_canon(canon_path: Path = CANON_PATH, home_path: Path = HOME_PATH) -> list[str]:
    errors: list[str] = []
    try:
        canon = json.loads(canon_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"site canon unreadable: {exc}"]
    if canon.get("format") != "1":
        errors.append("site canon format must be 1")

    vocabulary = canon.get("stateVocabulary", {})
    ladder = canon.get("maturityLadder", [])
    if not isinstance(vocabulary, dict) or not vocabulary:
        errors.append("stateVocabulary is required")
    for state, meaning in vocabulary.items():
        rung = meaning.get("ladder")
        if rung is not None and rung not in ladder:
            errors.append(f"state {state!r} names ladder rung {rung!r} outside maturityLadder")
        if meaning.get("mark") not in {"filled", "hatched", "crossed", "outline"}:
            errors.append(f"state {state!r} has no drawable mark")

    known = _record_ids(EVIDENCE_PATH) | _record_ids(NEGATIVE_PATH)
    if not known:
        errors.append("no evidence records found to resolve references against")

    def check_refs(owner: str, refs: object) -> None:
        if refs is None:
            return
        if not isinstance(refs, list):
            errors.append(f"{owner}: evidence must be a list")
            return
        for ref in refs:
            if ref not in known:
                errors.append(f"{owner}: evidence {ref!r} does not resolve to a record")

    check_refs("referenceConfiguration", canon.get("referenceConfiguration", {}).get("evidence"))
    for fact in canon.get("facts", []):
        check_refs(fact.get("id", "fact"), fact.get("evidence"))
    for section in STATE_SECTIONS:
        for entry in canon.get(section, []):
            owner = entry.get("id", section)
            state = entry.get("state")
            if state not in vocabulary:
                errors.append(f"{owner}: state {state!r} is not in stateVocabulary")
            check_refs(owner, entry.get("evidence"))
            if state in {"available", "experimental", "observed", "contradicted"} and not entry.get("evidence"):
                errors.append(f"{owner}: state {state!r} asserts evidence but references none")
    for ref in canon.get("negativeResults", []):
        if ref not in _record_ids(NEGATIVE_PATH):
            errors.append(f"negativeResults: {ref!r} is not a recorded negative result")

    hypotheses = canon.get("hypotheses", {})
    if hypotheses:
        source = PROJECT_ROOT / hypotheses.get("source", "")
        text = source.read_text(encoding="utf-8") if source.is_file() else ""
        for hid in hypotheses.get("ids", []):
            if not re.search(rf"\|\s*{re.escape(hid)}\s*\|", text):
                errors.append(f"hypotheses: {hid} is not registered in {hypotheses.get('source')}")

    if home_path.is_file():
        home = home_path.read_text(encoding="utf-8")
        home_text = re.sub(r"<[^>]+>", " ", home)
        for fact in canon.get("facts", []):
            value = fact.get("value")
            if value is None:
                continue
            rendered = _format_number(value)
            if not _figure_on_page(home_text, rendered, fact.get("label", "")):
                errors.append(f"site/index.html: canonical {fact.get('id')} = {rendered} is not on the page beside its label")
        for entry in canon.get("hardware", []):
            family = entry.get("family", "")
            if family and family not in home:
                errors.append(f"site/index.html: hardware family {family!r} is not on the page")
        for entry in canon.get("capabilities", []):
            title = entry.get("title", "")
            if entry.get("state") in {"available", "experimental"} and title and title not in home:
                errors.append(f"site/index.html: capability {title!r} is not on the page")
    else:
        errors.append("site/index.html is missing")
    return errors


def main() -> int:
    errors = audit_canon()
    if errors:
        print("INVALID SITE CANON\n" + "\n".join(f"- {error}" for error in errors), file=sys.stderr)
        return 1
    print("OK site canon: states, evidence references, facts, and hardware families agree with records and the home page")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

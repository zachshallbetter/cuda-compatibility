#!/usr/bin/env python3
"""Resolve one renderer-neutral semantic surface per public page from the site canon.

This is the site's Semantic Surface System resolver (sss:protocol/semantic-surface 0.1.0, S0 structural
and S1 resolution as far as a static site goes). It is a pure function of ``site/data/site-canon.json``
and this file: no clock, no network, no randomness. Each page's surface states its profile, purpose,
subject, every included member with the basis for its inclusion, the operations the page exposes
(exposure only, never permission), a trace, and a fingerprint over its inputs.

``--write`` regenerates ``site/surfaces/*.json``. With no flag it checks the committed files are
byte-identical to a fresh resolution, which is the golden-vector gate.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANON_PATH = PROJECT_ROOT / "site" / "data" / "site-canon.json"
OUT_DIR = PROJECT_ROOT / "site" / "surfaces"
RESOLVER_ID = "cuda-compatibility/site-surface-resolver"
RESOLVER_VERSION = "1"

PAGES = [
    ("index", "focus", "understand", "project", ["referenceConfiguration", "facts", "capabilities", "layers", "hardware", "roadmap"], ["read-docs", "copy-command", "replay-build"]),
    ("docs/index", "collection", "discover", "documentation", [], ["open-sheet"]),
    ("docs/getting-started", "focus", "operate", "installation", ["referenceConfiguration"], ["copy-command"]),
    ("docs/compatibility", "comparison", "compare", "operator-support", ["capabilities", "facts"], []),
    ("docs/architecture", "neighborhood", "understand", "adapter-boundaries", ["layers"], []),
    ("docs/cli", "collection", "operate", "commands", [], ["copy-command"]),
    ("docs/research", "explain", "trace", "evidence", ["capabilities", "negativeResults", "hypotheses", "presence"], []),
    ("gpu-catalog", "collection", "compare", "nvidia-legacy-tiers", ["hardware"], []),
    ("docs/discovery", "explain", "inspect", "discovery-surfaces", ["presence"], []),
    ("docs/privacy", "focus", "inspect", "measurement", ["presence"], ["consent-choice"]),
]


def _members(canon: dict, sections: list[str]) -> list[dict]:
    members: list[dict] = []
    vocabulary = canon.get("stateVocabulary", {})
    for section in sections:
        if section == "referenceConfiguration":
            ref = canon["referenceConfiguration"]
            members.append({"subject": "referenceConfiguration", "group": "context", "role": "context", "eligibility": "eligible",
                            "basis": [{"kind": "declared", "source": "site/data/site-canon.json#referenceConfiguration", "evidence": ref.get("evidence", [])}]})
            continue
        if section == "hypotheses":
            for hid in canon["hypotheses"]["ids"]:
                members.append({"subject": hid, "group": "evidence", "role": "evidence", "eligibility": "eligible",
                                "basis": [{"kind": "declared", "source": canon["hypotheses"]["source"]}]})
            continue
        if section == "negativeResults":
            for nid in canon["negativeResults"]:
                members.append({"subject": nid, "group": "evidence", "role": "warning", "eligibility": "eligible",
                                "basis": [{"kind": "observed", "source": "records/negative-results.jsonl", "evidence": [nid]}]})
            continue
        for entry in canon.get(section, []):
            state = entry.get("state")
            meaning = vocabulary.get(state, {})
            eligibility = "unknown" if state in {"unverified", "unknown"} else "eligible"
            role = {"available": "primary", "experimental": "supporting", "observed": "supporting", "contradicted": "warning"}.get(state, "unknown")
            if section == "facts":
                role = "evidence"
            members.append({
                "subject": entry["id"], "group": section, "role": role, "eligibility": eligibility,
                "state": state, "ladder": meaning.get("ladder"), "disposition": meaning.get("disposition"),
                "basis": [{"kind": "observed" if entry.get("evidence") else "declared", "source": f"site/data/site-canon.json#{section}", "evidence": entry.get("evidence", [])}],
            })
    return members


def resolve(canon_text: str) -> dict[str, dict]:
    canon = json.loads(canon_text)
    canon_digest = hashlib.sha256(canon_text.encode("utf-8")).hexdigest()
    surfaces: dict[str, dict] = {}
    for page, profile, purpose, subject, sections, operations in PAGES:
        members = _members(canon, sections)
        included = [m["subject"] for m in members]
        fingerprint = hashlib.sha256(f"{canon_digest}|{RESOLVER_ID}@{RESOLVER_VERSION}|{page}|{profile}|{purpose}".encode("utf-8")).hexdigest()
        surfaces[page] = {
            "format": "1",
            "resolutionId": f"sss:cuda-compatibility/site/{page}",
            "sourceState": f"site/data/site-canon.json@sha256:{canon_digest}",
            "purpose": purpose,
            "profile": profile,
            "subject": subject,
            "context": "public static site, no viewer identity, no access tiers",
            "access": "available",
            "members": members,
            "operations": [{"id": op, "exposure": "available", "note": "exposure only; permission, enablement, and outcome are declared in contracts/site/*.icp.json"} for op in operations],
            "explanation": "members are the canon entries in the listed sections, in canon order; eligibility is unknown for unverified and unknown states, never ineligible; nothing is excluded by access because the site has no access tiers; ordering follows the canon file; priority is not assigned by this resolver",
            "dependencies": ["site/data/site-canon.json", "records/evidence.jsonl", "records/negative-results.jsonl", f"{RESOLVER_ID}@{RESOLVER_VERSION}"],
            "rendererNeutral": True,
            "trace": {"inputs": sections, "candidates": len(members), "included": included, "excluded": [], "grouping": "by canon section", "ordering": "canon order", "transformations": ["eligibility from state", "role from state"]},
            "fingerprint": fingerprint,
        }
    return surfaces


def _dump(value: dict) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def main() -> int:
    write = "--write" in sys.argv
    canon_text = CANON_PATH.read_text(encoding="utf-8")
    surfaces = resolve(canon_text)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    drift: list[str] = []
    for page, surface in surfaces.items():
        target = OUT_DIR / (page.replace("/", "--") + ".surface.json")
        text = _dump(surface)
        if write:
            target.write_text(text, encoding="utf-8")
        elif not target.is_file() or target.read_text(encoding="utf-8") != text:
            drift.append(target.relative_to(PROJECT_ROOT).as_posix())
    if write:
        print(f"wrote {len(surfaces)} surfaces to {OUT_DIR.relative_to(PROJECT_ROOT)}")
        return 0
    if drift:
        print("SURFACE DRIFT: committed surfaces differ from a fresh resolution of the canon\n" + "\n".join(f"- {d}" for d in drift) + "\nrun: python3 scripts/build_site_surfaces.py --write", file=sys.stderr)
        return 1
    print(f"OK site surfaces: {len(surfaces)} committed surfaces match a fresh resolution")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

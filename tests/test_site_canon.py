from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.build_site_surfaces import resolve
from scripts.check_site_canon import audit_canon
from scripts.check_site_prose import audit_prose


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANON = PROJECT_ROOT / "site" / "data" / "site-canon.json"
HOME = PROJECT_ROOT / "site" / "index.html"
SITE = PROJECT_ROOT / "site"


class SiteCanonTests(unittest.TestCase):
    """Each gate is shown rejecting the thing it exists to catch (APP E4, RDP I2)."""

    def mutate_canon(self, directory: str, mutate) -> Path:
        canon = json.loads(CANON.read_text(encoding="utf-8"))
        mutate(canon)
        target = Path(directory) / "site-canon.json"
        target.write_text(json.dumps(canon), encoding="utf-8")
        return target

    def test_current_canon_passes(self) -> None:
        self.assertEqual(audit_canon(), [])

    def test_rejects_unknown_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = self.mutate_canon(directory, lambda c: c["capabilities"][0].__setitem__("state", "supported"))
            self.assertTrue(any("not in stateVocabulary" in e for e in audit_canon(target, HOME)))

    def test_rejects_unresolved_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = self.mutate_canon(directory, lambda c: c["capabilities"][0].__setitem__("evidence", ["CLC-999-nothing"]))
            self.assertTrue(any("does not resolve" in e for e in audit_canon(target, HOME)))

    def test_rejects_positive_state_without_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = self.mutate_canon(directory, lambda c: c["capabilities"][0].__setitem__("evidence", []))
            self.assertTrue(any("references none" in e for e in audit_canon(target, HOME)))

    def test_rejects_figure_missing_from_page(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = self.mutate_canon(directory, lambda c: c["facts"][0].__setitem__("value", 4))
            self.assertTrue(any("is not on the page" in e for e in audit_canon(target, HOME)))

    def test_surface_resolution_is_deterministic_and_tracks_canon(self) -> None:
        text = CANON.read_text(encoding="utf-8")
        first = resolve(text)
        second = resolve(text)
        self.assertEqual(first, second)
        changed = resolve(text.replace('"value": 3', '"value": 4', 1))
        self.assertNotEqual(first["index"]["fingerprint"], changed["index"]["fingerprint"])

    def test_surface_keeps_unknown_distinct_from_ineligible(self) -> None:
        surfaces = resolve(CANON.read_text(encoding="utf-8"))
        hardware = [m for m in surfaces["index"]["members"] if m["group"] == "hardware"]
        self.assertTrue(hardware)
        self.assertTrue(all(m["eligibility"] in {"eligible", "unknown"} for m in hardware))
        self.assertTrue(any(m["eligibility"] == "unknown" for m in hardware))

    def test_prose_gate_rejects_em_dash_and_banned_term(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory) / "site"
            shutil.copytree(SITE, site)
            page = site / "index.html"
            page.write_text(page.read_text(encoding="utf-8").replace('<main id="main" class="home">', '<main id="main" class="home"><p>A seamless path — robust by design.</p>', 1), encoding="utf-8")
            errors, _ = audit_prose(site)
            self.assertTrue(any("em dash" in e for e in errors))
            self.assertTrue(any("banned term 'seamless'" in e for e in errors))

    def test_current_site_prose_passes(self) -> None:
        errors, _ = audit_prose(SITE)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()

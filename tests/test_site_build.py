from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from scripts.build_site import Build

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SiteBuildTests(unittest.TestCase):
    """The site is a pure function of its sources; every page carries the full discovery surface."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.outputs = Build().outputs()
        cls.pages = {k: v for k, v in cls.outputs.items() if k.endswith(".html")}

    def test_build_is_deterministic(self) -> None:
        self.assertEqual(self.outputs, Build().outputs())

    def test_committed_site_matches_build(self) -> None:
        for name, text in self.outputs.items():
            self.assertEqual((PROJECT_ROOT / "site" / name).read_text(encoding="utf-8"), text, name)

    def test_every_page_carries_metadata(self) -> None:
        for name, html in self.pages.items():
            for needle in ('rel="canonical"', 'property="og:image"', 'name="twitter:card"', 'application/ld+json', '"BreadcrumbList"',
                           'rel="manifest"', 'rel="alternate" type="application/atom+xml"', 'rel="me"', '<main id="main"', 'class="skip-link"',
                           'name="color-scheme"', 'rel="license"'):
                self.assertIn(needle, html, f"{name} lacks {needle}")
            self.assertEqual(html.count("<h1"), 1, name)
            self.assertNotIn("<state-mark state=", html, f"{name} has an unresolved state-mark")
            self.assertNotIn('href="@/', html, f"{name} has an unresolved site-root link")

    def test_state_marks_are_resolved_from_canon(self) -> None:
        home = self.pages["index.html"]
        self.assertIn('data-state="contradicted"', home)
        self.assertIn("CLC-009-stock-mm-cublas-arch-mismatch", home)
        self.assertIn('data-state="available"', home)
        for mark in re.findall(r"<state-mark[^>]*>", home):
            self.assertIn("data-ladder=", mark)

    def test_unknown_canon_reference_fails_the_build(self) -> None:
        build = Build()
        with self.assertRaises(SystemExit):
            build.resolve_marks('<state-mark for="cap.does-not-exist"></state-mark>')
        with self.assertRaises(SystemExit):
            build.resolve_facts('<fact id="fact.nope"></fact>')

    def test_jsonld_identifies_pages_and_author(self) -> None:
        for name, html in self.pages.items():
            raw = re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S).group(1)
            graph = json.loads(raw)["@graph"]
            types = {node["@type"] for node in graph}
            self.assertTrue({"WebSite", "Person", "SoftwareApplication", "BreadcrumbList"} <= types, name)
            self.assertIn("TechArticle" if name != "index.html" else "WebPage", types, name)

    def test_search_index_and_feed_cover_the_pages(self) -> None:
        index = json.loads(self.outputs["search.json"])
        self.assertTrue(all({"page", "url", "title", "text"} <= set(entry) for entry in index))
        self.assertGreater(len(index), 30)
        self.assertIn("<entry>", self.outputs["feed.xml"])
        self.assertEqual(self.outputs["sitemap.xml"].count("<url>"), len(self.pages))


if __name__ == "__main__":
    unittest.main()

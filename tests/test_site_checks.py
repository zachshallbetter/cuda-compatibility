from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.site_checks import audit_site


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE_ROOT = PROJECT_ROOT / "site"


class SiteDiscoveryChecksTests(unittest.TestCase):
    def copy_site(self, directory: str) -> Path:
        target = Path(directory) / "site"
        shutil.copytree(SITE_ROOT, target)
        return target

    def test_current_site_passes_discovery_checks(self) -> None:
        self.assertEqual(audit_site(SITE_ROOT), [])

    def test_rejects_missing_ga4_measurement_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            analytics = site / "analytics.js"
            analytics.write_text(
                analytics.read_text(encoding="utf-8").replace('const measurementId = "G-1SX2S8FHMC";', 'const measurementId = "";'),
                encoding="utf-8",
            )
            self.assertTrue(any("configured GA4 measurement ID" in error for error in audit_site(site)))

    def test_rejects_analytics_gating(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            analytics = site / "analytics.js"
            analytics.write_text(analytics.read_text(encoding="utf-8") + '\n// consent banner restored\n', encoding="utf-8")
            self.assertTrue(any("analytics gating and consent controls must be absent" in error for error in audit_site(site)))

    def test_rejects_analytics_without_production_origin_guard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            analytics = site / "analytics.js"
            source = analytics.read_text(encoding="utf-8").replace(
                'if (location.origin !== productionOrigin || !location.pathname.startsWith("/cuda-compatibility/")) return;',
                "",
                1,
            )
            analytics.write_text(source, encoding="utf-8")
            self.assertTrue(any("restricted to the published site origin" in error for error in audit_site(site)))

    def test_rejects_analytics_prompt_markup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            privacy = site / "docs" / "privacy.html"
            privacy.write_text(privacy.read_text(encoding="utf-8").replace("</body>", '<button data-analytics-settings>Analytics</button></body>', 1), encoding="utf-8")
            self.assertTrue(any("analytics prompt or preference controls must be absent" in error for error in audit_site(site)))

    def test_rejects_docs_home_without_full_stack_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "index.html"
            page.write_text(page.read_text(encoding="utf-8").replace("device code image", "", 1), encoding="utf-8")
            self.assertTrue(any("missing compatibility layer concept 'device code image'" in error for error in audit_site(site)))

    def test_rejects_troubleshooting_page_without_known_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "diagnostics.html"
            page.write_text(page.read_text(encoding="utf-8").replace("CUBLAS_STATUS_ARCH_MISMATCH", "library error", 1), encoding="utf-8")
            self.assertTrue(any("missing troubleshooting case 'cublas_status_arch_mismatch'" in error for error in audit_site(site)))

    def test_rejects_missing_webmaster_verification_tags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            homepage = site / "index.html"
            source = homepage.read_text(encoding="utf-8")
            source = source.replace('<meta name="google-site-verification" content="2DE5E0VRt_DWCUmeZbGK35YDdealoZyJDKURNXr04ZM">', "")
            source = source.replace('<meta name="msvalidate.01" content="CDE813454E6BD389334E94C9B9C70981">', "")
            homepage.write_text(source, encoding="utf-8")
            errors = audit_site(site)
            self.assertTrue(any("google-site-verification" in error for error in errors))
            self.assertTrue(any("msvalidate.01" in error for error in errors))

    def test_rejects_privacy_page_that_omits_automatic_measurement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            privacy = site / "docs" / "privacy.html"
            source = privacy.read_text(encoding="utf-8").replace("loads automatically", "may load", 1)
            privacy.write_text(source, encoding="utf-8")
            self.assertTrue(any("must disclose automatic GA4 loading" in error for error in audit_site(site)))

    def test_rejects_stale_publication_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "discovery.html"
            source = page.read_text(encoding="utf-8").replace(
                "The public GitHub Pages site is live.",
                "The public GitHub Pages deployment has not been verified for this revision.",
                1,
            )
            page.write_text(source, encoding="utf-8")
            self.assertTrue(any("stale claim" in error for error in audit_site(site)))

    def test_rejects_missing_bing_discovery_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "discovery.html"
            source = page.read_text(encoding="utf-8").replace("Bing Webmaster Tools", "Search tools")
            page.write_text(source, encoding="utf-8")
            self.assertTrue(any("missing Bing Webmaster Tools" in error for error in audit_site(site)))

    def test_rejects_page_specific_document_container_widths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            css = site / "styles.css"
            css.write_text(css.read_text(encoding="utf-8").replace(".docs-main { max-width:var(--content-width)", ".docs-main { max-width:1360px", 1), encoding="utf-8")
            self.assertTrue(any("shared visual-system rule" in error for error in audit_site(site)))

    def test_rejects_a_broken_local_link(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "index.html"
            page.write_text(page.read_text(encoding="utf-8").replace('href="docs/index.html"', 'href="missing.html"', 1), encoding="utf-8")
            self.assertTrue(any("broken local link" in error for error in audit_site(site)))

    def test_project_background_page_reconciles_profiles_and_is_homepage_linked(self) -> None:
        self.assertEqual(audit_site(SITE_ROOT), [])
        about = (SITE_ROOT / "project-background.html").read_text(encoding="utf-8")
        self.assertIn("https://www.linkedin.com/in/zachshallbetter/", about)
        self.assertIn("https://github.com/zachshallbetter", about)
        self.assertIn("https://zachshallbetter.com/", about)
        self.assertIn('href="project-background.html"', (SITE_ROOT / "index.html").read_text(encoding="utf-8"))
        for page in [*SITE_ROOT.glob("*.html"), * (SITE_ROOT / "docs").glob("*.html")]:
            footer = page.read_text(encoding="utf-8").split("<footer", 1)[1].split("</footer>", 1)[0]
            self.assertNotIn('class="brand"', footer)
            self.assertNotIn("project-background.html", footer)

    def test_rejects_author_page_without_linkedin_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            about = site / "project-background.html"
            about.write_text(
                about.read_text(encoding="utf-8").replace("https://www.linkedin.com/in/zachshallbetter/", "https://example.org/", 1),
                encoding="utf-8",
            )
            self.assertTrue(any("Person JSON-LD must reconcile all three public profiles" in error for error in audit_site(site)))

    def test_rejects_author_events_missing_from_privacy_disclosure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            privacy = site / "docs" / "privacy.html"
            privacy.write_text(
                privacy.read_text(encoding="utf-8").replace("<code>author_linkedin_profile_click</code>, ", "", 1),
                encoding="utf-8",
            )
            self.assertTrue(any("missing disclosure for author event 'author_linkedin_profile_click'" in error for error in audit_site(site)))

    def test_rejects_author_event_without_route_classification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            analytics = site / "analytics.js"
            source = analytics.read_text(encoding="utf-8").replace(
                'return "author_linkedin_profile_click"',
                'return "external_reference_click"',
                1,
            )
            analytics.write_text(source, encoding="utf-8")
            self.assertTrue(any("author event 'author_linkedin_profile_click' is not connected" in error for error in audit_site(site)))

    def test_rejects_inconsistent_documentation_navigation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "architecture.html"
            page.write_text(page.read_text(encoding="utf-8").replace('<a href="diagnostics.html">Troubleshooting</a>', "", 1), encoding="utf-8")
            self.assertTrue(any("documentation navigation must use the shared task-first sequence" in error for error in audit_site(site)))

    def test_rejects_primary_navigation_with_docs_out_of_position(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "index.html"
            source = page.read_text(encoding="utf-8").replace(
                '<a href="docs/index.html">Docs</a>',
                '<a href="docs/index.html">Docs</a><a href="docs/releases.html">Releases</a>',
                1,
            )
            page.write_text(source, encoding="utf-8")
            self.assertTrue(any("primary navigation must end with Releases, Docs" in error for error in audit_site(site)))

    def test_rejects_repository_link_without_accessible_github_icon(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "index.html"
            source = page.read_text(encoding="utf-8").replace('class="top-link github-icon-link"', 'class="top-link"', 1)
            page.write_text(source, encoding="utf-8")
            self.assertTrue(any("accessible GitHub icon" in error for error in audit_site(site)))

    def test_rejects_release_page_without_current_package_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "releases.html"
            page.write_text(page.read_text(encoding="utf-8").replace("0.1.0", "0.0.0"), encoding="utf-8")
            self.assertTrue(any("current package version as a development snapshot" in error for error in audit_site(site)))

    def test_rejects_directory_links_that_show_file_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "index.html"
            source = page.read_text(encoding="utf-8").replace('href="docs/index.html"', 'href="docs/"', 1)
            page.write_text(source, encoding="utf-8")
            self.assertTrue(any("explicit index page" in error for error in audit_site(site)))

    def test_rejects_sitemap_that_omits_a_canonical_page(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            sitemap = site / "sitemap.xml"
            sitemap.write_text(sitemap.read_text(encoding="utf-8").replace("  <url><loc>https://zachshallbetter.github.io/cuda-compatibility/docs/privacy.html</loc></url>\n", ""), encoding="utf-8")
            self.assertTrue(any("sitemap URLs" in error for error in audit_site(site)))

    def test_rejects_duplicate_meta_descriptions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            home = site / "index.html"
            guide = site / "docs" / "getting-started.html"
            home_source = home.read_text(encoding="utf-8")
            description = home_source.split('<meta name="description" content="', 1)[1].split('">', 1)[0]
            guide_source = guide.read_text(encoding="utf-8")
            start = guide_source.index('<meta name="description" content="')
            end = guide_source.index('">', start) + 2
            guide.write_text(guide_source[:start] + f'<meta name="description" content="{description}">' + guide_source[end:], encoding="utf-8")
            self.assertTrue(any("duplicate meta description" in error for error in audit_site(site)))

    def test_rejects_short_meta_descriptions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            homepage = site / "index.html"
            source = homepage.read_text(encoding="utf-8")
            source = source.replace(
                'Open-source CUDA compatibility for older NVIDIA GPUs: use selected CUDA 13 PyTorch operations on Maxwell sm_52 with native kernels, CPU fallbacks, and explicit limits.',
                "Too short.",
                1,
            )
            homepage.write_text(source, encoding="utf-8")
            self.assertTrue(any("meta description should be 140–180 characters" in error for error in audit_site(site)))

    def test_rejects_external_page_load_resources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "index.html"
            source = page.read_text(encoding="utf-8")
            page.write_text(source.replace("</head>", '<link rel="preconnect" href="https://fonts.example.net">\n</head>', 1), encoding="utf-8")
            self.assertTrue(any("page-load resource uses an external host" in error for error in audit_site(site)))

    def test_rejects_project_source_link_to_missing_branch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "architecture.html"
            source = page.read_text(encoding="utf-8").replace(
                "/blob/codex/cuda-compat-publication/",
                "/blob/main/",
                1,
            )
            page.write_text(source, encoding="utf-8")
            self.assertTrue(
                any("project source link must use the published ref" in error for error in audit_site(site))
            )

    def test_rejects_article_schema_without_stable_identity_links(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = self.copy_site(directory)
            page = site / "docs" / "discovery.html"
            source = page.read_text(encoding="utf-8").replace("/#author\"", "/#different-author\"", 1)
            page.write_text(source, encoding="utf-8")
            self.assertTrue(any("canonical #author id" in error for error in audit_site(site)))


if __name__ == "__main__":
    unittest.main()

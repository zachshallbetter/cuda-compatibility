"""Static release checks for the public site discovery surface."""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree


# Update with the repository's default branch whenever its published ref changes.
PROJECT_SOURCE_REF = "codex/cuda-compat-publication"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.h1_count = 0
        self.h1_text = ""
        self.ids: set[str] = set()
        self.meta: dict[str, list[str]] = {}
        self.canonicals: list[str] = []
        self.links: list[str] = []
        self.resources: list[str] = []
        self.navs: dict[str, list[str]] = {}
        self.jsonld: list[str] = []
        self._in_title = False
        self._in_h1 = False
        self._in_jsonld = False
        self._jsonld_buffer: list[str] = []
        self._nav_label: str | None = None
        self._anchor: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        data = {key: value or "" for key, value in attrs}
        if data.get("id"):
            self.ids.add(data["id"])
        if tag == "title":
            self._in_title = True
        elif tag == "h1":
            self.h1_count += 1
            self._in_h1 = True
        elif tag == "meta":
            key = data.get("name") or data.get("property")
            if key:
                self.meta.setdefault(key.lower(), []).append(data.get("content", ""))
        elif tag == "link":
            rel = set(data.get("rel", "").lower().split())
            if "canonical" in rel:
                self.canonicals.append(data.get("href", ""))
            if rel & {"stylesheet", "icon", "preconnect", "dns-prefetch", "preload", "modulepreload"}:
                self.resources.append(data.get("href", ""))
            if data.get("href"):
                self.links.append(data["href"])
        elif tag == "script":
            if data.get("src"):
                self.resources.append(data["src"])
                self.links.append(data["src"])
            self._in_jsonld = data.get("type", "").lower() == "application/ld+json"
            self._jsonld_buffer = []
        elif tag == "img":
            if data.get("src"):
                self.resources.append(data["src"])
                self.links.append(data["src"])
        elif tag == "a" and data.get("href"):
            self._anchor = {"href": data["href"], "text": ""}
        elif tag == "nav" and data.get("aria-label"):
            self._nav_label = data["aria-label"]
            self.navs.setdefault(self._nav_label, [])

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "h1":
            self._in_h1 = False
        elif tag == "a" and self._anchor is not None:
            self.links.append(self._anchor["href"])
            if self._nav_label:
                label = " ".join(self._anchor["text"].split())
                if label:
                    self.navs[self._nav_label].append(label)
            self._anchor = None
        elif tag == "nav":
            self._nav_label = None
        elif tag == "script" and self._in_jsonld:
            self.jsonld.append("".join(self._jsonld_buffer))
            self._in_jsonld = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._in_h1:
            self.h1_text += data
        if self._anchor is not None:
            self._anchor["text"] += data
        if self._in_jsonld:
            self._jsonld_buffer.append(data)


def _parse(path: Path) -> tuple[PageParser, str]:
    parser = PageParser()
    source = path.read_text(encoding="utf-8")
    parser.feed(source)
    parser.close()
    return parser, source


def _expected_url(relative: Path, origin: str, prefix: str) -> str:
    local = relative.as_posix()
    if local == "index.html":
        suffix = ""
    elif local.endswith("/index.html"):
        suffix = local[: -len("index.html")]
    else:
        suffix = local
    return f"{origin}{prefix}{suffix}"


def audit_site(site_root: Path) -> list[str]:
    site_root = site_root.resolve()
    errors: list[str] = []
    pages = sorted(site_root.rglob("*.html"))
    home = site_root / "index.html"
    if not home.is_file():
        return ["site/index.html is missing"]
    if not pages:
        return ["site has no HTML pages"]

    parsed: dict[Path, tuple[PageParser, str]] = {page: _parse(page) for page in pages}
    package_metadata = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    package_init = (PROJECT_ROOT / "src" / "cuda_legacy_compat" / "__init__.py").read_text(encoding="utf-8")
    metadata_version = re.search(r'(?m)^version\s*=\s*["\']([^"\']+)', package_metadata)
    package_version = re.search(r'(?m)^__version__\s*=\s*["\']([^"\']+)', package_init)
    if not metadata_version or not package_version or metadata_version.group(1) != package_version.group(1):
        errors.append("package metadata and __version__ must declare the same product version")
    privacy_page = site_root / "docs" / "privacy.html"
    analytics_path = site_root / "analytics.js"
    try:
        analytics_source = analytics_path.read_text(encoding="utf-8")
    except OSError as exc:
        analytics_source = ""
        errors.append(f"analytics.js is missing or unreadable: {exc}")
    if not re.search(r'const measurementId = "G-[A-Z0-9]+";', analytics_source):
        errors.append("analytics.js: expected a configured GA4 measurement ID")
    if 'window.gtag("event", "page_view"' not in analytics_source or 'tag.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;' not in analytics_source:
        errors.append("analytics.js: GA4 must load automatically and send a page view")
    if 'if (location.origin !== productionOrigin || !location.pathname.startsWith("/cuda-compatibility/")) return;' not in analytics_source:
        errors.append("analytics.js: analytics must be restricted to the published site origin and path")
    if 'if (!allowedEvents.has(name)) return;' not in analytics_source:
        errors.append("analytics.js: named link events must use the documented allowlist")
    if re.search(r'consent|localStorage|analytics-banner|data-analytics-choice|data-analytics-revoke', analytics_source, re.IGNORECASE):
        errors.append("analytics.js: analytics gating and consent controls must be absent")
    author_event_routes = {
        "project_background_click": 'path.endsWith("/project-background.html")) return "project_background_click"',
        "author_website_click": 'url.hostname === "zachshallbetter.com" || url.hostname === "www.zachshallbetter.com") return "author_website_click"',
        "author_github_profile_click": 'path === "/zachshallbetter") return "author_github_profile_click"',
        "author_linkedin_profile_click": 'path === "/in/zachshallbetter") return "author_linkedin_profile_click"',
    }
    for event, route in author_event_routes.items():
        if f'"{event}"' not in analytics_source:
            errors.append(f"analytics.js: missing author discovery event {event!r}")
        if route not in analytics_source:
            errors.append(f"analytics.js: author event {event!r} is not connected to its intended route")
        if privacy_page in parsed and f"<code>{event}</code>" not in parsed[privacy_page][1]:
            errors.append(f"docs/privacy.html: missing disclosure for author event {event!r}")
    product_page_events = {
        "feature_page_click": 'path.endsWith("/features.html")) return "feature_page_click"',
        "architecture_page_click": 'path.endsWith("/how-it-works.html")) return "architecture_page_click"',
        "hardware_page_click": 'path.endsWith("/hardware.html")) return "hardware_page_click"',
        "get_started_page_click": 'path.endsWith("/get-started.html")) return "get_started_page_click"',
    }
    for event, route in product_page_events.items():
        if f'"{event}"' not in analytics_source or route not in analytics_source:
            errors.append(f"analytics.js: product page event {event!r} is not connected to its intended route")
        if privacy_page in parsed and f"<code>{event}</code>" not in parsed[privacy_page][1]:
            errors.append(f"docs/privacy.html: missing disclosure for product event {event!r}")
    for page, (_, source) in parsed.items():
        if re.search(r'analytics-banner|data-analytics-choice|data-analytics-settings|data-analytics-revoke|allow analytics|reject analytics', source, re.IGNORECASE):
            errors.append(f"{page.relative_to(site_root)}: analytics prompt or preference controls must be absent")

    docs_home = site_root / "docs" / "index.html"
    if docs_home in parsed:
        source = parsed[docs_home][1].lower()
        for concept in ("operating system", "driver", "runtime", "compiler", "device code image", "libraries", "application workload"):
            if concept not in source:
                errors.append(f"docs/index.html: missing compatibility layer concept {concept!r}")
    diagnostics_page = site_root / "docs" / "diagnostics.html"
    if diagnostics_page in parsed:
        source = parsed[diagnostics_page][1].lower()
        for symptom in ("no kernel image is available", "cublas_status_arch_mismatch", "cuDNN", "PTX"):
            if symptom.lower() not in source:
                errors.append(f"docs/diagnostics.html: missing troubleshooting case {symptom!r}")

    homepage_meta = parsed[home][0].meta
    for name in ("google-site-verification", "msvalidate.01"):
        values = homepage_meta.get(name, [])
        if len(values) != 1 or not values[0].strip():
            errors.append(f"site/index.html: expected one non-empty {name} verification tag")

    privacy_page = site_root / "docs" / "privacy.html"
    if privacy_page in parsed:
        privacy_source = parsed[privacy_page][1].lower()
        if "live deployment has not yet been updated" in privacy_source or "no measurement id" in privacy_source:
            errors.append("docs/privacy.html: stale claim says configured analytics is inactive")
        if "loads automatically" not in privacy_source or "there is no analytics consent banner" not in privacy_source:
            errors.append("docs/privacy.html: must disclose automatic GA4 loading without an in-page consent banner")
        if "has not been verified after deployment" not in privacy_source:
            errors.append("docs/privacy.html: must distinguish local automatic measurement from verified live behavior")

    discovery_page = site_root / "docs" / "discovery.html"
    if discovery_page in parsed:
        discovery_source = parsed[discovery_page][1].lower()
        if "has not been verified for this revision" in discovery_source:
            errors.append("docs/discovery.html: stale claim says the public deployment is unverified")
        if "bing webmaster tools" not in discovery_source:
            errors.append("docs/discovery.html: missing Bing Webmaster Tools setup guidance")
        if "https://zachshallbetter.github.io/cuda-compatibility/" not in discovery_source:
            errors.append("docs/discovery.html: missing the exact hosted site URL-prefix property")
        if "site has no ga4 measurement id" in discovery_source or "ga4 remains inactive" in discovery_source:
            errors.append("docs/discovery.html: stale claim says GA4 is unconfigured")
        if "automatic-measurement source change is local" not in discovery_source:
            errors.append("docs/discovery.html: must distinguish the local analytics change from deployed behavior")
    home_parser, _ = parsed[home]
    if len(home_parser.canonicals) != 1:
        return ["homepage must have exactly one canonical URL"]
    home_url = home_parser.canonicals[0]
    home_parts = urlsplit(home_url)
    if home_parts.scheme != "https" or not home_parts.netloc or not home_parts.path.endswith("/"):
        errors.append("homepage canonical must be an HTTPS URL ending in /")
        return errors
    origin = f"{home_parts.scheme}://{home_parts.netloc}"
    prefix = home_parts.path
    canonical_urls: set[str] = set()
    page_ids = {path: parser.ids for path, (parser, _) in parsed.items()}
    titles: set[str] = set()
    descriptions: set[str] = set()
    primary_nav: list[str] | None = None
    docs_nav: list[str] | None = None

    for page, (parser, source) in parsed.items():
        rel = page.relative_to(site_root)
        label = rel.as_posix()
        expected = _expected_url(rel, origin, prefix)
        if len(parser.canonicals) != 1:
            errors.append(f"{label}: expected exactly one canonical URL")
        elif parser.canonicals[0] != expected:
            errors.append(f"{label}: canonical {parser.canonicals[0]!r} does not match {expected!r}")
        canonical = parser.canonicals[0] if len(parser.canonicals) == 1 else ""
        if canonical:
            canonical_urls.add(canonical)
        title = " ".join(parser.title.split())
        if not title:
            errors.append(f"{label}: missing title")
        elif title in titles:
            errors.append(f"{label}: duplicate title {title!r}")
        titles.add(title)
        if parser.h1_count != 1:
            errors.append(f"{label}: expected one h1, found {parser.h1_count}")
        if len(parser.meta.get("description", [])) != 1 or not parser.meta["description"][0].strip():
            errors.append(f"{label}: expected one non-empty meta description")
        else:
            description = parser.meta["description"][0].strip()
            if not 140 <= len(description) <= 180:
                errors.append(f"{label}: meta description should be 140–180 characters")
            if description in descriptions:
                errors.append(f"{label}: duplicate meta description")
            else:
                descriptions.add(description)
        if not " ".join(parser.h1_text.split()):
            errors.append(f"{label}: h1 must contain visible text")
        for key in ("og:title", "og:description", "og:url", "og:image", "twitter:card", "twitter:title", "twitter:description", "twitter:image"):
            if len(parser.meta.get(key, [])) != 1 or not parser.meta[key][0].strip():
                errors.append(f"{label}: expected one non-empty {key} value")
        if canonical and parser.meta.get("og:url") != [canonical]:
            errors.append(f"{label}: og:url does not match canonical")
        robots = parser.meta.get("robots", []) + parser.meta.get("googlebot", [])
        if not parser.meta.get("robots"):
            errors.append(f"{label}: missing robots policy")
        if any("noindex" in value.lower() for value in robots):
            errors.append(f"{label}: indexable page declares noindex")
        if not re.search(r'<main\b', source, re.I) or not re.search(r'<a\b[^>]*class="skip-link"', source, re.I):
            errors.append(f"{label}: missing semantic main or skip link")
        if "compatibility-mark.svg" not in source:
            errors.append(f"{label}: missing the project compatibility mark")
        if not re.search(
            r'<a\b[^>]*class="top-link github-icon-link"[^>]*href="https://github\.com/zachshallbetter/cuda-compatibility"[^>]*aria-label="[^"]+"[^>]*>\s*<svg\b[^>]*class="github-icon"',
            source,
        ):
            errors.append(f"{label}: repository link must be an accessible GitHub icon")
        if not any("privacy.html" in href for href in parser.links):
            errors.append(f"{label}: missing privacy and measurement link")
        footer_match = re.search(r'<footer\b[^>]*>(.*?)</footer>', source, re.I | re.S)
        if footer_match and ('class="brand"' in footer_match.group(1) or "project-background.html" in footer_match.group(1)):
            errors.append(f"{label}: shared footer must omit the brand and project-background link")
        if rel.as_posix() == "index.html":
            if "project-background.html" not in parser.links:
                errors.append("homepage: missing project-background link")
        elif rel.as_posix() != "project-background.html" and any("project-background.html" in href for href in parser.links):
            errors.append(f"{label}: project-background page should only be linked from the homepage")
        if not parser.jsonld:
            errors.append(f"{label}: missing JSON-LD")
        for raw in parser.jsonld:
            try:
                structured = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{label}: invalid JSON-LD: {exc}")
                continue
            if canonical and canonical not in json.dumps(structured, sort_keys=True):
                errors.append(f"{label}: JSON-LD does not identify its canonical page")
            nodes = structured.get("@graph", [structured]) if isinstance(structured, dict) else []
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                if node.get("@type") in {"Article", "TechArticle"}:
                    if node.get("@id") != f"{canonical}#article":
                        errors.append(f"{label}: article JSON-LD must have a stable canonical #article id")
                    if (node.get("author") or {}).get("@id") != f"{origin}{prefix}#author":
                        errors.append(f"{label}: article author must use the canonical #author id")
                    if (node.get("isPartOf") or {}).get("@id") != f"{origin}{prefix}#website":
                        errors.append(f"{label}: article must refer to the canonical #website id")
                if rel.as_posix() == "index.html" and node.get("@type") in {"WebSite", "Person", "SoftwareApplication"}:
                    expected_id = {
                        "WebSite": f"{origin}{prefix}#website",
                        "Person": f"{origin}{prefix}#author",
                        "SoftwareApplication": f"{origin}{prefix}#software",
                    }[node["@type"]]
                    if node.get("@id") != expected_id:
                        errors.append(f"homepage: {node['@type']} must use stable id {expected_id}")

        if rel.as_posix() == "project-background.html":
            author_source = source
            required_profiles = {
                "https://zachshallbetter.com/",
                "https://github.com/zachshallbetter",
                "https://www.linkedin.com/in/zachshallbetter/",
            }
            if not required_profiles.issubset(set(re.findall(r'href="(https://[^"]+)"', author_source))):
                errors.append("project-background.html: must link the author's website, GitHub, and LinkedIn profiles")
            about_parser = parser
            canonical = about_parser.canonicals[0] if len(about_parser.canonicals) == 1 else ""
            author_id = f"{origin}{prefix}#author"
            page_id = f"{canonical}#aboutpage"
            people: list[dict[str, object]] = []
            about_nodes: list[dict[str, object]] = []
            for raw in about_parser.jsonld:
                try:
                    graph = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                nodes = graph.get("@graph", [graph]) if isinstance(graph, dict) else []
                people.extend(node for node in nodes if isinstance(node, dict) and node.get("@type") == "Person" and node.get("@id") == author_id)
                about_nodes.extend(node for node in nodes if isinstance(node, dict) and node.get("@type") == "AboutPage" and node.get("@id") == page_id)
            if not people or not required_profiles.issubset(set(people[0].get("sameAs", []))):
                errors.append("project-background.html: Person JSON-LD must reconcile all three public profiles to the stable author ID")
            if not about_nodes:
                errors.append("project-background.html: missing canonical AboutPage JSON-LD")
        for key, nav in parser.navs.items():
            if key == "Main navigation":
                if primary_nav is None:
                    primary_nav = nav
                elif nav != primary_nav:
                    errors.append(f"{label}: primary navigation differs from other pages")
            elif key == "Documentation pages":
                if docs_nav is None:
                    docs_nav = nav
                elif nav != docs_nav:
                    errors.append(f"{label}: documentation navigation differs across pages")

        for resource in parser.resources:
            parts = urlsplit(resource)
            if parts.scheme or parts.netloc:
                errors.append(f"{label}: page-load resource uses an external host: {resource}")
        for href in parser.links:
            parts = urlsplit(href)
            if parts.netloc.lower() == "github.com" and parts.path.startswith(
                "/zachshallbetter/cuda-compatibility/blob/"
            ):
                source_path = parts.path.split("/blob/", 1)[1]
                uses_published_ref = source_path.startswith(PROJECT_SOURCE_REF + "/")
                uses_commit = bool(re.match(r"^[0-9a-f]{40}/", source_path))
                if not uses_published_ref and not uses_commit:
                    errors.append(
                        f"{label}: project source link must use the published ref or an immutable commit: {href}"
                    )
            if parts.scheme or parts.netloc or href.startswith("//"):
                continue
            target = (page.parent / unquote(parts.path)).resolve() if parts.path else page
            if target.is_dir():
                if parts.path.endswith("/"):
                    errors.append(f"{label}: local link targets a directory instead of an explicit index page: {href}")
                target = target / "index.html"
            try:
                target.relative_to(site_root)
            except ValueError:
                errors.append(f"{label}: local link escapes site root: {href}")
                continue
            if not target.is_file():
                errors.append(f"{label}: broken local link: {href}")
            elif parts.fragment and target.suffix.lower() == ".html":
                target_ids = page_ids.get(target)
                if target_ids is None:
                    target_ids = _parse(target)[0].ids
                if unquote(parts.fragment) not in target_ids:
                    errors.append(f"{label}: missing fragment target: {href}")

    sitemap = site_root / "sitemap.xml"
    try:
        root = ElementTree.parse(sitemap).getroot()
        locations = [node.text or "" for node in root.findall(".//{*}loc")]
        sitemap_urls = set(locations)
        if len(locations) != len(sitemap_urls):
            errors.append("sitemap.xml contains duplicate URLs")
        if sitemap_urls != canonical_urls:
            errors.append("sitemap URLs do not exactly match canonical HTML pages")
    except (OSError, ElementTree.ParseError) as exc:
        errors.append(f"sitemap.xml is missing or invalid: {exc}")

    robots = site_root / "robots.txt"
    try:
        robots_text = robots.read_text(encoding="utf-8")
        if f"Sitemap: {origin}{prefix}sitemap.xml" not in robots_text:
            errors.append("robots.txt does not point to the canonical sitemap")
        if not re.search(r"(?im)^User-agent:\s*\*\s*\nAllow:\s*/\s*$", robots_text):
            errors.append("robots.txt must explicitly allow the general crawler group")
    except OSError as exc:
        errors.append(f"robots.txt is missing: {exc}")

    llms = site_root / "llms.txt"
    try:
        llms_urls = set(re.findall(r"https://[^\s)]+", llms.read_text(encoding="utf-8")))
        site_urls = {url for url in llms_urls if url.startswith(origin + prefix)}
        if site_urls != canonical_urls:
            errors.append("llms.txt URLs do not exactly match canonical HTML pages")
    except OSError as exc:
        errors.append(f"llms.txt is missing: {exc}")

    css = site_root / "styles.css"
    css_source = css.read_text(encoding="utf-8") if css.is_file() else ""
    if css.is_file() and re.search(r"(?:@import\s+|url\()\s*['\"]?https?://", css_source, re.I):
        errors.append("styles.css declares an external page-load resource")
    for token in ("--content-width:100vw;", "--body-size:17px;", "--page-title-size:clamp(42px,5vw,68px);", ".docs-main { max-width:var(--content-width)", ".catalog-main { max-width:var(--content-width)"):
        if token not in css_source:
            errors.append(f"styles.css is missing the shared visual-system rule {token!r}")
    if ".topbar.docs-topbar {" in css_source or ".footer.docs-footer {" in css_source:
        errors.append("styles.css must not give documentation pages separate header/footer container widths")
    expected_primary_nav = ["Features", "How it works", "Hardware", "Get started", "Releases", "Docs"]
    expected_primary_routes = {
        "Features": "features.html",
        "How it works": "how-it-works.html",
        "Hardware": "hardware.html",
        "Get started": "get-started.html",
        "Releases": "docs/releases.html",
        "Docs": "docs/index.html",
    }
    expected_docs_nav = ["Documentation home", "Install and run", "Troubleshooting", "Support matrix", "Architecture", "CLI reference", "Research and evidence", "Search and AI discovery", "Privacy and measurement", "Releases and versioning"]
    for page, (parser, _) in parsed.items():
        if parser.navs.get("Main navigation") != expected_primary_nav:
            errors.append(f"{page.relative_to(site_root).as_posix()}: primary navigation must end with Releases, Docs")
        prefix = "../" if page.parent == site_root / "docs" else ""
        for label, route in expected_primary_routes.items():
            if prefix + route not in parser.links:
                errors.append(f"{page.relative_to(site_root).as_posix()}: primary navigation is missing {label!r} route {route!r}")
        if page.parent == site_root / "docs" and parser.navs.get("Documentation pages") != expected_docs_nav:
            errors.append(f"{page.relative_to(site_root).as_posix()}: documentation navigation must use the shared task-first sequence")
    release_page = site_root / "docs" / "releases.html"
    if release_page in parsed and metadata_version:
        release_source = parsed[release_page][1]
        if metadata_version.group(1) not in release_source or "DEVELOPMENT SNAPSHOT" not in release_source:
            errors.append("docs/releases.html must show the current package version as a development snapshot")
    return errors


def main() -> int:
    errors = audit_site(Path("site"))
    if errors:
        print("INVALID SITE DISCOVERY SURFACE\n" + "\n".join(f"- {error}" for error in errors), file=sys.stderr)
        return 1
    print("OK site discovery: canonical pages, metadata, navigation, links, sitemap, robots, and agent index")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

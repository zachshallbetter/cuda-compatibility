#!/usr/bin/env python3
"""Build the public site from one canon, one page registry, and one fragment per page.

Inputs (the only hand-edited site sources):
  site/data/site-canon.json   canonical state: every state mark, figure, and evidence reference
  site-src/pages.json         page registry: paths, titles, descriptions, dates, navigation, revisions
  site-src/pages/<path>       the page body as semantic HTML with build-time elements (below)
  site-src/styles.css, site-src/site.js   copied through unchanged

Build-time elements, resolved here so crawlers and readers see complete HTML:
  <state-mark for="cap.inventory"></state-mark>               state, label, and evidence chips from the canon
  <state-mark state="available" label="Passed" ids="a,b" neg="">   the same shape with literal values
  <fact id="fact.reference-cards"></fact>                       a canonical figure, formatted
  <ref-config field="pytorch"></ref-config>                      a reference-configuration value
  <sheet-figure></sheet-figure>                                  the hero figures row from the canon
  href="@/docs/cli.html"                                         a site-root link, made relative per page

Outputs: every page, sitemap.xml, llms.txt, llms-full.txt, search.json, manifest.webmanifest, styles.css, site.js.
With --check the committed outputs must equal a fresh build; that is the drift gate run by `make check`.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE = PROJECT_ROOT / "site"
SRC = PROJECT_ROOT / "site-src"
CANON_PATH = SITE / "data" / "site-canon.json"
REGISTRY_PATH = SRC / "pages.json"
VERSION = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
EVIDENCE_URL = "{repo}/blob/{branch}/records/evidence.jsonl"
NEGATIVE_URL = "{repo}/blob/{branch}/records/negative-results.jsonl"

MARKS = {"filled": "full", "hatched": "half", "crossed": "x", "outline": ""}


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


class Build:
    def __init__(self) -> None:
        self.registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        self.canon_text = CANON_PATH.read_text(encoding="utf-8")
        self.canon = json.loads(self.canon_text)
        self.site = self.registry["site"]
        self.pages = self.registry["pages"]
        self.base = self.site["origin"] + self.site["prefix"]
        self.negative = set(self.canon.get("negativeResults", []))
        self.entries: dict[str, dict] = {}
        for section in ("capabilities", "layers", "hardware", "roadmap", "presence"):
            for entry in self.canon.get(section, []):
                self.entries[entry["id"]] = dict(entry, section=section)
        self.facts = {fact["id"]: fact for fact in self.canon.get("facts", [])}
        self.search: list[dict] = []
        self.full_text: list[str] = []

    # ---------- paths and links ----------
    def depth(self, path: str) -> str:
        return "../" * (path.count("/"))

    def url(self, path: str) -> str:
        """Canonical URL: directory indexes are addressed as directories."""
        return self.base + ("" if path == "index.html" else path[:-len("index.html")] if path.endswith("/index.html") else path)

    def relativize(self, text: str, page: str) -> str:
        return text.replace('href="@/', f'href="{self.depth(page)}').replace('src="@/', f'src="{self.depth(page)}').replace("data-src=\"@/", f'data-src="{self.depth(page)}').replace('action="@/', f'action="{self.depth(page)}').replace('data-root="@/"', f'data-root="{self.depth(page)}"')

    # ---------- canon-driven elements ----------
    def chips(self, ids: list[str], neg: bool = False, force_neg: bool = False) -> str:
        if not ids:
            return ""
        repo, branch = self.site["repository"], self.site["branch"]
        items = []
        for ref in ids:
            is_neg = force_neg or neg or ref in self.negative
            href = (NEGATIVE_URL if is_neg else EVIDENCE_URL).format(repo=repo, branch=branch)
            kind = "negative result" if is_neg else "evidence record"
            items.append(f'<li><a href="{href}" title="{esc(kind)} {esc(ref)}">{esc(ref)}</a></li>')
        return '<ul class="ev" aria-label="Records">' + "".join(items) + "</ul>"

    def mark(self, state: str, label: str, ids: list[str], neg: bool = False) -> str:
        meaning = self.canon["stateVocabulary"].get(state)
        if meaning is None:
            raise SystemExit(f"state-mark: unknown state {state!r}")
        sw = MARKS[meaning["mark"]]
        rung = meaning.get("ladder") or "unknown"
        title = f'{meaning["meaning"]} Ladder: {rung}.'
        return (f'<state-mark data-state="{esc(state)}" data-ladder="{esc(rung)}">'
                f'<span class="state {esc(state)}" title="{esc(title)}"><i class="sw {sw}" aria-hidden="true"></i>{esc(label)}'
                f'<span class="visually-hidden">, state {esc(state)}, ladder {esc(rung)}</span></span>'
                f'{self.chips(ids, neg=neg)}</state-mark>')

    def resolve_marks(self, text: str) -> str:
        def repl(match: re.Match) -> str:
            attrs = dict(re.findall(r'([a-z]+)="([^"]*)"', match.group(1)))
            if "for" in attrs:
                entry = self.entries.get(attrs["for"])
                if entry is None:
                    raise SystemExit(f"state-mark: {attrs['for']!r} is not in the canon")
                label = attrs.get("label") or entry.get("label") or entry["state"].capitalize()
                return self.mark(entry["state"], label, entry.get("evidence", []))
            ids = [i for i in attrs.get("ids", "").split(",") if i]
            return self.mark(attrs["state"], attrs["label"], ids, neg="neg" in attrs)
        return re.sub(r"<state-mark([^>]*)></state-mark>", repl, text)

    def format_fact(self, value: object) -> str:
        if isinstance(value, int):
            return f"{value:,}"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    def resolve_facts(self, text: str) -> str:
        def fact(match: re.Match) -> str:
            fid = match.group(1)
            if fid not in self.facts:
                raise SystemExit(f"fact: {fid!r} is not in the canon")
            entry = self.facts[fid]
            return f'<data class="fact" value="{esc(entry["value"])}" title="{esc(entry["label"])}">{self.format_fact(entry["value"])}</data>'
        text = re.sub(r'<fact id="([^"]+)"></fact>', fact, text)

        def ref(match: re.Match) -> str:
            field = match.group(1)
            config = self.canon["referenceConfiguration"]
            if field not in config:
                raise SystemExit(f"ref-config: {field!r} is not in the canon")
            return esc(config[field])
        text = re.sub(r'<ref-config field="([^"]+)"></ref-config>', ref, text)

        def figures(_: re.Match) -> str:
            parts = []
            for fid in ("fact.reference-cards", "fact.native-operations", "fact.universal-claims"):
                entry = self.facts[fid]
                parts.append(f'<div><dt class="sheet">{esc(entry["label"])}</dt><dd><data value="{esc(entry["value"])}">{self.format_fact(entry["value"])}</data></dd></div>')
            return '<dl aria-label="Reference figures">' + "".join(parts) + "</dl>"
        return re.sub(r"<sheet-figure></sheet-figure>", figures, text)

    # ---------- chrome ----------
    def head(self, page: dict) -> str:
        path = page["path"]
        rel = self.depth(path)
        url = self.url(path)
        site = self.site
        card = site["socialCard"]
        card_url = self.base + card["path"]
        is_home = page["kind"] == "home"
        verification = "".join(f'<meta name="{k}" content="{v}">' for k, v in site["verification"].items()) if is_home else ""
        robots = "index,follow,max-image-preview:large,max-snippet:-1,max-video-preview:-1"
        lines = [
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<title>{esc(page["title"])}</title>',
            f'<meta name="description" content="{esc(page["description"])}">',
            f'<link rel="canonical" href="{url}">',
            f'<meta name="author" content="{esc(site["author"]["name"])}">',
            f'<meta name="robots" content="{robots}">',
            f'<meta name="googlebot" content="{robots}">',
            verification,
            '<meta name="color-scheme" content="light dark">',
            f'<meta name="theme-color" media="(prefers-color-scheme: light)" content="{site["themeColor"]["light"]}">',
            f'<meta name="theme-color" media="(prefers-color-scheme: dark)" content="{site["themeColor"]["dark"]}">',
            f'<meta name="generator" content="cuda-compatibility site build {VERSION}">',
            f'<meta property="og:type" content="{"website" if is_home else "article"}">',
            f'<meta property="og:site_name" content="{esc(site["name"])}">',
            f'<meta property="og:locale" content="en_US">',
            f'<meta property="og:url" content="{url}">',
            f'<meta property="og:title" content="{esc(page["ogTitle"])}">',
            f'<meta property="og:description" content="{esc(page["description"])}">',
            f'<meta property="og:image" content="{card_url}">',
            f'<meta property="og:image:secure_url" content="{card_url}">',
            '<meta property="og:image:type" content="image/png">',
            f'<meta property="og:image:width" content="{card["width"]}">',
            f'<meta property="og:image:height" content="{card["height"]}">',
            f'<meta property="og:image:alt" content="{esc(card["alt"])}">',
            "" if is_home else f'<meta property="article:published_time" content="{page["published"]}">',
            "" if is_home else f'<meta property="article:modified_time" content="{page["updated"]}">',
            "" if is_home else f'<meta property="article:author" content="{esc(site["author"]["url"])}">',
            '<meta name="twitter:card" content="summary_large_image">',
            f'<meta name="twitter:title" content="{esc(page["ogTitle"])}">',
            f'<meta name="twitter:description" content="{esc(page["description"])}">',
            f'<meta name="twitter:image" content="{card_url}">',
            f'<meta name="twitter:image:alt" content="{esc(card["alt"])}">',
            f'<link rel="icon" href="{rel}favicon.svg" type="image/svg+xml">',
            f'<link rel="apple-touch-icon" href="{rel}assets/icon-180.png">',
            f'<link rel="manifest" href="{rel}manifest.webmanifest">',
            f'<link rel="author" href="{esc(site["author"]["url"])}">',
            "".join(f'<link rel="license" href="{u}">' for u in site["licenseUrls"]),
            f'<link rel="alternate" type="text/plain" href="{rel}llms.txt" title="Agent-readable index">',
            f'<link rel="alternate" type="application/atom+xml" href="{rel}feed.xml" title="{esc(site["name"])} revisions">',
            "".join(f'<link rel="me" href="{u}">' for u in site["author"]["sameAs"]),
            f'<link rel="preload" href="{rel}fonts/archivo-variable-latin.woff2" as="font" type="font/woff2" crossorigin>',
            f'<link rel="preload" href="{rel}assets/titan-wireframe.webp" as="image" type="image/webp" fetchpriority="high">' if is_home else "",
            f'<link rel="stylesheet" href="{rel}styles.css">',
            f'<script type="application/ld+json">{self.jsonld(page)}</script>',
        ]
        return "\n".join(line for line in lines if line)

    def jsonld(self, page: dict) -> str:
        site = self.site
        base = self.base
        url = self.url(page["path"])
        author = {"@type": "Person", "@id": f"{base}#author", "name": site["author"]["name"], "alternateName": site["author"]["legalName"], "url": site["author"]["url"], "sameAs": site["author"]["sameAs"]}
        website = {"@type": "WebSite", "@id": f"{base}#website", "url": base, "name": site["name"], "inLanguage": "en", "publisher": {"@id": f"{base}#author"},
                   "potentialAction": {"@type": "SearchAction", "target": {"@type": "EntryPoint", "urlTemplate": f"{base}docs/index.html?q={{search_term_string}}"}, "query-input": "required name=search_term_string"}}
        software = {"@type": "SoftwareApplication", "@id": f"{base}#software", "name": site["name"], "url": base, "softwareVersion": VERSION,
                    "description": "An experimental compatibility layer for selected PyTorch CUDA 13 operations on older NVIDIA GPUs, with actual device identity preserved.",
                    "applicationCategory": "DeveloperApplication", "operatingSystem": "Linux x86_64", "programmingLanguage": ["Python", "C", "CUDA"],
                    "license": site["licenseUrls"], "codeRepository": site["repository"], "author": {"@id": f"{base}#author"}, "isAccessibleForFree": True,
                    "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}}
        crumbs = [{"@type": "ListItem", "position": 1, "name": "Home", "item": base}]
        if page["path"].startswith("docs/") and page["path"] != "docs/index.html":
            crumbs.append({"@type": "ListItem", "position": 2, "name": "Documentation", "item": f"{base}docs/index.html"})
        if page["kind"] != "home":
            crumbs.append({"@type": "ListItem", "position": len(crumbs) + 1, "name": page["ogTitle"], "item": url})
        breadcrumb = {"@type": "BreadcrumbList", "@id": f"{url}#breadcrumb", "itemListElement": crumbs}
        graph: list[dict] = [website, author, software]
        if page["kind"] == "home":
            graph.append({"@type": "WebPage", "@id": f"{url}#webpage", "url": url, "name": page["title"], "description": page["description"], "isPartOf": {"@id": f"{base}#website"}, "about": {"@id": f"{base}#software"}, "dateModified": page["updated"], "inLanguage": "en", "breadcrumb": {"@id": f"{url}#breadcrumb"}})
        else:
            graph.append({"@type": "TechArticle", "@id": f"{url}#article", "headline": page["ogTitle"], "description": page["description"], "url": url, "mainEntityOfPage": url,
                          "author": {"@id": f"{base}#author"}, "publisher": {"@id": f"{base}#author"}, "isPartOf": {"@id": f"{base}#website"}, "about": {"@id": f"{base}#software"},
                          "datePublished": page["published"], "dateModified": page["updated"], "inLanguage": "en", "license": site["licenseUrls"][0], "breadcrumb": {"@id": f"{url}#breadcrumb"}})
        graph.append(breadcrumb)
        return json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False, separators=(",", ":"))

    def header(self, page: dict) -> str:
        path = page["path"]
        links = []
        for item in self.site["primaryNav"]:
            current = ' aria-current="page"' if item.get("section") == "docs" and page["kind"] == "docs" else ""
            links.append(f'<a href="{item["href"]}"{current}>{esc(item["label"])}</a>')
        reg = '<svg class="reg l" aria-hidden="true" viewBox="0 0 16 16"><circle cx="8" cy="8" r="5" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M8 0v16M0 8h16" stroke="currentColor" stroke-width="1.2"/></svg><svg class="reg r" aria-hidden="true" viewBox="0 0 16 16"><circle cx="8" cy="8" r="5" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M8 0v16M0 8h16" stroke="currentColor" stroke-width="1.2"/></svg>'
        return self.relativize(
            '<header class="site-header">' + reg + '<div class="wrap">'
            '<a class="brand" href="@/index.html" rel="home"><svg aria-hidden="true" width="26" height="26" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="3"><rect x="5" y="5" width="22" height="22"></rect><rect x="12" y="12" width="8" height="8" fill="currentColor" stroke="none"></rect></svg>CUDA Compatibility</a>'
            '<div class="cluster" style="gap:32px"><nav aria-label="Main navigation">' + "".join(links) + "</nav>"
            f'<a class="repo" href="{self.site["repository"]}">Repository<svg aria-hidden="true" width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 10 10 2M4 2h6v6"></path></svg></a></div>'
            "</div></header>", path)

    def sidebar(self, page: dict, sections: list[tuple[str, str]]) -> str:
        items = []
        for other in self.pages:
            if other["kind"] != "docs":
                continue
            current = ' aria-current="page"' if other["path"] == page["path"] else ""
            items.append(f'<li><a href="@/{other["path"]}"{current}><i>{other["sheet"]}</i>{esc(other["navLabel"])}</a></li>')
        items.append('<li><a href="@/llms.txt"><i>+</i>Agent-readable index</a></li>')
        on_sheet = "".join(f'<li><a href="#{sid}"><i>{chr(65 + i)}</i>{esc(title)}</a></li>' for i, (sid, title) in enumerate(sections))
        crumbs = '<nav aria-label="Breadcrumb"><ol class="crumbs"><li><a href="@/index.html">Home</a></li><li><a href="@/docs/index.html">Documentation</a></li>' + (f'<li aria-current="page">{esc(page["ogTitle"])}</li>' if page["path"] != "docs/index.html" else "") + "</ol></nav>"
        return self.relativize(
            "<aside>" + crumbs + '<p class="sheet">Sheets</p><nav aria-label="Documentation pages"><ul class="side">' + "".join(items) + "</ul></nav>"
            + ('<p class="sheet">On this sheet</p><nav aria-label="On this sheet"><ul class="side thin">' + on_sheet + "</ul></nav>" if on_sheet else "")
            + "</aside>", page["path"])

    def presence(self) -> str:
        parts = []
        for entry in self.canon.get("presence", []):
            parts.append(f'<div><span class="sheet">{esc(entry["title"])}</span>{self.mark(entry["state"], entry.get("label") or entry["state"], entry.get("evidence", []))}</div>')
        return '<div class="presence" aria-label="Digital presence states">' + "".join(parts) + "</div>"

    def footer(self, page: dict) -> str:
        site = self.site
        path = page["path"]
        issue = f'{site["repository"]}/issues/new?title=Correction%3A%20sheet%20{page["sheet"]}%20{esc(page["navLabel"]).replace(" ", "%20")}'
        tb = (
            '<dl class="tb" aria-label="Title block">'
            f'<div><dt>Project</dt><dd>{esc(site["name"])}</dd></div>'
            f'<div><dt>Drawn by</dt><dd><a href="{esc(site["author"]["url"])}" rel="author">{esc(site["author"]["name"])}</a></dd></div>'
            f'<div><dt>Project version</dt><dd>{esc(VERSION)}</dd></div>'
            f'<div><dt>License</dt><dd>{esc(site["license"])}</dd></div>'
            '<div><dt>Status</dt><dd>Active research</dd></div>'
            f'<div><dt>Sheet</dt><dd>{page["sheet"]} / {len(self.pages):02d}, {esc(page["navLabel"].lower())}</dd></div>'
            f'<div><dt>Surface</dt><dd>{esc(page["profile"])}; resolved from <code>site/data/site-canon.json</code></dd></div>'
            '<div><dt>Recipient</dt><dd>None named, status primitive</dd></div>'
            f'<div><dt>Canon digest</dt><dd><code>{hashlib.sha256(self.canon_text.encode("utf-8")).hexdigest()[:12]}</code></dd></div>'
            f'<div><dt>Correct this sheet</dt><dd><a href="{issue}">Open an issue naming the record</a></dd></div>'
            "</dl>")
        notes = '<div class="stack"><p class="dim"><span>General notes, all sheets</span></p><ol class="gn">' + "".join(f"<li>{esc(n)}</li>" for n in site["generalNotes"]) + "</ol></div>"
        rev = ('<table class="rev"><caption class="visually-hidden">Revision table</caption><thead><tr><th scope="col">Rev</th><th scope="col">Date</th><th scope="col">Change</th><th scope="col">By</th></tr></thead><tbody>'
               + "".join(f'<tr><td>{esc(r["rev"])}</td><td><time datetime="{r["date"]}">{r["date"]}</time></td><td>{esc(r["change"])}</td><td>{esc(r["by"])}</td></tr>' for r in site["revisions"]) + "</tbody></table>")
        links = (f'<div class="split"><span style="color:#B8B8B2">Independent research, not affiliated with NVIDIA. Hardware identity stays real.</span>'
                 f'<div class="cluster"><a href="{site["author"]["sameAs"][0]}" rel="me">GitHub</a><a href="{site["author"]["sameAs"][1]}" rel="me">LinkedIn</a><a href="{site["author"]["sameAs"][2]}" rel="me">ORCID</a><a href="@/docs/privacy.html">Privacy and measurement</a><a href="@/llms.txt">llms.txt</a><a href="@/feed.xml">Feed</a></div></div>')
        return self.relativize('<footer class="site-footer"><div class="wrap">' + tb + '<p class="dim"><span>Digital presence, per record</span></p>' + self.presence() + notes + rev + links + "</div></footer>", path)

    # ---------- pages ----------
    def sections_of(self, body: str) -> list[tuple[str, str]]:
        found = []
        for match in re.finditer(r'<section[^>]*\bid="([^"]+)"[^>]*>(.*?)</section>', body, re.S):
            heading = re.search(r"<h2[^>]*>(.*?)</h2>", match.group(2), re.S)
            if heading:
                found.append((match.group(1), re.sub(r"<[^>]+>", "", heading.group(1)).strip()))
        return found

    def index_page(self, page: dict, body: str) -> None:
        text_page = re.sub(r"<[^>]+>", " ", body)
        self.full_text.append(f"# {page['ogTitle']}\n{self.url(page['path'])}\n\n" + re.sub(r"\s+", " ", html.unescape(text_page)).strip() + "\n")
        for match in re.finditer(r'<section[^>]*\bid="([^"]+)"[^>]*>(.*?)</section>', body, re.S):
            heading = re.search(r"<h2[^>]*>(.*?)</h2>", match.group(2), re.S)
            if not heading:
                continue
            title = re.sub(r"<[^>]+>", "", heading.group(1)).strip()
            text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", match.group(2)))).strip()
            self.search.append({"page": page["navLabel"], "url": f"{page['path']}#{match.group(1)}", "title": title, "text": text[:600]})

    def render(self, page: dict) -> str:
        path = page["path"]
        fragment = (SRC / "pages" / path).read_text(encoding="utf-8")
        body = self.resolve_facts(self.resolve_marks(self.relativize(fragment, path)))
        sections = self.sections_of(body)
        self.index_page(page, body)
        if page["kind"] == "home":
            main = f'<main id="main" class="home">{body}</main>'
        else:
            band, _, content = body.partition("<!-- content -->")
            main = f'{band}<main id="main" class="wrap docs-main">{self.sidebar(page, sections)}<div class="content">{content}</div></main>'
        rel = self.depth(path)
        return ("<!doctype html>\n"
                f'<html lang="en" class="no-js" data-policy="{esc(self.site["policyVersion"])}" data-sheet="{page["sheet"]}">\n<head>\n{self.head(page)}\n</head>\n'
                f'<body class="page{" home" if page["kind"] == "home" else ""}">\n<a class="skip-link" href="#main">Skip to content</a>\n{self.header(page)}\n{main}\n{self.footer(page)}\n'
                f'<script src="{rel}site.js" defer></script>\n<script src="{rel}analytics.js" defer></script>\n</body>\n</html>\n')

    # ---------- derived files ----------
    def sitemap(self) -> str:
        items = "".join(f"<url><loc>{xml_escape(self.url(p['path']))}</loc><lastmod>{p['updated']}</lastmod></url>" for p in self.pages)
        return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{items}</urlset>\n'

    def feed(self) -> str:
        site = self.site
        latest = max(r["date"] for r in site["revisions"])
        entries = "".join(
            f'<entry><title>Rev {xml_escape(r["rev"])}: {xml_escape(r["change"])}</title><id>{xml_escape(self.base)}#rev-{xml_escape(r["rev"])}</id>'
            f'<updated>{r["date"]}T00:00:00Z</updated><link href="{xml_escape(self.base)}"/><author><name>{xml_escape(site["author"]["name"])}</name></author>'
            f'<summary>{xml_escape(r["change"])}</summary></entry>' for r in reversed(site["revisions"]))
        return (f'<?xml version="1.0" encoding="utf-8"?>\n<feed xmlns="http://www.w3.org/2005/Atom"><title>{xml_escape(site["name"])} revisions</title>'
                f'<id>{xml_escape(self.base)}feed.xml</id><link href="{xml_escape(self.base)}feed.xml" rel="self"/><link href="{xml_escape(self.base)}"/>'
                f'<updated>{latest}T00:00:00Z</updated><author><name>{xml_escape(site["author"]["name"])}</name><uri>{xml_escape(site["author"]["url"])}</uri></author>{entries}</feed>\n')

    def llms(self) -> str:
        lines = [f"# {self.site['name']}", "",
                 "> CUDA Compatibility is an independent, experimental project for running selected PyTorch CUDA 13 operations on older NVIDIA GPUs. The current adapter is Linux x86_64-only and gated to visible `sm_52` GPUs. It preserves actual hardware identity and does not claim general CUDA 13 support.", "",
                 "This is a convenience index for people and automated agents. It is not a standardized crawler directive and does not guarantee discovery, retrieval, citation, or model training. Every state on the site names the record that backs it; `site/data/site-canon.json` in the repository is the canonical state and `records/` holds the evidence.", "",
                 "## Sheets"]
        for page in self.pages:
            lines.append(f"- [{page['ogTitle']}]({self.url(page['path'])}): {page['description']}")
        lines += ["", "## Project identity", f"- Project repository: {self.site['repository']}", f"- Author: {self.site['author']['name']} ({self.site['author']['url']})", f"- ORCID: {self.site['author']['sameAs'][2]}", f"- Version: {VERSION}", "- Project is independent and not affiliated with NVIDIA.", "",
                  "## Machine-readable, relative to this file", "- Full text of every sheet: llms-full.txt", "- Section search index: search.json", "- Revision feed: feed.xml", "- Sitemap: sitemap.xml", "",
                  "## Claim boundary", "A successful CUDA version query, import, or profile audit does not prove workload compatibility. Do not infer support for unlisted operators, APIs, libraries, data types, devices, training, or performance. Unverified means no record exists; it is not refutation.", ""]
        return "\n".join(lines)

    def manifest(self) -> str:
        return json.dumps({"name": self.site["name"], "short_name": "CUDA Compat", "description": self.pages[0]["description"], "start_url": self.site["prefix"], "scope": self.site["prefix"], "display": "browser",
                           "background_color": self.site["themeColor"]["light"], "theme_color": self.site["themeColor"]["light"],
                           "icons": [{"src": "favicon.svg", "sizes": "any", "type": "image/svg+xml"}, {"src": "assets/icon-180.png", "sizes": "180x180", "type": "image/png"}, {"src": "assets/icon-512.png", "sizes": "512x512", "type": "image/png"}]}, indent=2) + "\n"

    def outputs(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for page in self.pages:
            out[page["path"]] = self.render(page)
        out["sitemap.xml"] = self.sitemap()
        out["feed.xml"] = self.feed()
        out["llms.txt"] = self.llms()
        out["llms-full.txt"] = f"# {self.site['name']}, full text\n\n" + "\n".join(self.full_text)
        out["search.json"] = json.dumps(self.search, ensure_ascii=False, separators=(",", ":")) + "\n"
        out["manifest.webmanifest"] = self.manifest()
        out["styles.css"] = (SRC / "styles.css").read_text(encoding="utf-8")
        out["site.js"] = (SRC / "site.js").read_text(encoding="utf-8")
        return out


def main() -> int:
    check = "--check" in sys.argv
    outputs = Build().outputs()
    drift = []
    for name, text in outputs.items():
        target = SITE / name
        if check:
            if not target.is_file() or target.read_text(encoding="utf-8") != text:
                drift.append(name)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    if check:
        if drift:
            print("SITE DRIFT: committed site differs from a fresh build\n" + "\n".join(f"- site/{d}" for d in drift) + "\nrun: python3 scripts/build_site.py", file=sys.stderr)
            return 1
        print(f"OK site build: {len(outputs)} outputs match a fresh build")
        return 0
    print(f"wrote {len(outputs)} files under site/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

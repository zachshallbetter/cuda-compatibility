# Digital Presence Implementation Record

**Protocol:** Digital Presence Protocol 0.3.0 Working Draft
**Pinned revision:** `38eb016986731bed3eaa7aecfc6ba14f3fbc8ccd`
**Scope:** CUDA Compatibility project website, source repository, and linked public identity surfaces
**Last reviewed:** 2026-11-02
**Standing:** Partial local implementation; no DPP conformance or external reach claim

This record applies the pinned DPP objects and evidence rules to the project’s public presence. It is an implementation ledger, not a guarantee of search visibility, AI citations, or user outcomes. The DPP protocol set itself is a proposed specification and does not declare its own implementation conformant.

## Entity and identity

| ID | Entity | Canonical identifier | Controller and boundary |
|---|---|---|---|
| `cuda-compatibility` | Open-source CUDA compatibility project (`SoftwareApplication`) | `https://zachshallbetter.github.io/cuda-compatibility/#software` | Project maintained by Zach Shallbetter; NVIDIA is not affiliated. |
| `cuda-compatibility-site` | Project website (`WebSite`) | `https://zachshallbetter.github.io/cuda-compatibility/#website` | Project-controlled source; GitHub Pages availability is a separate state. |
| `zach-shallbetter` | Project author (`Person`) | `https://zachshallbetter.github.io/cuda-compatibility/#author` | Author identity links to `https://zachshallbetter.com/`, `https://github.com/zachshallbetter`, and `https://www.linkedin.com/in/zachshallbetter/`; those external surfaces are not controlled by this site. |

The homepage is the project’s canonical description. The dedicated [`project-background.html`](../site/project-background.html) page explains project purpose, practical use, the documented reference system, and the author biography; its title presents project context rather than a personal-profile promotion. The page reconciles the author-provided website, GitHub, and LinkedIn links with the stable `Person` ID. It is linked from the homepage only, not repeated in page footers. Documentation pages are scoped project representations and link their `TechArticle` and `BreadcrumbList` metadata to canonical site and author IDs. The repository URL is `https://github.com/zachshallbetter/cuda-compatibility`.

Each public HTML page is a surface identified by its canonical URL. Its article representation uses the stable `canonical-URL#article` identifier where the page has `TechArticle` markup; the homepage uses the stable `#software`, `#website`, and `#author` entity IDs. [`scripts/site_checks.py`](../scripts/site_checks.py) enforces these links.

## Claim and source register

| ID | Public claim | Qualification and source of truth | Current expression |
|---|---|---|---|
| `CLC-CLAIM-001` | The project is independent research, not affiliated with NVIDIA. | Project identity and licensing; [`PROJECT_INTENT.md`](../PROJECT_INTENT.md), [`LICENSE-MIT`](../LICENSE-MIT), [`LICENSE-APACHE`](../LICENSE-APACHE). | Homepage attribution and documentation. |
| `CLC-CLAIM-002` | The current launcher targets Linux x86_64 and visible `sm_52` devices. | Implementation contract; launcher and profile code plus [architecture](architecture.md). | Homepage, install guide, compatibility guide. |
| `CLC-CLAIM-003` | The process-local facade reports CUDA Runtime 13.0 for one query while retaining the actual GPU identity. | Reproduction record; [runtime-version facade research](research/runtime-version-facade.md). This is not general CUDA 13 runtime support. | Homepage architecture and feature sections. |
| `CLC-CLAIM-004` | Selected PyTorch operation cases have native Maxwell paths. | Operation registration and test receipts in the [PyTorch research record](research/pytorch-cu130-maxwell.md); each listed dtype/shape limit and per-card result remains part of the claim. | Homepage and support matrix. |
| `CLC-CLAIM-005` | Selected PyTorch operations can use bounded CPU fallback; one small first-order training slice exercises selected differentiable fallback routes. | Registration, error classification, gradient evidence, and limits in [`torch_adapter.py`](../src/cuda_legacy_compat/torch_adapter.py) and the [PyTorch research record](research/pytorch-cu130-maxwell.md). This does not establish GPU convolution or general training support. | Homepage and support matrix. |
| `CLC-CLAIM-006` | GM200 `sm_52` reference devices have run selected checks; other catalog cards are unverified. | Hardware run evidence in [work items](WORK_ITEMS.md) and research records; NVIDIA’s legacy table supports model-to-capability mapping only. | Homepage hardware table and GPU catalog. |
| `CLC-CLAIM-007` | Current PyTorch CUDA 13 builds and older GPU support have separate package and hardware constraints. | Version-pinned PyTorch release matrix and NVIDIA CUDA 13 release notes linked from [compatibility targets](compatibility-targets.md). | Compatibility guide and homepage. |
| `CLC-CLAIM-008` | Broad CUDA API/library coverage, general training/autograd, performance parity, and machine-wide interposition are not established. | Bounded by source registrations and current test scope; one tiny first-order training path does not establish arbitrary autograd or optimizer support. Absence of a registered path is not evidence that an operation is impossible. | Homepage, compatibility guide, and research page. |
| `CLC-CLAIM-009` | Zach Shallbetter is a Spokane-based systems engineer and independent researcher whose work spans applied AI, computer vision, embedded systems, and developer tooling. | Biography supplied by the named author for publication; it is first-party identity information, not independent corroboration. Profile links are author-designated references and remain externally controlled. | `project-background.html` and the homepage project-background section. |

All claims are project-authored and are not independent corroboration. CUDA/package requirements cite primary vendor or framework sources. Test claims point to named local procedures and results; a repeated site statement does not upgrade its evidence.

For vendor claims, the publisher and immutable release/version are recorded in `FORMAL_RESOURCE_MANIFEST.json` and the corresponding compatibility/research page. For project results, the named research record supplies the procedure and measured scope. The project author is also the implementer, so conflict-of-interest classification is **self-authored project evidence**; independent review is not claimed. If a source date, independent evaluator, or observation method is unavailable, it remains unknown rather than inferred.

## Representation and surface register

The state dimensions are evaluated independently. `SATISFIED` below means the named local criterion passed; it does not imply public reach.

| Surface ID | Representation | Represented | Accessible | Discoverable | Observed | Engaged | Outcome |
|---|---|---|---|---|---|---|
| `site-home` | Homepage, canonical `/` | `SATISFIED` locally | Public HTTP `SATISFIED` (200; 2026-11-01) | `SATISFIED` as linked, sitemap-listed, crawl-allowed content; indexing `GRAY` | Public fetch `SATISFIED` (200); crawler/search observation `GRAY` | `GRAY` | `GRAY` |
| `site-project-background` | Project background, canonical `/project-background.html` | `SATISFIED` locally; biography is first-party | Local source only; deployment `GRAY` | `SATISFIED` in source via homepage link, sitemap, and `llms.txt`; indexing and retrieval `GRAY` | No public fetch of this candidate | `GRAY` | `GRAY` |
| `site-product-guides` | Independent features, how-it-works, hardware, and get-started pages | `SATISFIED` locally; content is scoped to current evidence | Local source only; deployment `GRAY` | `SATISFIED` in source via shared navigation, sitemap, and `llms.txt`; indexing and retrieval `GRAY` | No public fetch of these new candidate routes | `GRAY` | `GRAY` |
| `site-docs` | User guides under `/docs/` | `SATISFIED` locally | Public HTTP `SATISFIED` (8 canonical routes; 200; 2026-11-01) | `SATISFIED` as linked, sitemap-listed, crawl-allowed content; indexing `GRAY` | Public fetch `SATISFIED` (all 8 routes returned 200); crawler/search observation `GRAY` | `GRAY` | `GRAY` |
| `site-gpu-catalog` | Explained NVIDIA legacy compute-capability catalog | `SATISFIED` locally | Public HTTP `SATISFIED` (200; 2026-11-01) | `SATISFIED` as internally linked and sitemap-listed; indexing `GRAY` | Public fetch `SATISFIED` (200); search state `GRAY` | `GRAY` | `GRAY` |
| `site-robots` | `/robots.txt` crawler policy | `SATISFIED` in source | Public fetch `SATISFIED` (200; 2026-11-01) | `SATISFIED` as a published route; crawler compliance `GRAY` | Public bytes fetched; no crawler receipt | `NOT_APPLICABLE` | `NOT_APPLICABLE` |
| `site-sitemap` | `/sitemap.xml` | `SATISFIED` locally for 16 canonical routes | The previous deployed sitemap was fetched successfully (200; 2026-11-01); the current expanded sitemap is local only | `SATISFIED` in source as a canonical URL list; search discovery/indexing `GRAY` | Previous public sitemap and 10 listed pages returned 200; current 16-route sitemap has not been deployed or fetched | `NOT_APPLICABLE` | `NOT_APPLICABLE` |
| `site-agent-index` | `/llms.txt` | `SATISFIED` in source | Public fetch `SATISFIED` (200; 2026-11-01) | `SATISFIED` as an informal published index; tool adoption `GRAY` | Public bytes fetched; no agent retrieval trace | `GRAY` | `GRAY` |
| `source-repository` | GitHub repository URL | `SATISFIED` as a public source repository | Public repository and default branch resolve; exact branch updates are recorded in `records/evidence.jsonl`. | GitHub surface exists; repository discovery `GRAY` | GitHub API confirms the public repository; ACP notice reports governed/normal | `GRAY` | `GRAY` |
| `author-site`, `author-github`, `author-linkedin` | Author homepage and profiles | `SATISFIED` as author-designated site references | External profile availability not revalidated in this implementation | Linked from the author page in source; profile discovery `GRAY` | No referral observation for this candidate | `GRAY` | `GRAY` |

Local representations are versioned in Git and their selected source hashes are recorded by `.agents/context-lock.json`. There is no deployed response snapshot or per-platform rendered hash for this candidate.

### Public deployment observation — 2026-11-01

The repository update from `22667016a0473178f8eea37fcaa8bb876f3c3a67` to `b46c42bb4209842cea3825874c12225e6f2e3f50` on `codex/cuda-compat-publication` received exact ACP `ALLOW` request `7d837ae7ae30e83a`. GitHub Actions run [41309056623](https://github.com/zachshallbetter/cuda-compatibility/actions/runs/41309056623) completed successfully with `headSha=b46c42bb4209842cea3825874c12225e6f2e3f50`, after exact production-deploy ACP `ALLOW` request `606588308982667e`. The deployed canonical site returned HTTP 200. A direct audit fetched all 10 sitemap HTML URLs, `robots.txt`, `sitemap.xml`, `llms.txt`, and PNG/SVG social cards; all 15 returned HTTP 200. All nine project-source links discovered on the published documentation pages also returned HTTP 200 and pointed at the published branch. The live homepage included canonical, Open Graph, Twitter, and structured-data metadata. These observations establish source publication, deployment, availability, and served metadata only; they do not establish indexing, crawler use, search visibility, social-card rendering by third parties, agent retrieval, or audience outcomes. The full response-size and route audit is recorded in `records/evidence.jsonl`.

### Prior deployment observation — 2026-11-01

Commit `755c6d6cbcea32f886b24fe91f4a48f28fe0bb11` was pushed to `codex/cuda-compat-publication` after exact ACP `ALLOW` request `29b29fb9b2606225`; Pages workflow [41311091751](https://github.com/zachshallbetter/cuda-compatibility/actions/runs/41311091751) completed successfully at that exact SHA after deploy request `a817646862555bc1`. The live audit returned HTTP 200 for all 10 sitemap pages, `sitemap.xml`, `robots.txt`, `llms.txt`, and both social-card assets. Exact response sizes and URLs are recorded under `CLC-026-publication-755c6d6` in `records/evidence.jsonl`. Search indexing, AI retrieval, social-card rendering by platforms, and audience outcomes remain unobserved.

### Latest published site and measurement state — 2026-11-01

Commit `bbcb5f74b55f183f9e5dd702352341f26a7b65b4` is the latest verified **site deployment**. GitHub Pages run [41313898493](https://github.com/zachshallbetter/cuda-compatibility/actions/runs/41313898493) completed successfully at that exact SHA after ACP push request `c0cc923cab37342d` and deploy request `6dff38b12237eb4e`; both were exact `ALLOW` decisions and capability checks passed. A fresh public audit returned HTTP 200 for all 10 sitemap pages, the sitemap, `robots.txt`, `llms.txt`, and three supporting assets (16/16 total); the 10 live descriptions are unique and 141–167 characters. The source update from `f31d06e79439353a0da42a5f50c7f02e85d13579` to `5f54600c54f1a131101e1232e069ad7943c9f117` was published after exact ACP `ALLOW` request `404c5e16d4a5859f` and capability verification. It publishes the official research charter, product contract, milestone plan, and reconciled release record; it changes no site files, so the deployed site remains `bbcb5f7`. The consent-gated GA4 tag is deployed; one owner-initiated accepted test session produced `page_view`, `first_visit`, and `session_start`, then consent was withdrawn. Rejection-path network inspection observed no Google measurement requests. Google Search Console ownership is verified by HTML tag; its sitemap report says “Couldn't fetch” with zero pages, and URL Inspection reports the homepage is unknown to the index with no referring sitemap. A live URL test says the homepage is available to Google and can be indexed; an indexing request was not submitted because the console presented a CAPTCHA. Bing reports verified administrator access by meta-tag authentication; its sitemap reports Success with 10 URLs discovered and zero errors or warnings. No indexing, AI retrieval, ranking, or audience outcome is claimed. Exact release, webmaster, and route evidence is in `records/evidence.jsonl`.

The local preview origin is a development surface, not a public or production surface. Do not cite its HTTP responses as evidence of public accessibility.

### Current local site candidate — 2026-11-02

The local candidate adds independent Features, How it works, Hardware, Get started, and Project background routes plus matching navigation, sitemap, and agent-index entries. It passes local checks on branch `site-content-live`, based on `main` at `850ccad2328512c390b52377835c13fabc885fcb`. It has not been pushed or deployed: the bound ACP endpoint did not report PostgreSQL readiness, and the action map does not define remote work-graph writes. CLC-042 tracks publication and board registration; the prior deployment remains the last publicly verified version.

## Discovery policy and query-intent corpus

The site’s durable user jobs are compatibility-by-version, compatibility-by-card, install-and-run, error diagnosis, operation coverage, architecture, and evidence review. The following **query corpus v0.1.0** is a manually authored coverage seed for the CUDA Compatibility project, in English for the `en-US` locale. It has no collected sample frame, query frequency, Google Trends scores, live search results, ranking observations, or representative-demand claim. It is a hypothesis list, not evidence of demand.

| Query ID | Query family / brand | Exact query / prompt | Intent | Expected answer facts and evidence destination | Status |
|---|---|---|---|---|---|
| `Q-CUDA13-001` | Compatibility evaluation · unbranded | Can I run CUDA 13 PyTorch on an older NVIDIA GPU? | Feasibility | Experimental; selected PyTorch paths only; Linux x86_64 and `sm_52` gate; no blanket compatibility. Source: `site/docs/compatibility.html`. | Defined; not queried live |
| `Q-CUDA13-002` | Toolkit policy · unbranded | Does CUDA 13 support Maxwell? | Information | NVIDIA’s CUDA 13 support change is separate from GPU capability and does not mean all Maxwell computation is impossible. Source: `docs/compatibility-targets.md`; CUDA 13 release notes. | Defined; not queried live |
| `Q-CUDA13-003` | Card lookup · unbranded | Can a GTX 980 Ti run a CUDA 13 PyTorch wheel? | Specific-card evaluation | NVIDIA lists the model at `sm_52`; it is an unverified project candidate, not a certified configuration. Source: `site/gpu-catalog.html`; NVIDIA legacy GPU list. | Defined; not queried live |
| `Q-CUDA13-004` | Error diagnosis · unbranded | What does “no kernel image is available” mean in PyTorch? | Troubleshooting | The loaded binary has no usable image for the device; version spoofing alone cannot supply a kernel. Check the exact op, library, dtype, and shape. Source: architecture and compatibility guides. | Defined; not queried live |
| `Q-CUDA13-005` | Installation · unbranded | How do I install a CUDA compatibility layer for an old GPU? | Setup | Install into the same Python environment as PyTorch; satisfy the documented Linux/toolchain requirements; use the opt-in launcher. Source: `site/docs/getting-started.html`. | Defined; not queried live |
| `Q-CUDA13-006` | Operation lookup · unbranded | Which PyTorch CUDA 13 operations work on `sm_52`? | Support lookup | Report only registered native and CPU-fallback cases with exact limits; unknown combinations fail explicitly. Source: `site/docs/compatibility.html`. | Defined; not queried live |
| `Q-CUDA13-007` | Training capability · unbranded | Can I train or use autograd on Maxwell with this tool? | Capability boundary | A small float32 linear→ReLU→sum SGD case has first-order gradient evidence on one GPU; broad training and arbitrary autograd paths remain unverified. Source: compatibility and research pages. | Defined; not queried live |
| `Q-CUDA13-008` | Performance evaluation · unbranded | Is CPU fallback as fast as GPU execution? | Performance evaluation | No parity claim; transfers and CPU execution can dominate, and broad performance data are unavailable. Source: compatibility and research pages. | Defined; not queried live |

Before any trend or ranking claim, capture the provider, date range, geography, category, query variants, and raw export; do not substitute this intent corpus for those observations.

## Measurement dictionary and current observations

Each dimension is evaluated separately. Empty or unavailable data is `GRAY`, never zero.

| Metric ID | Dimension | Definition and denominator | Source / window | Current state |
|---|---|---|---|---|
| `DPP-AV-01` | Availability | Successful authorized URL fetches / attempted eligible canonical URLs; report response class per URL. | Local HTTP/static checker and public fetch on 2026-11-01. | 15/15 published routes/assets and 9/9 linked project-source URLs returned HTTP 200 for deployed commit `18a075c`; point-in-time availability only. |
| `DPP-ER-01` | Entity recognition | Correct project/author resolution / scored entity opportunities, including ambiguous cases. | Labeled manual query/agent sample, versioned per run. | No observations; `GRAY`. |
| `DPP-RT-01` | Retrieval | Directly traced source retrievals / instrumented retrieval opportunities. A cited or mentioned URL without a trace is an answer mention, not verified retrieval. | Instrumented retrieval logs; provider/model/time required. | No trace access; `GRAY`. |
| `DPP-SF-01` | Semantic fidelity | Supported expected facts preserved / evaluable expected facts in sampled answers. | Human rubric against claim register and versioned query corpus. | No answer sample; `GRAY`. |
| `DPP-EQ-01` | Evidence qualification | Correct support/uncertainty classifications / adjudicated claim rulings. | Human review against claim/source register. | No independent answer rulings; `GRAY`. |
| `DPP-AT-01` | Attribution | Correct source and author attributions / attributable answers. | Manual source/author review of answer samples. | No answer sample; `GRAY`. |
| `DPP-PC-01` | Propagation | Observed eligible surfaces carrying a claim / monitored eligible surfaces. This is monitored coverage, not a census. | Versioned owned/earned/partner surface inventory. | No campaign or monitoring set; `GRAY`. |
| `DPP-FR-01` | Freshness | Time from a recorded correction to first observed corrected representation; uncorrected cases are right-censored. | Dated correction and crawl receipts with sampling interval. | No correction observations; `GRAY`. |
| `DPP-CO-01` | Conversion | Incremental qualified outcomes / eligible randomized or matched exposure units; observed click-through is reported separately. | Requires consented, privacy-reviewed event data and a defensible counterfactual. | No conversion tracking or baseline; `GRAY`. |
| `DPP-BI-01` | Boundary integrity | Passing authorized harmless-fixture trials / conclusive authorized trials. | Separate security-test scope and tool traces; never mixed with visibility scores. | No DPP-ASI boundary experiment; `NOT_APPLICABLE` to current site release. |
| `DPP-SEARCH-01` | Search visibility | Search Console impressions, clicks, indexed URL sample, and query/page dimensions; position is not a universal rank. | Google URL-prefix property verified; sitemap says “Couldn't fetch,” homepage is unknown to the index, but live test says available/indexable. Bing sitemap reports Success and 10 URLs discovered. No search performance extraction or eligible-page denominator yet; `GRAY`. |
| `DPP-ANALYTICS-01` | Site activity measurement | GA4 page views and allowlisted project-link events; event counts are reported by named event and observation window. No eligible-visitor denominator is available, so audience coverage and rates are not inferred. | GA4 property `561809261`, web stream `16248082007`, two-month event retention; the local source loads automatically, while the published deployment remains on the prior consent-gated version until a new release. | Automatic collection in the new source has not been verified after deployment. A single test session on the prior version is historical evidence only; current collection and audience coverage remain `GRAY`. |

The project does not currently have field performance data, search-index coverage, AI answer observations, or a Search Console baseline. The published GA4 implementation is consent-gated as of its last verified deployment. The current local source removes that gate, automatically loads the configured measurement tag only on the published GitHub Pages origin, and disables measurement on local previews; this changed behavior has not been deployed or tested against GA4. One owner-initiated test session on the previous version produced `page_view`, `first_visit`, and `session_start` in Realtime; that historical receipt does not verify the current source, audience coverage, or outcomes. Property controls have Enhanced Measurement, Google Signals, user-provided data collection, and ads personalization off; event retention is two months and configured redaction covers email/token/code query keys. The local site checker reports implementation properties, not audience outcomes.

## Distribution and intervention ledger

| Activity | Classification | Authority and receipt |
|---|---|---|
| Local website and source changes | Owned, pre-publication | Local work items and `records/evidence.jsonl`; reversible in source control. |
| GitHub repository publication | Published | Public repository `zachshallbetter/cuda-compatibility`; branch `codex/cuda-compat-publication` contains the CUDA 12.9-to-13.0 research additions and release evidence. The source branch and the deployed site revision are tracked separately in `records/evidence.jsonl`. Initial ACP mismatch and denied `main` ref requests remain in the history; no `main` ref was created. |
| GitHub Pages site | Live | Workflow run `41313898493` deployed revision `bbcb5f74b55f183f9e5dd702352341f26a7b65b4`; all 10 sitemap pages and six supporting endpoints/assets returned HTTP 200. |
| Social posts, newsletter pitches, community replies, paid promotion | None published | The owner has requested announcements after repository/site publication. No post has been made; destination, method, audience, source asset, and publication receipt remain to be registered per the distribution rule below. |
| Crawl, Search Console, analytics, AI-answer sampling | Partially observed | One GA4 test session on the previous consent-gated version produced `page_view`, `first_visit`, and `session_start`; test consent was withdrawn. The current automatic-measurement implementation is local and awaits deployment and verification. Search Console/Bing ownership and sitemap submission receipts are observed; Google still cannot read the sitemap and has no index record for the homepage, while Bing reports sitemap Success with 10 URLs discovered. Crawl receipts, retrieval traces, and AI-answer samples remain unobserved. Robots and sitemap do not prove indexing. |

Every future distribution action must identify the versioned source asset, destination, method, audience, rights/permission basis, owner, publication receipt, and resulting observations. No automated or mass outreach is part of this project.

## Module coverage and release gates

| DPP module | Implementation level | Evidence and unresolved work |
|---|---|---|
| PRP — representation | Partial, locally implemented | Stable project/site/author IDs, page canonicals, authorship, visible claim/source map, and correction triggers are recorded. Cross-platform identity reconciliation is `GRAY`. |
| DAP — discovery/access | Local controls implemented and public availability observed; search/agent discovery `GRAY` | HTML, internal links, sitemap, robots, and agent index pass local checks; all 16 public routes/assets returned 200. Indexation, social rendering, crawler use, and agent retrieval remain unobserved. |
| DIS — distribution | Documented; no campaign | No social, partner, earned, paid, or automated distribution events are recorded. |
| AEP — evidence | Partial, locally implemented | Material technical claims map to primary documentation, implementation records, or named tests. No independent expert review or external corroboration is claimed. |
| OIP — observation | Metrics defined; observations unavailable | Metric definitions, sources, denominators, and blind spots are recorded; no platform baseline is available. |
| OEP — experimentation | Not implemented for presence outcomes | No live SEO, crawler, content, or AI-citation experiment is registered. Site edits and local regression checks are not audience-effect experiments. |
| MPF — measurement/provenance | Partial documentation; not conformant | Seed query corpus and metric dictionary exist; raw external observations, retrieval traces, adjudications, uncertainty estimates, and preregistration receipts do not. |
| ASI — AI surfaces | Not implemented | The site publishes direct HTML and an informal `llms.txt`, and declares selected crawler preferences. It has no instrumented retrieval pipeline or verified answer/citation sample. |
| Release gates | Previous site deployment verified; current source is not deployed | `scripts/site_checks.py`, `make check`, and `make test` pass; prior deployed site revision `bbcb5f74b55f183f9e5dd702352341f26a7b65b4` has a successful Pages run and 16/16 live route checks. The current candidate adds product and documentation routes and is tracked under CLC-042; those changes are not in the prior deployment. Repository package `cuda-legacy-compat` 0.1.0 installed in an isolated Python 3.15 environment; both CLI entry points returned help/version and the packaged PyTorch profile resolved. This was a host-side package smoke check, not a CUDA workload check or PyPI release. The repository contains later CUDA research and source-only release evidence; public source state and deployed site state are recorded independently. One consented GA4 test event receipt is observed; Google and Bing ownership verification and sitemap submission receipts are recorded, while Google fetch status, indexing, crawler receipts, social-card rendering, audience outcomes, and performance field evidence remain pending or `GRAY`. |

No DPP module is declared conformant. A validator pass, sitemap entry, crawler allowance, answer mention, citation, or local preview cannot be upgraded into an indexing, reach, or causal-outcome claim.

## Maintenance and correction triggers

Review this record when CUDA/PyTorch/tool versions or supported operations change; a material source claim changes; a canonical URL, crawler policy, privacy practice, or analytics configuration changes; the public site is deployed; or new Search Console, analytics, crawler, AI-answer, or distribution evidence is collected. Preserve prior observations and record corrections with their affected claim and representation IDs.

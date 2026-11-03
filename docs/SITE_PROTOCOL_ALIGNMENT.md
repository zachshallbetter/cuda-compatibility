# Site protocol alignment

**Scope:** the public site (`site/`), its redesign, and the checks that gate it.
**Register reviewed:** the eighteen packages in the protocols register (`INDEX.md` 0.3.0, registry revision `alignment-2026-10-20`).
**Status of this document:** project record. It states which rules the site adopts, which it declines, and what each adoption is backed by. Conformance levels named here are the weakest honest ones; none has been reviewed outside the author.

Read with `docs/PROTOCOL_ADAPTERS.md` (how protocols are pinned) and `docs/DPP_IMPLEMENTATION.md` (presence ledger). This document does not repeat those.

## 1. What changed

| Artifact | Rule it answers | Gate |
|---|---|---|
| `site/data/site-canon.json` | SSS §1 `CANON != SURFACE != EXPRESSION != REPRESENTATION`; SES §1.5 (anything two visual languages could disagree about lives outside the semantic layer); SPS intent (identity and required content stable across expressions) | `scripts/check_site_canon.py` |
| `scripts/check_site_canon.py` | EQP §6 (missing evidence is never passing evidence); ICP §12.9 (missing is missing, never zero); APP E3 (every objective statement carries a lane and a proof artifact); RDP I2 (every gate has a demonstrated failure) | `make check`, `tests/test_site_canon.py` |
| `scripts/check_site_prose.py` | APP V1 (no em dash in body prose), V11 (banned terms), V3 (mean sentence length, reported), §5 (mechanical checks run before review) | `make check` |
| `scripts/build_site_surfaces.py`, `site/surfaces/*.surface.json` | SSS §19 `ResolvedSurface` fields, §10 eligibility outcomes (`unknown` is not `ineligible`), §18 operation exposure without permission, §20 trace, §21 fingerprint; `IMPLEMENTATION_BOUNDARY.md` §4 (no clock, network, or randomness in the resolver) | golden comparison in `make check`; determinism test |
| `schemas/semantic-surface.schema.json` | SSS §19 (`profile`, `subject`, `trace`, `fingerprint`), §18 typed `exposure` | existing validator plus JSON Schema |
| `contracts/site/*.icp.json` | ICP §9.1 declared parts, §9.4 outcome classes, §9.5 executable recovery, §12.5 receipts for persistent mutation, §4.2 (selected is not executed) | `scripts/validate-interaction-contract.py` in `make check` |
| `records/predictions.jsonl` | FCI Research Practices §2 (register the expectation before the work; commit order is the evidence; a prediction states what counts as failure); RDP P1, P2, P7 (`fails_if`, `registered_in`, `graded_in`) | graded by a later record, never by this one |
| `site/recipients.json` | RCP §8 (publish only derived status and the aggregate; never names, relations, or needs); §3 (a segment is not a recipient) | none; it is a declaration |
| `CITATION.cff`, `.zenodo.json` | RPP §13.2, §14.1 (ORCID bare in `.zenodo.json`, URL form in `CITATION.cff`; title parity across README, CFF, Zenodo); RDP V9 | `rpp-check.py` is not vendored here; parity is checked by eye until it is |
| `scripts/build_site.py`, `site-src/` | SSS §1 (one canon, many representations: every page is generated from `site/data/site-canon.json` plus one body fragment, never hand-edited); SES §1.3 (semantic layer: headings, link targets, operation identity, reading order live in the fragments and registry; expression lives in `site-src/styles.css`); DPP-CORE §2 and DAP (every page carries canonical, Open Graph, Twitter, JSON-LD with stable `#website`, `#author`, `#software`, `#article` and `#breadcrumb` ids, `rel=me`, `rel=license`, `rel=author`, a manifest, an Atom revision feed, `llms.txt`, `llms-full.txt`, `search.json`); HCML 04 (every mark carries its ladder rung in `data-ladder` and a visually hidden state label) | `build_site.py --check` drift gate in `make check`; `tests/test_site_build.py` |
| `site-src/site.js` | ICP §9.4 and §12.4: each stateful control is a custom element that declares its contract id in `data-contract` and records its outcome class in `data-outcome`; `copy-command` recovery is an action ("Select command"); `consent-choice` writes a receipt (before, after, time, policy) for every explicit choice, none for dismissal, and keeps earlier receipts on withdrawal (§12.5); `sort-table`, `site-search` and `hero-build` only add behaviour to complete HTML (no-script and reduced-motion states are the static page) | exercised by hand in a browser (not a CI gate) |
| `site/fonts/`, `site/assets/` | DPP-CORE §5 (no page-load request leaves the origin; fonts self-hosted under OFL 1.1; the hero figure, icons and social card rendered from sources by `scripts/render_site_assets.py`) | `site_checks.py` rejects external page-load resources |
| Live copy: eight em dashes removed from the pages (now enforced on the fragments through the build) | APP V1 | prose gate |

## 2. Rules the site now follows, by protocol

### Evidence Qualification Protocol (EQP 0.1.0)

- The site's state words are sub-dispositions and map to one core disposition each (EQP §11). The map is `stateVocabulary` in the canon: `available` and `experimental` are `QUALIFIED` for the listed claim and context only; `unverified` is `NOT_RUN` or `BLOCKED`, never `FAIL`; `contradicted` is `NOT_QUALIFIED` with the conflicting observation preserved (§13); `unknown` is a context the records never observed (§4).
- A state that asserts evidence must reference a record (`check_site_canon.py`); a state with no evidence is only ever `unverified` or `unknown` (§6, §7).
- The weakest-justified-claim ladder (§12) is the canon's `maturityLadder`. Nothing on the site reaches `empirically-validated`; the highest rung in use is `tested`.

### Interaction Contract Protocol (ICP 0.1.0)

- Four interactions are declared before they ship: consent choice (`persistent_mutation`, local), clipboard copy (`ephemeral`), result-report handoff, and launch-command handoff. Each names participants, boundary, outcome transitions, invariants, and an executable recovery (§9.5, §12.4: a label without executable semantics is not recovery). The copy control's recovery is a real "Select command" action; the consent dialog's is dismiss-as-no-change plus withdrawal that writes a new receipt (§12.5: reversal never deletes the original).
- Honest level: **Level 0, Vocabulary**, moving to Level 1 when the contract JSON validates in CI (it does, under the project's schema) and to Level 2 only once the page script is tested against the declared outcomes. Level 3 needs an authority resolver and audit this site does not have (§15.1). Assurance states are kept separate (§15.2).
- Anti-patterns from §28 now avoided by design: no "something went wrong"; no success without a receipt for the consent change; no textual recovery without an action; no evidence boolean without provenance.

### Semantic Surface System (SSS 0.1.0), Semantic Expression System (SES 1.0.2), Semantic Publication Substrate (SPS 0.1.0)

- Every page is a persisted `ResolvedSurface` plus its representation; the canon is the only source of state (SSS-INV-001). Profiles: home `focus`, docs index `collection`, install `focus`/`operate`, support matrix `comparison`, architecture `neighborhood`, CLI `collection`, research `explain`, catalog `collection`, discovery `explain`, privacy `focus`.
- Each member carries its basis (SSS-INV-012); hardware rows with no record are `unknown`, never `ineligible` (SSS-INV-013); install commands and links are exposed operations only (SSS-INV-010); `role = primary` does not dictate hero treatment (§12).
- Honest level: **S0 structural**, and **S1 resolution** for the parts the golden test covers (determinism, eligibility, membership, fingerprint). S2 boundary tests are mostly not applicable because the site has no access tiers; the two that apply (observed is not promoted to declared; expression cannot rewrite participation) are enforced by the canon check and the surface golden test respectively.
- SES: colour, type, grid, dark theme, and the hero animation are expression (SES §1.4) and may change freely; headings, link targets, required content, operation identity, and reading order are semantic (§1.3) and come from the canon or the page template. The dark home board is a theme over the same semantic page; the build will assert identical member identity, order, and operation labels across both (SES `docs/13`, projection equivalence without pixel equality). Status changes are never colour-only (A11Y-006); every mark carries a swatch and text.
- SPS: each page carries a stable id, revision (the canon digest), reading order (sheet number), and a provenance note. SPS has no normative record shape; the shape is project-defined.

### Digital Presence Protocol (DPP 0.3.0)

- Presence, reach, authority, and influence stay separate (README claim discipline). The site claims presence and nothing else. Index, retrieval, and AI-citation states are `GRAY` unless a record says otherwise (DAP; CORE §3).
- The canon's `presence` section is the surface-level mirror of the ledger in `docs/DPP_IMPLEMENTATION.md`; each entry references the receipt record that supports it.
- Honest level: PRP and DAP receipts at **Tested** (records exist, timestamped, with evaluator); OIP, ASI and MPF at **Documented**.

### Narrative Evidence Method (NEM 0.1.0) and Authored Prose Protocol (APP 0.1.0)

- Order on every page: claim, evidence reference beside it, limits in the same block, provenance one click away (NEM §10, C3, C4). Negative results sit on the same sheet as the candidate table (X1). A story is an observation, not prevalence (N1, N2).
- Prose: no em dashes in body copy, no banned terms, status words defined once and held (V5), every trust-bearing claim states what would check it (V7, read by a person). Sentence-length is reported, not enforced.

### Recipient Contract Protocol (RCP 0.1.0)

- The project has no named recipient. Its derived status is `primitive` and the site says so in `site/recipients.json`. "Owners of sm_52 cards" is a segment, not a recipient (§3), so it is not declared as one.

### External State Protocol (ESP 0.3.0), Intent and Evidence Project Engine (IEPE 0.2.0)

- Pages deploy, search indexing, and any future PyPI release are external-state commitments: keys held by GitHub, Google, Bing, and PyPI. Receipts for deploys and route audits already live in `records/evidence.jsonl`; indexing stays `GRAY`. "Attention is evidence only of attention": a crawl, an index entry, or a star is never written up as adoption.
- Publishing the redesign is `deploy_or_publish`, which IEPE defaults to `not_allowed`; it waits for the named promotion authority in `bindings/PROJECT_BINDINGS.yaml` (`production.deploy` is held by the ACP decision). No agent publishes.

### Research Discipline Protocol (RDP 0.1.0), Research Publication Protocol (RPP 1.0.0), FCI practices

- Three predictions about the redesign are registered before it ships, each with a failure condition. They will be graded by a later record; a rising self-graded accuracy is a discipline, not evidence.
- Gates have demonstrated failures (`tests/test_site_canon.py`). Passing structural checks is reported as structural (RDP I4).
- `CITATION.cff` and `.zenodo.json` are added with no DOI, no grant, no publisher, and no review status inferred (RPP §13.2). RPP Gate 2 (kebab-case filenames) is not met by this repository's existing root files; that is recorded here as a known deviation, not fixed, because the names are referenced by tooling.

### Human–Computer Mutual Legibility (HCML 2.0.0)

- Design heuristics adopted on the sheets: represent intent, do not infer it (the form records what the submitter states, as a candidate); capability is not authority (copying a command is not running it); machine output enters as qualified state (every mark carries its rung); make loss visible (unknown, not observed, not permitted, and rejected are four marks, not one); optimize for correction (every sheet links to a correction path that names the sheet and record).
- Honest maturity: **M1** (provenance per cell) today; M2 when the consent receipt and report form ship with their authority fields; M3 needs a correction workflow with revocation, which does not exist.

### Declined or not applicable

- PDP: no decision on this site warrants a panel.
- EDP: no counterparty or engagement.
- NPS: no agent primer is published from this site.
- HCML M4+ and ICP Level 3+: require services the site does not run; not claimed.

## 3. Measured, not claimed

Lighthouse 12 against a local, uncompressed static server with simulated mobile throttling: home 96 / 100 / 100 / 100 (performance, accessibility, best practices, SEO), research sheet 98 / 100 / 100 / 100. The remaining performance points are the hero figure's largest-contentful-paint and the main-thread cost of the wireframe drawing, which now waits for the load event. Production serves compressed assets, so the numbers there are expected to be at least these; they have not been measured there.

## 4. What this does not establish

Everything above is **documented** and, where a gate exists, **tested** against fixtures written alongside the design. Nothing is **empirically validated**: no reader has been observed, no outcome measured, no external review held. The predictions in `records/predictions.jsonl` are the only forward claims, and they are conjectures until graded.

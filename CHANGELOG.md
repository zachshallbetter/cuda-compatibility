# Changelog

This file records notable changes to CUDA Compatibility. Entries describe source-project changes, not a promise that every listed operation works on every device.

The package metadata currently reports version `0.1.0`. That is a development snapshot: the repository has no version tags or GitHub Releases, and no Python package release has been published.

## [Unreleased]

### Added

- GPU inventory, compatibility profiles, audits, prerequisite checks, and the `cuda-legacy` launcher.
- An opt-in, process-local CUDA Runtime version facade and PyTorch operator adapter for selected CUDA 13 workloads on Linux `sm_52` devices.
- Selected native Maxwell kernels, bounded CPU fallback paths, and recorded correctness checks, including one narrow first-order training path.
- An evidence-based project site, legacy GPU catalog, user documentation, and automated site-discovery checks.

### Changed

- Project context generation now selects Git-tracked and non-ignored untracked sources so ignored local build outputs do not contaminate generated context.
- The Pages verification workflow generates its ignored context artifacts before running project checks.

### Known limits

- There is no tagged or published software release yet.
- The compatibility adapter is experimental and workload-specific; consult the [support matrix](site/docs/compatibility.html) for the exact verified operation boundaries.

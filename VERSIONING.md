# Versioning and releases

## Product version

The Python package version in `pyproject.toml` is the product version. `src/cuda_legacy_compat/__init__.py` exposes the same value as `__version__` for the CLI. Keep the two values identical; the automated test suite checks this.

The repository-root `VERSION` belongs to the Formal Project Bootstrap operating framework. It is not the CUDA Compatibility product version and must not be shown as the package release.

## Compatibility policy

The package is pre-1.0. Version numbers identify source and package snapshots; they do not certify CUDA, GPU, PyTorch, operator, or workload compatibility. The versioned support profiles and operation-by-operation evidence remain authoritative for those claims.

- Increment the patch component for a compatible bug fix or documentation correction that does not change supported behavior.
- Increment the minor component for a feature, new compatibility path, or material behavior change while the project remains pre-1.0. Pre-1.0 versions do not promise a stable API between minor releases.
- Reserve the major component for a stable public interface after 1.0, following the compatibility guarantees documented for that interface.

## Release artifacts and tags

A published release should include a source distribution and wheel, a `vX.Y.Z` Git tag matching the package version, a GitHub Release linked to the corresponding changelog entry, SHA-256 checksums, and license/provenance information. Do not bundle NVIDIA drivers, toolkit files, headers, or proprietary libraries.

Before publishing, run `make context`, `make check`, and `make test`; build and inspect the distribution; verify package metadata and the installed CLI version; review the compatibility matrix and release notes; then tag and publish the exact verified commit. A successful source build or a version query is not a release qualification.

## Current state

The package metadata is `0.1.0`. This is an unreleased development snapshot. The repository currently has no version tags, GitHub Releases, or published Python package. The [release status page](site/docs/releases.html) and [changelog](CHANGELOG.md) report this state.

# CUDA Compatibility launcher flow

The [projection](../../../.github/projections/launcher-flow/projection.json)
illustrates the [documented architecture](../../architecture.md). It shows the
registered operator routes from `cuda-legacy run`, including native kernels,
eligible CPU fallback, and the diagnostic for unsupported operations. The
animation focuses on each route in the same graph. It is an architecture
illustration and does not record a runtime trace or benchmark.

From the repository root, with [GitHub Next Projections 0.8.0](https://github.com/githubnext/projections/releases/tag/v0.8.0)
and Python with Pillow installed:

```sh
sh docs/diagrams/launcher-flow/render.sh
```

Review the local extractor before running it with `--trust`. Update its
source references with the architecture when operator routing changes.

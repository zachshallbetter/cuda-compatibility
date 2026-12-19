# Mixed-architecture fatbin fixture

Use a tiny source file to check how CUDA binary utilities report multiple
device-code formats inside one file. The positive fixture contains native
`sm_75` code and PTX compiled for `compute_90`. The control keeps the native
image and replaces the later-target PTX with `compute_75`.

Run on a Linux host with `nvcc`, `cuobjdump`, and a CUDA toolkit supporting
both targets. A GPU is unnecessary.

```sh
CUDA_BIN_DIR=/usr/local/cuda-12.4/bin bash experiments/fatbin-inventory/check.sh
```

Each run builds its own images, prints the tool versions and inventory, and
hashes the inspected mixed artifact before removing the temporary directory.
This is evidence of what the artifact contains. It does not show which image
a runtime will select, whether an image can be translated, or whether a
kernel executes correctly.

The case was inspired by [volta-forever #29](https://github.com/nbald/volta-forever/pull/29),
which reports a similar mix with `compute_120` PTX. This fixture uses `compute_90`
so it can be reproduced with the existing CUDA 12.4 toolchain. See NVIDIA's
[CUDA compiler manual](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-compiler-driver-nvcc/index.html)
and [CUDA binary utilities](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-binary-utilities/index.html).

Part of [artifact inventory #37](https://github.com/zachshallbetter/cuda-compatibility/issues/37)
and [evidence reporting #41](https://github.com/zachshallbetter/cuda-compatibility/issues/41).

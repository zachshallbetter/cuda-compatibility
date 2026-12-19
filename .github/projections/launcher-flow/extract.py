"""Render the launcher and operator routes documented by CUDA Compatibility."""

from projections import result

steps = [
    ("launcher", "command", "cuda-legacy run", "src/cuda_legacy_compat/launch.py"),
    ("dispatch", "dispatch", "PyTorch child process and adapter", "src/cuda_legacy_compat/compat/sitecustomize.py"),
    ("native", "GPU", "Native · sm_52 PTX on Maxwell", "src/cuda_legacy_compat/compat/compat_kernels.cu"),
    ("fallback", "CPU", "Fallback · bounded PyTorch CPU route", "src/cuda_legacy_compat/torch_adapter.py"),
    ("unsupported", "diagnostic", "Unsupported · explicit error", "src/cuda_legacy_compat/unrouted.py"),
]
routes = [
    ("launcher", "dispatch", "starts"),
    ("dispatch", "native", "supported GPU route"),
    ("dispatch", "fallback", "eligible CPU route"),
    ("dispatch", "unsupported", "no supported route"),
]
result(
    schema="dag/v0",
    entities=[
        {
            "id": key,
            "kind": kind,
            "label": label,
            "evidence": [{"kind": "file", "source": source}],
        }
        for key, kind, label, source in steps
    ],
    relationships=[
        {"id": f"{source}:{target}", "kind": kind, "from": source, "to": target}
        for source, target, kind in routes
    ],
)

"""CPU configuration, file limits, JSON and hashing helpers."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

def parse_auto_int(value: str, *, allow_zero: bool) -> str | int:
    raw = str(value).strip().lower()
    if raw == "auto":
        return raw
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(f"expected auto or integer, got {value!r}") from exc
    minimum = 0 if allow_zero else 1
    if parsed < minimum:
        raise ValueError(f"value must be >= {minimum}, got {parsed}")
    return parsed



def choose_cpu_config(
    cpu_threads: str | int,
    num_workers: str | int,
) -> dict[str, Any]:
    detected = int(os.cpu_count() or 1)
    try:
        load1 = float(os.getloadavg()[0])
    except (AttributeError, OSError):
        load1 = 0.0
    ratio = load1 / detected
    if ratio < 0.25:
        auto_threads, auto_workers = min(detected, 96), min(24, max(0, detected // 8))
    elif ratio < 0.50:
        auto_threads, auto_workers = min(detected, 64), min(16, max(0, detected // 12))
    elif ratio < 0.75:
        auto_threads, auto_workers = min(detected, 32), min(8, max(0, detected // 24))
    else:
        auto_threads, auto_workers = min(detected, 16), min(4, max(0, detected // 48))
    parsed_threads = parse_auto_int(cpu_threads, allow_zero=False)
    parsed_workers = parse_auto_int(num_workers, allow_zero=True)
    selected_threads = auto_threads if parsed_threads == "auto" else int(parsed_threads)
    selected_workers = auto_workers if parsed_workers == "auto" else int(parsed_workers)
    selected_threads = min(detected, selected_threads)
    return {
        "detected_logical_cpus": detected,
        "load_1minute": load1,
        "load_ratio": ratio,
        "requested_cpu_threads": str(cpu_threads),
        "requested_num_workers": str(num_workers),
        "auto_cpu_threads": auto_threads,
        "auto_num_workers": auto_workers,
        "selected_cpu_threads": selected_threads,
        "selected_num_workers": max(0, selected_workers),
    }



def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return json_ready(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value



def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(value), indent=2, ensure_ascii=False) + "\n")



def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def raise_nofile_soft_limit(target: int = 65536) -> dict[str, Any]:
    """Raise RLIMIT_NOFILE within the existing hard limit for DataLoader IPC."""
    if int(target) <= 0:
        raise ValueError("nofile target must be positive")
    try:
        import resource

        soft_before, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = int(target)
        if hard != resource.RLIM_INFINITY:
            desired = min(desired, int(hard))
        if int(soft_before) < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
        soft_after, hard_after = resource.getrlimit(resource.RLIMIT_NOFILE)
        return {
            "supported": True,
            "requested_soft_limit": int(target),
            "soft_limit_before": int(soft_before),
            "soft_limit_after": int(soft_after),
            "hard_limit": int(hard_after),
            "raised": int(soft_after) > int(soft_before),
        }
    except (ImportError, OSError, ValueError) as exc:
        return {
            "supported": False,
            "requested_soft_limit": int(target),
            "error": repr(exc),
        }


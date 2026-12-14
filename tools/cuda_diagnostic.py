"""Read-only Linux driver inspection for GPU startup failures."""

import os
import platform
import re
import subprocess
from pathlib import Path


def driver_libraries(maps):
    paths = set()
    for line in maps.splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) < 6:
            continue
        path = columns[5]
        if re.search(r"/libcuda\.so(?:\.[0-9.]+)?(?: \(deleted\))?$", path):
            paths.add(path)
    return sorted(paths)


def inspect():
    print("--- GPU diagnostics (no system changes) ---")
    for name in ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"]:
        print(name, repr(os.environ.get(name)))
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv"],
            capture_output=True,
            text=True,
            timeout=12,
            errors="replace",
        )
        print("nvidia-smi", result.returncode, (result.stdout + result.stderr).strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("nvidia-smi unavailable:", exc)
    if platform.system() != "Linux":
        return
    try:
        version = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
        print("Loaded kernel driver:", version)
    except (OSError, IndexError):
        print("Kernel version unavailable in this environment.")
    try:
        libs = driver_libraries(Path("/proc/self/maps").read_text(errors="replace"))
        print("Loaded libcuda:", libs or "not mapped")
    except OSError:
        print("Cannot read process library mappings.")
    compat = [
        p
        for p in os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if Path(p).name in {"compat", "stubs"}
    ]
    print("compat/stubs paths in LD_LIBRARY_PATH:", compat or "none")
    print("If CUDA reports 804, compare the loaded libcuda with the kernel driver.")
    print(
        "If NVML reports a driver/library mismatch, ask the host admin to check the driver stack."
    )

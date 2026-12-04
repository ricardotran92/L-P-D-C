"""Hardware/software description of the machine that produced a run."""

from __future__ import annotations

import json
import platform
import re
import subprocess
from importlib import metadata
from pathlib import Path

import psutil
import torch

PACKAGES = ("torch", "numpy", "scipy", "tensorflow", "tf_keras", "sionna-no-rt", "scikit-learn")


def _cpu_model() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text()
        match = re.search(r"model name\s*:\s*(.+)", text)
        if match:
            return re.sub(r"\(R\)|\(TM\)", "", match.group(1)).strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _cpu_max_mhz() -> int | None:
    """Rated maximum (turbo) clock: lscpu on Linux, psutil elsewhere."""
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        match = re.search(r"CPU max MHz:\s*([\d.]+)", out)
        if match:
            return round(float(match.group(1)))
    except (OSError, subprocess.SubprocessError):
        pass
    freq = psutil.cpu_freq()
    return round(freq.max) if freq and freq.max else None


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def collect() -> dict:
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"name": p.name, "memory_gb": round(p.total_memory / 2**30, 1)})
    driver = None
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10).stdout.split("\n")[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "os_pretty": _os_pretty(),
        "python": platform.python_version(),
        "cpu_model": _cpu_model(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_threads": psutil.cpu_count(logical=True),
        "cpu_max_mhz": _cpu_max_mhz(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpus": gpus,
        "nvidia_driver": driver or None,
        "cuda_runtime_torch": torch.version.cuda,
        "packages": {p: _version(p) for p in PACKAGES},
    }


def _os_pretty() -> str:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip('"')
    except OSError:
        pass
    return f"{platform.system()} {platform.release()}"


def write(path: Path) -> dict:
    info = collect()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2))
    return info

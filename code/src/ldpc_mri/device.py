"""Torch device selection: run on a GPU when one is visible, else on the CPU."""

from __future__ import annotations

import torch


def resolve_device(spec: str = "auto") -> torch.device:
    """``auto`` -> first CUDA device if available, otherwise CPU.

    Use ``CUDA_VISIBLE_DEVICES`` to pin a process to a particular GPU.
    """
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device '{spec}' requested but CUDA is not available")
    return device

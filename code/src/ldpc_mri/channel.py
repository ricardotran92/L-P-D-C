"""BPSK over real AWGN, channel LLRs, and analytic reference curves.

Energy normalisation: symbols have Es = 1 and Es = R * Eb, so for a code of
rate R the noise standard deviation per real dimension is
``sigma = sqrt(1 / (2 R Eb/N0))``.  Comparing schemes at equal Eb/N0 therefore
charges the LDPC scheme for its redundancy in energy, while its extra channel
uses (bandwidth expansion 1/R) are reported separately.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import erfc


def noise_std(ebn0_db: float, rate: float) -> float:
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    return math.sqrt(1.0 / (2.0 * rate * ebn0))


def bpsk(bits: torch.Tensor) -> torch.Tensor:
    """Map bit 0 -> +1 and bit 1 -> -1."""
    return 1.0 - 2.0 * bits.to(torch.float32)


def awgn(x: torch.Tensor, sigma: float, generator: torch.Generator) -> torch.Tensor:
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return x + sigma * noise


def bpsk_llr(y: torch.Tensor, sigma: float) -> torch.Tensor:
    """L = log P(b=0|y)/P(b=1|y) = 2y / sigma^2 (positive favours bit 0)."""
    return 2.0 * y / sigma**2


def uncoded_bpsk_ber(ebn0_db: np.ndarray | float) -> np.ndarray:
    """Pb = Q(sqrt(2 Eb/N0)) = 0.5 erfc(sqrt(Eb/N0))."""
    ebn0 = 10.0 ** (np.asarray(ebn0_db, dtype=float) / 10.0)
    return 0.5 * erfc(np.sqrt(ebn0))


def biawgn_capacity(sigma: float, order: int = 80) -> float:
    """Capacity (bit/channel use) of binary-input AWGN via Gauss-Hermite quadrature.

    C = 1 - E[log2(1 + exp(-2Y/sigma^2))],  Y ~ N(+1, sigma^2).
    """
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    y = 1.0 + math.sqrt(2.0) * sigma * nodes
    return 1.0 - float(np.sum(weights * np.logaddexp(0.0, -2.0 * y / sigma**2)) /
                       (math.sqrt(math.pi) * math.log(2.0)))


def biawgn_shannon_limit_db(rate: float) -> float:
    """Smallest Eb/N0 (dB) at which reliable BPSK transmission at ``rate`` is possible."""
    return brentq(lambda db: biawgn_capacity(noise_std(db, rate)) - rate, -3.0, 10.0, xtol=1e-6)

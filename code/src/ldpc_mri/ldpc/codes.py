"""Uniform interface over the transmission schemes compared in the study.

Every scheme maps ``(B, k)`` information bits to ``(B, n)`` coded bits and
decodes ``(B, n)`` channel LLRs (positive = bit 0) back to ``(B, k)`` bits:

* ``uncoded``    - identity, hard decision (k = n)
* ``ldpc``       - Gallager code + in-house BP decoder (spa | nms)
* ``sionna_bp``  - same Gallager code, Sionna ``LDPCBPDecoder`` (cross-check)
* ``sionna_5g``  - 5G NR LDPC with rate matching, Sionna ``LDPC5GEncoder/Decoder``

Sionna is imported lazily so that it stays an optional dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import scipy.sparse as sp
import torch

from ..config import Config
from .bp_decoder import BPDecoder
from .construction import LinearBlockCode


def _sionna_device(device: torch.device) -> str:
    """Sionna validates device strings and needs an explicit CUDA index."""
    if device.type == "cuda":
        return f"cuda:{device.index if device.index is not None else torch.cuda.current_device()}"
    return str(device)


@dataclass
class DecodeResult:
    info_bits: torch.Tensor              # (B, k) uint8
    iterations: torch.Tensor | None      # (B,) int32; None if not tracked
    converged: torch.Tensor | None       # (B,) bool;  None if not tracked


class ChannelCode:
    name: str
    k: int
    n: int

    @property
    def rate(self) -> float:
        return self.k / self.n

    def encode(self, u: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, llr: torch.Tensor, max_iter: int) -> DecodeResult:
        raise NotImplementedError


class Uncoded(ChannelCode):
    def __init__(self, block_len: int):
        self.name, self.k, self.n = "uncoded", block_len, block_len

    def encode(self, u):
        return u

    def decode(self, llr, max_iter):
        return DecodeResult((llr < 0).to(torch.uint8), None, None)


class _GallagerEncoder(ChannelCode):
    """Systematic GF(2) encoder of a ``LinearBlockCode``, as a dense matmul."""

    def __init__(self, code: LinearBlockCode, device: torch.device):
        self.code, self.k, self.n, self.device = code, code.k, code.n, device
        self._A_t = torch.as_tensor(code.A.T, dtype=torch.float32, device=device)
        self._info = torch.as_tensor(code.info_idx, device=device)
        self._parity = torch.as_tensor(code.parity_idx, device=device)

    def encode(self, u):
        c = torch.empty(u.shape[0], self.n, dtype=torch.uint8, device=self.device)
        c[:, self._info] = u
        # Sums are < 2^24, so float32 matmul is exact before the mod-2.
        c[:, self._parity] = (u.to(torch.float32) @ self._A_t).remainder(2).to(torch.uint8)
        return c


class GallagerBP(_GallagerEncoder):
    def __init__(self, code: LinearBlockCode, algorithm: str, cfg: Config, device: torch.device):
        super().__init__(code, device)
        self.name = f"ldpc-{algorithm}"
        self._decoder = BPDecoder(code.H, algorithm=algorithm, nms_alpha=cfg.decoder.nms_alpha,
                                  llr_clip=cfg.decoder.llr_clip, device=device)

    def decode(self, llr, max_iter):
        out = self._decoder.decode(llr, max_iter)
        return DecodeResult(out.codeword[:, self._info], out.iterations, out.converged)


class SionnaBP(_GallagerEncoder):
    """Sionna's generic flooding BP (boxplus-phi = SPA) on the same parity-check matrix."""

    def __init__(self, code: LinearBlockCode, cfg: Config, device: torch.device):
        super().__init__(code, device)
        from sionna.phy.fec.ldpc import LDPCBPDecoder

        self.name = "sionna-bp"
        self._decoder = LDPCBPDecoder(sp.csr_matrix(code.H), cn_update="boxplus-phi",
                                      hard_out=True, num_iter=cfg.decoder.max_iter,
                                      llr_max=cfg.decoder.llr_clip, device=_sionna_device(device))

    def decode(self, llr, max_iter):
        # Sionna expects logits log P(1)/P(0), i.e. the negative of our LLR.
        c_hat = self._decoder(-llr.to(self.device), num_iter=max_iter)
        return DecodeResult(c_hat[:, self._info].to(torch.uint8), None, None)


class Sionna5G(ChannelCode):
    """3GPP 5G NR LDPC (base graph chosen by Sionna) with rate matching."""

    def __init__(self, cfg: Config, device: torch.device):
        from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

        self.name, self.k, self.n, self.device = "sionna-5g", cfg.sionna_5g.k, cfg.sionna_5g.n, device
        self._encoder = LDPC5GEncoder(self.k, self.n, device=_sionna_device(device))
        self._decoder = LDPC5GDecoder(self._encoder, cn_update="boxplus-phi", hard_out=True,
                                      return_infobits=True, num_iter=cfg.decoder.max_iter,
                                      llr_max=cfg.decoder.llr_clip, device=_sionna_device(device))

    def encode(self, u):
        return self._encoder(u.to(torch.float32)).to(torch.uint8)

    def decode(self, llr, max_iter):
        u_hat = self._decoder(-llr.to(self.device), num_iter=max_iter)
        return DecodeResult(u_hat.to(torch.uint8), None, None)


def build_scheme(scheme: str, algorithm: str | None, gallager: LinearBlockCode,
                 cfg: Config, device: torch.device) -> ChannelCode:
    if scheme == "uncoded":
        return Uncoded(gallager.n)
    if scheme == "ldpc":
        return GallagerBP(gallager, algorithm or "spa", cfg, device)
    if scheme == "sionna_bp":
        return SionnaBP(gallager, cfg, device)
    if scheme == "sionna_5g":
        return Sionna5G(cfg, device)
    raise ValueError(f"unknown scheme '{scheme}'")


def sionna_available() -> bool:
    try:
        import sionna.phy.fec.ldpc  # noqa: F401
    except ImportError:
        return False
    return True

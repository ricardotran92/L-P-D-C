r"""Flooding belief-propagation decoder in the log (LLR) domain, in PyTorch.

Notation follows the lecture (Sklar, Sec. 8.2.6-8.2.7):

* channel LLR      :math:`L_n = \log P(v_n=0|y_n)/P(v_n=1|y_n) = 2y_n/\sigma^2`
* bit -> check     :math:`q_{m,n}` = belief of bit ``n`` sent to check ``m``
* check -> bit     :math:`r_{m,n}` = what check ``m`` says about bit ``n``
* posterior belief :math:`\Lambda_n = L_n + \sum_{m \in M(n)} r_{m,n}`

Check-node rules
  ``spa`` (sum-product, exact):
      :math:`r_{m,n} = \prod_{n'} \mathrm{sgn}(q_{m,n'}) \cdot \phi(\sum_{n'} \phi(|q_{m,n'}|))`,
      :math:`\phi(x) = -\log\tanh(x/2)`  (``n' \in N(m) \setminus n``)
  ``nms`` (normalized min-sum, Chen & Fossorier):
      :math:`r_{m,n} = \alpha \prod_{n'} \mathrm{sgn}(q_{m,n'}) \min_{n'} |q_{m,n'}|`

Bit-node rule: :math:`q_{m,n} = \Lambda_n - r_{m,n}` (extrinsic).
Decoding stops per codeword as soon as the hard decision satisfies all parity
checks (syndrome = 0) or after ``max_iter`` iterations; converged codewords
are removed from the active batch, so high-SNR blocks cost almost nothing.

Edges are stored in padded node-major index tables (pad edge = index ``E``),
so the decoder also accepts irregular parity-check matrices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

_PAD_MSG = 1.0e4    # neutral bit->check message for padded slots: sign +, phi(.) = 0
_EPS = 1.0e-7       # keeps phi() finite


@dataclass
class BPOutput:
    codeword: torch.Tensor     # (B, n) uint8 hard decisions
    iterations: torch.Tensor   # (B,) int32, iterations actually run
    converged: torch.Tensor    # (B,) bool, syndrome satisfied


def _padded_groups(owner: np.ndarray, count: int, pad: int) -> np.ndarray:
    """Group edge ids by owner node -> (count, max_degree) table padded with ``pad``."""
    order = np.argsort(owner, kind="stable")
    degree = np.bincount(owner, minlength=count)
    start = np.concatenate(([0], np.cumsum(degree)[:-1]))
    slot = np.arange(owner.size) - start[owner[order]]
    table = np.full((count, degree.max()), pad, dtype=np.int64)
    table[owner[order], slot] = order
    return table


def _phi(x: torch.Tensor) -> torch.Tensor:
    """phi(x) = -log(tanh(x/2)); phi is its own inverse on x > 0."""
    return -torch.log(torch.tanh(x.clamp_min(_EPS) / 2))


class BPDecoder:
    def __init__(self, H: np.ndarray, algorithm: str = "spa", nms_alpha: float = 0.8,
                 llr_clip: float = 20.0, device: torch.device | str = "cpu"):
        if algorithm not in ("spa", "nms"):
            raise ValueError(f"unknown check-node rule '{algorithm}'")
        self.algorithm = algorithm
        self.nms_alpha = float(nms_alpha)
        self.llr_clip = float(llr_clip)
        self.device = torch.device(device)

        m, n = H.shape
        chk, var = np.nonzero(H)                     # one entry per Tanner-graph edge
        E = chk.size
        self.m, self.n, self.num_edges = m, n, E
        chk_edges = _padded_groups(chk, m, pad=E)    # (m, dc_max) edge ids per check
        var_edges = _padded_groups(var, n, pad=E)    # (n, dv_max) edge ids per bit
        # Position of every edge inside the flattened check table (to read r_{m,n} back).
        flat = chk_edges.ravel()
        edge_pos = np.empty(E, dtype=np.int64)
        edge_pos[flat[flat < E]] = np.flatnonzero(flat < E)
        # Bit index per check slot (pad -> virtual bit n that is always 0), for syndromes.
        chk_vars = np.append(var, n)[chk_edges]

        to = lambda a: torch.as_tensor(a, device=self.device)  # noqa: E731
        self._edge_var = to(var)
        self._chk_edges = to(chk_edges)
        self._var_edges = to(var_edges)
        self._edge_pos = to(edge_pos)
        self._chk_vars = to(chk_vars)

    # ------------------------------------------------------------------ #
    def _check_update(self, q: torch.Tensor) -> torch.Tensor:
        """q: (B, E+1) bit->check messages -> r: (B, E+1) check->bit messages."""
        qc = q[:, self._chk_edges]                               # (B, m, d)
        sign = torch.where(qc < 0, -1.0, 1.0)
        ext_sign = sign.prod(dim=-1, keepdim=True) * sign        # product over n' != n
        mag = qc.abs()
        if self.algorithm == "spa":
            phi = _phi(mag)
            ext_mag = _phi(phi.sum(dim=-1, keepdim=True) - phi)
        else:
            min1, arg1 = mag.min(dim=-1, keepdim=True)
            min2 = mag.scatter(-1, arg1, float("inf")).min(dim=-1, keepdim=True).values
            slot = torch.arange(mag.shape[-1], device=mag.device)
            ext_mag = self.nms_alpha * torch.where(slot == arg1, min2, min1)
        r_tab = (ext_sign * ext_mag).clamp(-self.llr_clip, self.llr_clip)
        r = r_tab.flatten(1)[:, self._edge_pos]                  # (B, E)
        return torch.cat([r, torch.zeros_like(r[:, :1])], dim=1)  # pad edge carries 0

    def _syndrome_ok(self, bits: torch.Tensor) -> torch.Tensor:
        ext = torch.cat([bits, torch.zeros_like(bits[:, :1])], dim=1)
        return (ext[:, self._chk_vars].sum(dim=-1) % 2 == 0).all(dim=-1)

    @torch.no_grad()
    def decode(self, llr: torch.Tensor, max_iter: int) -> BPOutput:
        """Decode channel LLRs ``(B, n)`` (positive = bit 0 more likely)."""
        llr = llr.to(self.device, torch.float32).clamp(-self.llr_clip, self.llr_clip)
        B = llr.shape[0]
        out_bits = torch.zeros(B, self.n, dtype=torch.uint8, device=self.device)
        out_iter = torch.full((B,), max_iter, dtype=torch.int32, device=self.device)
        out_conv = torch.zeros(B, dtype=torch.bool, device=self.device)

        active = torch.arange(B, device=self.device)
        ch = llr
        belief = llr                                   # Lambda_n before any message passing
        pad = torch.full((B, 1), _PAD_MSG, device=self.device)
        q = torch.cat([llr[:, self._edge_var], pad], dim=1)   # q_{m,n} initialised with L_n

        for it in range(max_iter + 1):
            hard = (belief < 0).to(torch.uint8)
            ok = self._syndrome_ok(hard)
            done = ok if it < max_iter else torch.ones_like(ok)
            if done.any():
                idx = active[done]
                out_bits[idx] = hard[done]
                out_iter[idx] = it
                out_conv[idx] = ok[done]
                keep = ~done
                active, ch, q = active[keep], ch[keep], q[keep]
            if active.numel() == 0:
                break
            # One flooding iteration: checks then bits.
            r = self._check_update(q)
            belief = ch + r[:, self._var_edges].sum(dim=-1)          # posterior LLR
            q = torch.cat([belief[:, self._edge_var] - r[:, :-1],
                           torch.full_like(q[:, :1], _PAD_MSG)], dim=1)
        return BPOutput(codeword=out_bits, iterations=out_iter, converged=out_conv)

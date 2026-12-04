"""Parity-check matrix construction and systematic GF(2) encoding.

The code family is Gallager's (dv, dc)-regular ensemble [Gallager 1962]:
``H`` is a stack of ``dv`` bands; band 0 has ``dc`` consecutive ones per row
and every further band is a random column permutation of band 0.  Following
MacKay [1999], the permutations are repaired until the Tanner graph has no
4-cycles (girth >= 6), because short cycles break the independence assumption
behind belief propagation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import CodeConfig


@dataclass(frozen=True)
class LinearBlockCode:
    """Binary linear block code with a systematic encoder derived from ``H``.

    ``info_idx`` are the codeword positions that carry information bits and
    ``parity_idx`` the remaining positions, with ``c[parity_idx] = A @ u (mod 2)``.
    """

    H: np.ndarray            # (m, n) uint8 parity-check matrix
    info_idx: np.ndarray     # (k,) int64
    parity_idx: np.ndarray   # (n - k,) int64
    A: np.ndarray            # (n - k, k) uint8 parity generator

    @property
    def n(self) -> int:
        return self.H.shape[1]

    @property
    def k(self) -> int:
        return self.info_idx.size

    @property
    def rate(self) -> float:
        return self.k / self.n

    def encode(self, u: np.ndarray) -> np.ndarray:
        """Encode ``(..., k)`` information bits into ``(..., n)`` codewords."""
        u = np.asarray(u, dtype=np.uint8)
        c = np.zeros(u.shape[:-1] + (self.n,), dtype=np.uint8)
        c[..., self.info_idx] = u
        c[..., self.parity_idx] = (u.astype(np.int64) @ self.A.T.astype(np.int64)) % 2
        return c

    def syndrome(self, c: np.ndarray) -> np.ndarray:
        return (np.asarray(c, dtype=np.int64) @ self.H.T.astype(np.int64)) % 2


# --------------------------------------------------------------------------- #
# Gallager construction with 4-cycle removal
# --------------------------------------------------------------------------- #
def _duplicate_key_columns(rows_a: np.ndarray, rows_b: np.ndarray, n_rows: int) -> np.ndarray:
    """Columns that close a 4-cycle between two bands.

    Two columns j1 != j2 form a 4-cycle across bands a and b iff they hit the
    same row in band a *and* the same row in band b, i.e. their key
    (rows_a[j], rows_b[j]) collides.  Returns every colliding column except
    the first occurrence of each key.
    """
    key = rows_a.astype(np.int64) * n_rows + rows_b
    order = np.argsort(key, kind="stable")
    dup = key[order][1:] == key[order][:-1]
    return order[1:][dup]


def gallager_parity_check(cfg: CodeConfig, max_repair_steps: int = 100_000) -> np.ndarray:
    n, dv, dc = cfg.n, cfg.dv, cfg.dc
    if n % dc:
        raise ValueError(f"n={n} must be a multiple of dc={dc}")
    rng = np.random.default_rng(cfg.seed)
    rows_per_band = n // dc
    base_rows = np.arange(n) // dc            # band 0: row index of every column

    bands = [base_rows]
    for _ in range(1, dv):
        rows_b = base_rows[rng.permutation(n)]
        if cfg.remove_4cycles:
            for _step in range(max_repair_steps):
                bad = np.unique(np.concatenate(
                    [_duplicate_key_columns(rows_a, rows_b, rows_per_band) for rows_a in bands]))
                if bad.size == 0:
                    break
                # Swapping row assignments of two columns keeps every row weight = dc
                # (sequential swaps: vectorised assignment would drop duplicates).
                for j, p in zip(bad, rng.integers(0, n, size=bad.size)):
                    rows_b[j], rows_b[p] = rows_b[p], rows_b[j]
            else:
                raise RuntimeError("4-cycle removal did not converge; increase n")
        bands.append(rows_b)

    H = np.zeros((dv * rows_per_band, n), dtype=np.uint8)
    cols = np.arange(n)
    for b, rows in enumerate(bands):
        H[b * rows_per_band + rows, cols] = 1
    return H


def has_4cycle(H: np.ndarray) -> bool:
    """True if two rows of ``H`` share more than one column."""
    overlap = H.astype(np.int32) @ H.T.astype(np.int32)
    np.fill_diagonal(overlap, 0)
    return bool((overlap > 1).any())


# --------------------------------------------------------------------------- #
# Systematic encoder via Gauss-Jordan elimination over GF(2)
# --------------------------------------------------------------------------- #
def systematic_encoder(H: np.ndarray) -> LinearBlockCode:
    """Reduce ``H`` to ``[.. I ..]`` form; pivot columns become parity bits.

    Redundant (linearly dependent) checks are dropped, so ``k = n - rank(H)``.
    """
    Hr = np.asarray(H, dtype=bool).copy()
    m, n = Hr.shape
    pivots: list[int] = []
    row = 0
    for col in range(n):
        if row == m:
            break
        candidates = np.flatnonzero(Hr[row:, col])
        if candidates.size == 0:
            continue
        pivot = row + candidates[0]
        if pivot != row:
            Hr[[row, pivot]] = Hr[[pivot, row]]
        others = np.flatnonzero(Hr[:, col])
        others = others[others != row]
        Hr[others] ^= Hr[row]
        pivots.append(col)
        row += 1

    parity_idx = np.asarray(pivots, dtype=np.int64)
    info_idx = np.setdiff1d(np.arange(n), parity_idx)
    # Reduced rows: c[parity_idx[i]] + sum_j Hr[i, info_j] u_j = 0  ->  p = A u.
    A = Hr[:row][:, info_idx].astype(np.uint8)
    return LinearBlockCode(H=np.asarray(H, dtype=np.uint8), info_idx=info_idx,
                           parity_idx=parity_idx, A=A)


def build_gallager_code(cfg: CodeConfig, cache_dir: Path | None = None) -> LinearBlockCode:
    """Construct (or load from cache) the Gallager code described by ``cfg``."""
    cache = None
    if cache_dir is not None:
        tag = f"gallager_n{cfg.n}_dv{cfg.dv}_dc{cfg.dc}_s{cfg.seed}_g{int(cfg.remove_4cycles)}"
        cache = Path(cache_dir) / f"{tag}.npz"
        if cache.exists():
            d = np.load(cache)
            return LinearBlockCode(H=d["H"], info_idx=d["info_idx"],
                                   parity_idx=d["parity_idx"], A=d["A"])
    code = systematic_encoder(gallager_parity_check(cfg))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, H=code.H, info_idx=code.info_idx,
                            parity_idx=code.parity_idx, A=code.A)
    return code

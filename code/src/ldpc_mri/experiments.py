"""Expansion of configured scenarios into concrete transmission conditions."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

from .config import Config

CLEAN = "clean"   # ideal (error-free) link: original bytes go straight to the classifier


@dataclass(frozen=True)
class Condition:
    scheme: str               # uncoded | ldpc | sionna_bp | sionna_5g
    algorithm: str | None     # spa | nms for scheme == ldpc
    max_iter: int             # 0 for uncoded
    ebn0_db: float

    @property
    def name(self) -> str:
        tag = self.scheme if self.algorithm is None else f"{self.scheme}-{self.algorithm}"
        if self.scheme != "uncoded":
            tag += f"-I{self.max_iter}"
        return f"{tag}_{self.ebn0_db:+06.2f}dB"


def conditions_for(cfg: Config, combo: str) -> list[Condition]:
    """Unique conditions of every scenario that applies to ``combo``."""
    seen: dict[str, Condition] = {}
    for sc in cfg.images.scenarios:
        if sc.combos is not None and combo not in sc.combos:
            continue
        budgets = sc.max_iter or ([0] if sc.scheme == "uncoded" else [cfg.decoder.max_iter])
        for it in budgets:
            for db in sc.ebn0_db:
                c = Condition(sc.scheme, sc.algorithm, int(it), float(db))
                seen.setdefault(c.name, c)
    return sorted(seen.values(), key=lambda c: (c.scheme, c.algorithm or "", c.max_iter, c.ebn0_db))


def derive_seed(*parts: object) -> int:
    """Deterministic 31-bit seed from arbitrary labels (stable across runs and machines)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF

"""Experiment configuration: YAML file -> typed dataclasses.

All relative paths in a config are resolved against the ``code/`` directory
(the parent of ``configs/``), so the same YAML works on every machine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CodeConfig:
    """Gallager (dv, dc)-regular LDPC ensemble used by the in-house decoder."""

    n: int
    dv: int
    dc: int
    seed: int
    remove_4cycles: bool = True


@dataclass(frozen=True)
class DecoderConfig:
    max_iter: int = 50
    nms_alpha: float = 0.8          # normalisation factor of normalized min-sum
    llr_clip: float = 20.0          # clip for channel and check-to-bit messages
    batch_size: int = 4096          # codewords decoded in parallel


@dataclass(frozen=True)
class Sionna5GConfig:
    """5G NR LDPC reference code (Sionna LDPC5GEncoder/Decoder)."""

    k: int
    n: int


@dataclass(frozen=True)
class LinkConfig:
    """Experiment E1: link-level BER/BLER with random information bits."""

    ebn0_db: list[float]
    algorithms: list[str]
    iter_budgets: list[int]
    max_blocks: int
    min_block_errors: int
    sionna: bool = True


@dataclass(frozen=True)
class Combo:
    """One preprocessing + classifier combination (fixed checkpoint)."""

    name: str
    label: str
    data_dir: Path
    checkpoint: Path
    reported_accuracy: float | None = None   # published clean-set figures, for comparison
    reported_macro_f1: float | None = None
    short_label: str = ""                    # compact name for narrow tables

    def __post_init__(self) -> None:
        if not self.short_label:
            object.__setattr__(self, "short_label", self.label)


@dataclass(frozen=True)
class Scenario:
    """A family of transmission conditions (one scheme, a grid of Eb/N0)."""

    name: str
    scheme: str                       # uncoded | ldpc | sionna_bp | sionna_5g
    ebn0_db: list[float]
    algorithm: str | None = None      # spa | nms (scheme == ldpc)
    max_iter: list[int] = field(default_factory=list)
    combos: list[str] | None = None   # restrict to these combos (None = all)


@dataclass(frozen=True)
class ClassifierConfig:
    image_size: int = 380
    batch_size: int = 32
    device: str = "cpu"               # TF device; TF 2.20 has no sm_120 kernels


@dataclass(frozen=True)
class ImagesConfig:
    classes: list[str]
    combos: list[Combo]
    scenarios: list[Scenario]
    max_images_per_class: int | None = None
    images_per_chunk: int = 64        # images transmitted together (bounds memory)


@dataclass(frozen=True)
class ReportConfig:
    # A scheme "preserves" the diagnosis when macro-F1 >= clean macro-F1 - f1_tolerance.
    f1_tolerance: float = 0.005


@dataclass(frozen=True)
class Config:
    name: str
    root: Path                        # the code/ directory
    output_dir: Path
    report_dir: Path
    seed: int
    device: str
    code: CodeConfig
    decoder: DecoderConfig
    sionna_5g: Sionna5GConfig
    link: LinkConfig
    images: ImagesConfig
    classifier: ClassifierConfig
    report: ReportConfig

    def combo(self, name: str) -> Combo:
        for c in self.images.combos:
            if c.name == name:
                return c
        raise KeyError(f"unknown combo '{name}'")


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _db_grid(spec: Any) -> list[float]:
    """Accept either an explicit list or {start, stop, step} (stop inclusive)."""
    if isinstance(spec, dict):
        start, stop, step = float(spec["start"]), float(spec["stop"]), float(spec["step"])
        count = int(round((stop - start) / step)) + 1
        return [round(start + i * step, 4) for i in range(count)]
    return [float(x) for x in _as_list(spec)]


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.parent.parent

    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (root / q).resolve()

    images = raw["images"]
    combos = [
        Combo(name=c["name"], label=c["label"], data_dir=resolve(c["data_dir"]),
              checkpoint=resolve(c["checkpoint"]),
              reported_accuracy=c.get("reported_accuracy"),
              reported_macro_f1=c.get("reported_macro_f1"),
              short_label=c.get("short_label", ""))
        for c in images["combos"]
    ]
    scenarios = [
        Scenario(name=s["name"], scheme=s["scheme"], ebn0_db=_db_grid(s["ebn0_db"]),
                 algorithm=s.get("algorithm"),
                 max_iter=[int(i) for i in _as_list(s.get("max_iter"))],
                 combos=s.get("combos"))
        for s in images["scenarios"]
    ]
    link = raw["link"]
    return Config(
        name=raw["name"],
        root=root,
        output_dir=resolve(raw["output_dir"]),
        report_dir=resolve(raw.get("report_dir", "../report")),
        seed=int(raw["seed"]),
        device=str(raw.get("device", "auto")),
        code=CodeConfig(**raw["code"]),
        decoder=DecoderConfig(**raw.get("decoder", {})),
        sionna_5g=Sionna5GConfig(**raw["sionna_5g"]),
        link=LinkConfig(ebn0_db=_db_grid(link["ebn0_db"]), algorithms=link["algorithms"],
                        iter_budgets=[int(i) for i in link["iter_budgets"]],
                        max_blocks=int(link["max_blocks"]),
                        min_block_errors=int(link["min_block_errors"]),
                        sionna=bool(link.get("sionna", True))),
        images=ImagesConfig(classes=list(images["classes"]), combos=combos,
                            scenarios=scenarios,
                            max_images_per_class=images.get("max_images_per_class"),
                            images_per_chunk=int(images.get("images_per_chunk", 64))),
        classifier=ClassifierConfig(**raw.get("classifier", {})),
        report=ReportConfig(**raw.get("report", {})),
    )

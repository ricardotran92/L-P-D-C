"""Experiment stages. Each stage writes its own files and skips finished work,
so an interrupted run can simply be restarted.

outputs/<run>/
  cache/                         parity-check matrix and encoder
  link/link_curves.csv           E1: BER/BLER vs Eb/N0 with random bits
  received/<combo>/<cond>.npz    received JPEG payloads
  transmit/<combo>/<cond>.csv    per-image link statistics
  predict/<combo>/<cond>.csv     per-image predictions (incl. 'clean')
  summary.csv                    one row per (combo, condition)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Combo, Config
from .data import list_images
from .experiments import CLEAN, Condition, conditions_for, derive_seed
from .ldpc.codes import ChannelCode, build_scheme, sionna_available
from .ldpc.construction import LinearBlockCode, build_gallager_code
from .metrics import task_metrics
from .transport import load_payloads, save_payloads, transmit_payloads

log = logging.getLogger("ldpc_mri")


def gallager_code(cfg: Config) -> LinearBlockCode:
    return build_gallager_code(cfg.code, cache_dir=cfg.output_dir / "cache")


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write via a temp file so a half-written CSV never marks work as done."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# E1 - link level
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _simulate_point(scheme: ChannelCode, ebn0_db: float, max_iter: int, cfg: Config,
                    generator: torch.Generator, device: torch.device) -> dict:
    from .channel import awgn, bpsk, bpsk_llr, noise_std

    sigma = noise_std(ebn0_db, scheme.rate)
    blocks = bit_err = blk_err = 0
    iter_sum, iter_known = 0.0, True
    while blocks < cfg.link.max_blocks and blk_err < cfg.link.min_block_errors:
        b = min(cfg.decoder.batch_size, cfg.link.max_blocks - blocks)
        u = torch.randint(0, 2, (b, scheme.k), generator=generator, device=device,
                          dtype=torch.uint8)
        res = scheme.decode(bpsk_llr(awgn(bpsk(scheme.encode(u)), sigma, generator), sigma),
                            max_iter)
        err = res.info_bits != u
        blocks += b
        bit_err += int(err.sum())
        blk_err += int(err.any(dim=1).sum())
        if res.iterations is None:
            iter_known = False
        else:
            iter_sum += float(res.iterations.sum())
    return {"blocks": blocks, "bit_errors": bit_err, "block_errors": blk_err,
            "ber": bit_err / (blocks * scheme.k), "bler": blk_err / blocks,
            "avg_iter": iter_sum / blocks if iter_known else float("nan")}


def run_link(cfg: Config, device: torch.device, force: bool = False) -> Path:
    out = cfg.output_dir / "link" / "link_curves.csv"
    if out.exists() and not force:
        log.info("link: %s exists, skipping", out)
        return out
    code = gallager_code(cfg)
    curves = [("ldpc", alg, it) for alg in cfg.link.algorithms for it in cfg.link.iter_budgets]
    if cfg.link.sionna:
        if sionna_available():
            top = max(cfg.link.iter_budgets)
            curves += [("sionna_bp", None, top), ("sionna_5g", None, top)]
        else:
            log.warning("link: Sionna not installed, reference curves skipped")

    rows = []
    for scheme_name, alg, it in curves:
        scheme = build_scheme(scheme_name, alg, code, cfg, device)
        for db in cfg.link.ebn0_db:
            gen = torch.Generator(device).manual_seed(derive_seed(cfg.seed, "link", db))
            t0 = time.perf_counter()
            r = _simulate_point(scheme, db, it, cfg, gen, device)
            rows.append({"scheme": scheme_name, "algorithm": alg or "", "max_iter": it,
                         "ebn0_db": db, "k": scheme.k, "n": scheme.n, **r,
                         "seconds": time.perf_counter() - t0})
            log.info("link %-10s %-4s I=%-3d %5.2f dB  BER %.2e  BLER %.2e  (%d blocks)",
                     scheme_name, alg or "", it, db, r["ber"], r["bler"], r["blocks"])
            if r["block_errors"] == 0:      # error-free at max_blocks: higher SNR is too
                break
    _write_csv(pd.DataFrame(rows), out)
    return out


# --------------------------------------------------------------------------- #
# E2 - image transmission
# --------------------------------------------------------------------------- #
def _records(cfg: Config, combo: Combo):
    return list_images(combo.data_dir, cfg.images.classes, cfg.images.max_images_per_class)


def run_transmit(cfg: Config, combo: Combo, device: torch.device) -> None:
    records = _records(cfg, combo)
    payloads = [r.path.read_bytes() for r in records]
    code = gallager_code(cfg)
    schemes: dict[tuple, ChannelCode] = {}
    chunk = cfg.images.images_per_chunk

    for cond in conditions_for(cfg, combo.name):
        csv = cfg.output_dir / "transmit" / combo.name / f"{cond.name}.csv"
        if csv.exists():
            continue
        if cond.scheme.startswith("sionna") and not sionna_available():
            log.warning("transmit: Sionna not installed, skipping %s", cond.name)
            continue
        key = (cond.scheme, cond.algorithm)
        if key not in schemes:
            schemes[key] = build_scheme(cond.scheme, cond.algorithm, code, cfg, device)
        scheme = schemes[key]

        t0 = time.perf_counter()
        received, stats = [], []
        for i in range(0, len(payloads), chunk):
            gen = torch.Generator(device).manual_seed(
                derive_seed(cfg.seed, combo.name, cond.name, i // chunk))
            rx, st = transmit_payloads(payloads[i: i + chunk], scheme, cond.ebn0_db,
                                       cond.max_iter, gen, cfg.decoder.batch_size, device)
            received += rx
            stats += st
        npz = cfg.output_dir / "received" / combo.name / f"{cond.name}.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        save_payloads(npz, received)
        df = pd.DataFrame([s.as_dict() for s in stats])
        df.insert(0, "image_id", [r.image_id for r in records])
        _write_csv(df, csv)
        log.info("transmit %s %-28s BER %.2e  %.1fs", combo.name, cond.name,
                 df.bit_errors.sum() / df.payload_bits.sum(), time.perf_counter() - t0)


def run_classify(cfg: Config, combo: Combo) -> None:
    from .classifier import MRIClassifier

    records = _records(cfg, combo)
    labels = np.array([r.label for r in records])
    todo: list[tuple[str, Path | None]] = [(CLEAN, None)]
    for cond in conditions_for(cfg, combo.name):
        npz = cfg.output_dir / "received" / combo.name / f"{cond.name}.npz"
        if npz.exists():
            todo.append((cond.name, npz))
    todo = [(name, npz) for name, npz in todo
            if not (cfg.output_dir / "predict" / combo.name / f"{name}.csv").exists()]
    if not todo:
        return

    clf = MRIClassifier(combo.checkpoint, cfg.classifier)
    for name, npz in todo:
        t0 = time.perf_counter()
        payloads = (load_payloads(npz) if npz is not None
                    else [r.path.read_bytes() for r in records])
        pred, probs, decodable = clf.predict(payloads)
        df = pd.DataFrame({"image_id": [r.image_id for r in records], "label": labels,
                           "pred": pred, "decodable": decodable})
        for j, cls in enumerate(cfg.images.classes):
            df[f"p_{cls}"] = probs[:, j]
        _write_csv(df, cfg.output_dir / "predict" / combo.name / f"{name}.csv")
        m = task_metrics(labels, pred, len(cfg.images.classes))
        log.info("classify %s %-28s acc %.4f  macro-F1 %.4f  decodable %.3f  %.1fs",
                 combo.name, name, m["accuracy"], m["macro_f1"], m["decodable_rate"],
                 time.perf_counter() - t0)


def run_summarize(cfg: Config) -> Path:
    rows = []
    num_classes = len(cfg.images.classes)
    for combo in cfg.images.combos:
        conds: list[Condition | None] = [None] + conditions_for(cfg, combo.name)
        for cond in conds:
            name = CLEAN if cond is None else cond.name
            pred_csv = cfg.output_dir / "predict" / combo.name / f"{name}.csv"
            if not pred_csv.exists():
                continue
            pred = pd.read_csv(pred_csv)
            row = {"combo": combo.name, "condition": name,
                   "scheme": CLEAN if cond is None else cond.scheme,
                   "algorithm": "" if cond is None else (cond.algorithm or ""),
                   "max_iter": 0 if cond is None else cond.max_iter,
                   "ebn0_db": np.inf if cond is None else cond.ebn0_db,
                   "n_images": len(pred),
                   **task_metrics(pred.label.to_numpy(), pred.pred.to_numpy(), num_classes)}
            if cond is not None:
                tx = pd.read_csv(cfg.output_dir / "transmit" / combo.name / f"{name}.csv")
                row.update({
                    "ber": tx.bit_errors.sum() / tx.payload_bits.sum(),
                    "bler": tx.block_errors.sum() / tx.blocks.sum(),
                    "image_error_rate": float((tx.bit_errors > 0).mean()),
                    "avg_iter": float((tx.mean_iterations * tx.blocks).sum(min_count=len(tx))
                                      / tx.blocks.sum()),   # NaN if not tracked
                    "unconverged_rate": (float(tx.unconverged_blocks.sum() / tx.blocks.sum())
                                         if (tx.unconverged_blocks >= 0).all() else np.nan),
                    "channel_uses_per_image": float(tx.channel_uses.mean()),
                    "payload_bits_per_image": float(tx.payload_bits.mean()),
                })
            rows.append(row)
    out = cfg.output_dir / "summary.csv"
    _write_csv(pd.DataFrame(rows), out)
    log.info("summary: %d rows -> %s", len(rows), out)
    return out

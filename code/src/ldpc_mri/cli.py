"""Command-line entry point.

    python -m ldpc_mri <stage> --config configs/smoke.yaml [--combo NAME] [--device auto]

Stages: sysinfo | link | transmit | classify | summarize | report | all
"""

from __future__ import annotations

import argparse
import logging
import time

from .config import load_config
from .device import resolve_device

STAGES = ("sysinfo", "link", "transmit", "classify", "summarize", "report", "all")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ldpc_mri", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", required=True)
    ap.add_argument("--combo", action="append",
                    help="restrict transmit/classify to this combo (repeatable)")
    ap.add_argument("--device", help="torch device override: auto | cpu | cuda | cuda:N")
    ap.add_argument("--force", action="store_true", help="recompute the link stage")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("fontTools").setLevel(logging.WARNING)   # PDF font subsetting chatter
    cfg = load_config(args.config)
    combos = [c for c in cfg.images.combos if not args.combo or c.name in args.combo]
    t0 = time.perf_counter()

    # Imports are local so that e.g. 'report' does not need torch/TF initialisation.
    if args.stage in ("sysinfo", "all"):
        from . import sysinfo
        sysinfo.write(cfg.output_dir / "sysinfo.json")
    if args.stage in ("link", "transmit", "all"):
        device = resolve_device(args.device or cfg.device)
        logging.getLogger("ldpc_mri").info("torch device: %s", device)
        from .pipeline import run_link, run_transmit
        if args.stage in ("link", "all"):
            run_link(cfg, device, force=args.force)
        if args.stage in ("transmit", "all"):
            for combo in combos:
                run_transmit(cfg, combo, device)
    if args.stage in ("classify", "all"):
        from .pipeline import run_classify
        for combo in combos:
            run_classify(cfg, combo)
    if args.stage in ("summarize", "all"):
        from .pipeline import run_summarize
        run_summarize(cfg)
    if args.stage in ("report", "all"):
        from .report_assets import build_report_assets
        build_report_assets(cfg)
    logging.getLogger("ldpc_mri").info("stage '%s' done in %.1fs", args.stage,
                                       time.perf_counter() - t0)


if __name__ == "__main__":
    main()

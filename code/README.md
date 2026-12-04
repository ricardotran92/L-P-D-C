# ldpc-mri: LDPC belief-propagation protection of brain-MRI images

This is the code behind the research proposal in `../report`. It covers:

1. A **(3,6)-regular Gallager LDPC code** (n = 1944, 4-cycle free) with a systematic GF(2) encoder.
2. Two **flooding belief-propagation decoders** in PyTorch: log-domain sum-product (SPA) and normalized min-sum (NMS). They run in batches on the GPU or the CPU and stop early on the syndrome.
3. **Reference decoders** from Sionna: the same parity-check matrix as a cross-check, and the 3GPP 5G NR LDPC code.
4. **Image transport.** JPEG bytes are split into codewords, sent as BPSK over AWGN, decoded and reassembled.
5. **Task evaluation** with the lab's fixed EfficientNet-B4 brain-tumour classifiers, giving accuracy, macro-F1 and the decodable rate as functions of Eb/N0.

## Layout

```
configs/   smoke.yaml (quick CPU check)   full.yaml (experiment in the report)
src/ldpc_mri/
  ldpc/construction.py   Gallager H, 4-cycle removal, systematic encoder
  ldpc/bp_decoder.py     SPA / NMS belief propagation (q_{m,n}, r_{m,n}, posterior LLR)
  ldpc/codes.py          uniform interface: uncoded | ldpc | sionna_bp | sionna_5g
  channel.py             BPSK, AWGN, LLRs, BI-AWGN capacity / Shannon limit
  transport.py           JPEG bytes <-> codewords, per-image link statistics
  classifier.py          EfficientNet-B4 (.h5) inference, undecodable JPEG -> label -1
  pipeline.py            stages: link, transmit, classify, summarize
  report_assets.py       figures (PDF) and LaTeX tables/macros for ../report
  sysinfo.py             hardware/software description of the run
scripts/   fetch_data.py, run_server.sh, pull_results.sh, check_file_sizes.py, make_submission.py
tests/     pytest unit tests (code construction, decoder, channel, transport)
```

## Setup

Python 3.11 or 3.12.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-local.txt                 # CPU only; the server uses requirements-server.txt
pip install -e . --no-deps
python scripts/fetch_data.py --checkpoints-from <folder with 04_07_01/ and 04_03_01/>
```

`fetch_data.py` makes shallow clones of the two public preprocessed datasets into `data/`. It then copies `<combo>/best_model_val_acc.h5` to `assets/checkpoints/<combo>.h5`. The checkpoints (~94 MB each) are not stored in git; the Google Drive link is given in the report.

## Running

All stages take `--config`. Use `--combo` to restrict a run to one pipeline and `--force` to recompute a stage.

```bash
pytest                                                    # about 1 min on a CPU
python -m ldpc_mri all --config configs/smoke.yaml        # whole pipeline, about 3 min on a CPU
```

The **smoke** profile needs no GPU. It uses n = 480, at most 10 iterations, 3 Eb/N0 points and 2 test images per class. It writes to `outputs/smoke/`, including a report preview, and never touches `../report`.

The **full** profile is the experiment in the report: n = 1944, Eb/N0 grids of 0.25 dB and all 1311 test images per pipeline. On the lab server it is started with:

```bash
nohup scripts/run_server.sh > outputs/run_server.log 2>&1 &
```

The script splits the work over two GPUs: transmission of pipeline A plus the link curves on GPU 0, transmission of pipeline B on GPU 1. Classification then runs on the CPU, because TensorFlow 2.20 ships no kernels for Blackwell GPUs. The stages are:

| stage       | output (under `outputs/<run>/`)                    |
|-------------|----------------------------------------------------|
| `sysinfo`   | `sysinfo.json`                                     |
| `link`      | `link/link_curves.csv` (BER/BLER vs Eb/N0)         |
| `transmit`  | `transmit/<combo>/<condition>.{npz,csv}`           |
| `classify`  | `classify/<combo>/<condition>.csv`                 |
| `summarize` | `summary.csv`                                      |
| `report`    | `../report/figures/*.pdf`, `../report/generated/*` |

Every stage skips conditions that already have results, so an interrupted run can simply be restarted. Random streams are seeded per (condition, image), so results are reproducible.

## Notes

* **CPU only.** `--device cpu` (or a machine without CUDA) runs everything on the CPU. The full profile is then slow, mainly the link curves at high Eb/N0; use the smoke profile for checks.
* The classifier reproduces the reference results of the lab's pipelines on the clean test set: 98.55 % / 98.43 % and 98.32 % / 98.19 % (accuracy / macro-F1).
* Sionna is optional. Without it, the `sionna_bp` and `sionna_5g` conditions are skipped with a warning.
* Files pushed to GitHub must stay below 99 MB: `python scripts/check_file_sizes.py --install` adds a pre-commit hook.

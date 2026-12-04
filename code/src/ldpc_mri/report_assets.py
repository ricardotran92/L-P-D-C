"""Figures (vector PDF) and LaTeX fragments for the proposal, built from run outputs.

Writes to ``<report_dir>/figures`` and ``<report_dir>/generated``:

  fig_link.pdf        E1: BER and BLER vs Eb/N0 (SPA, NMS, Sionna-BP, 5G NR, uncoded)
  fig_task.pdf        E2: macro-F1 and decodable rate vs Eb/N0, per combo
  fig_iterations.pdf  BER and macro-F1 vs Eb/N0 for several BP iteration budgets
  fig_examples.pdf    one test image as received under several conditions
  fig_confusion.pdf   confusion matrices (clean / uncoded / LDPC) incl. undecodable column
  hardware.tex        \\Hw... macros describing the machine of the run
  results.tex         \\Res... macros with headline numbers quoted in the text
  tab_baseline.tex, tab_required_ebn0.tex, tab_iterations.tex

Colour: categorical slots 1-3 of the reference palette (blue, orange, aqua) for
the decoders; neutral greys for reference curves; an ordinal blue ramp for
iteration budgets.  Every series also has its own marker/line style, so the
figures stay readable in grayscale print.
"""

from __future__ import annotations

import io
import json
import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image, ImageFile  # noqa: E402

from .channel import biawgn_shannon_limit_db, uncoded_bpsk_ber  # noqa: E402
from .config import Config  # noqa: E402
from .experiments import CLEAN  # noqa: E402
from .transport import load_payloads  # noqa: E402

log = logging.getLogger("ldpc_mri")

# ---- visual tokens -------------------------------------------------------- #
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
REF = "#8c8c8c"                                   # reference curves
ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # blue 250/400/550/700
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
STYLE = {  # series identity: colour + marker + line style
    "ldpc-spa":  dict(color="#257de0", marker="o", ls="-", label="LDPC, BP (SPA)"),
    "ldpc-nms":  dict(color="#f47230", marker="s", ls="--", label="LDPC, BP (NMS)"),
    "sionna_bp": dict(color=INK, marker="x", ls="none", markersize=5, zorder=5,
                      label="Sionna BP, same $H$"),
    "sionna_5g": dict(color="#00b894", marker="^", ls="-.", label="5G NR LDPC (Sionna)"),
    "uncoded":   dict(color=REF, marker="D", ls=":", label="Uncoded BPSK"),
}
COL_W, PAGE_W = 3.5, 7.16                         # IEEE column / text width (inches)


def _style_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.2,
        "lines.markersize": 3.5, "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def _series(key: str, **override) -> dict:
    s = dict(STYLE[key])
    s.update(override)
    return s


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})   # byte-stable output
    plt.close(fig)
    log.info("report: wrote %s", path)


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #
def required_ebn0(rows: pd.DataFrame, threshold: float) -> float:
    """Smallest grid Eb/N0 from which macro-F1 stays >= threshold (NaN if never)."""
    rows = rows.sort_values("ebn0_db")
    ok = (rows.macro_f1 >= threshold).to_numpy()
    if not ok.any() or not ok[-1]:
        return float("nan")
    first_fail_from_top = np.flatnonzero(~ok)
    start = first_fail_from_top[-1] + 1 if first_fail_from_top.size else 0
    return float(rows.ebn0_db.iloc[start])


def _scheme_rows(summary: pd.DataFrame, combo: str, key: str, max_iter: int | None) -> pd.DataFrame:
    s = summary[summary.combo == combo]
    if key.startswith("ldpc-"):
        s = s[(s.scheme == "ldpc") & (s.algorithm == key.split("-")[1])]
    else:
        s = s[s.scheme == key]
    if max_iter is not None and key != "uncoded":
        s = s[s.max_iter == max_iter]
    return s.sort_values("ebn0_db")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_link(link: pd.DataFrame, top_iter: int, k: int, rate: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.5))
    shannon = biawgn_shannon_limit_db(rate)
    grid = np.linspace(link.ebn0_db.min(), link.ebn0_db.max(), 200)
    p_unc = uncoded_bpsk_ber(grid)
    for ax, metric, unc in ((axes[0], "ber", p_unc), (axes[1], "bler", 1 - (1 - p_unc) ** k)):
        ax.semilogy(grid, unc, color=REF, ls=":", label=f"Uncoded BPSK (theory, {k} bits)"
                    if metric == "bler" else "Uncoded BPSK (theory)")
        for key, sel in (("ldpc-spa", ("ldpc", "spa")), ("ldpc-nms", ("ldpc", "nms")),
                         ("sionna_bp", ("sionna_bp", "")), ("sionna_5g", ("sionna_5g", ""))):
            d = link[(link.scheme == sel[0]) & (link.algorithm.fillna("") == sel[1])
                     & (link.max_iter == top_iter) & (link[metric] > 0)]
            if not d.empty:
                ax.semilogy(d.ebn0_db, d[metric], **_series(key))
        ax.axvline(shannon, color=REF, lw=0.8, ls="-")
        ax.text(shannon + 0.04, 0.6, f"BI-AWGN limit\n$R=1/2$: {shannon:.2f} dB",
                transform=ax.get_xaxis_transform(), fontsize=6.5, color=INK_2)
        ax.set_xlabel(r"$E_b/N_0$ (dB)")
        ax.set_ylabel("Bit error rate" if metric == "ber" else "Block error rate")
        ax.set_ylim(bottom=1e-7 if metric == "ber" else 1e-5, top=1)
        ax.set_xlim(grid[0], grid[-1])
    axes[0].set_title(f"(a) BER, {top_iter} BP iterations", loc="left")
    axes[1].set_title(f"(b) BLER, {top_iter} BP iterations", loc="left")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    _save(fig, path)


def fig_task(cfg: Config, summary: pd.DataFrame, top_iter: int, path: Path) -> None:
    combos = cfg.images.combos
    fig, axes = plt.subplots(2, len(combos), figsize=(PAGE_W, 4.0), sharex=True, squeeze=False)
    for j, combo in enumerate(combos):
        clean = summary[(summary.combo == combo.name) & (summary.scheme == CLEAN)]
        for i, metric in enumerate(("macro_f1", "decodable_rate")):
            ax = axes[i, j]
            for key in ("uncoded", "ldpc-spa", "ldpc-nms", "sionna_5g"):
                d = _scheme_rows(summary, combo.name, key, top_iter)
                if not d.empty:
                    ax.plot(d.ebn0_db, 100 * d[metric], **_series(key))
            if metric == "macro_f1" and not clean.empty:
                ref = 100 * clean.macro_f1.iloc[0]
                ax.axhline(ref, color=INK_2, lw=0.8, ls=(0, (4, 2)))
                ax.text(0.30, ref - 3, f"ideal link {ref:.2f}%", ha="left", va="top",
                        transform=ax.get_yaxis_transform(), fontsize=6.5, color=INK_2)
            ax.set_ylim(-3, 103)
            ax.set_ylabel("Macro-F1 (%)" if metric == "macro_f1" else "Decodable images (%)")
            if i == 1:
                ax.set_xlabel(r"$E_b/N_0$ (dB)")
            tag = "ab"[j] if i == 0 else "cd"[j]
            ax.set_title(f"({tag}) Pipeline {'AB'[j]}: {combo.label}", loc="left")
    # Pipeline A carries every scheme; its legend sits in the empty middle of panel (c).
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 0].legend(handles, labels, loc="center", bbox_to_anchor=(0.45, 0.5))
    fig.tight_layout()
    _save(fig, path)


def fig_iterations(cfg: Config, link: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    budgets = sorted(link[link.scheme == "ldpc"].max_iter.unique())
    colors = dict(zip(budgets, ORDINAL[-len(budgets):]))
    markers = dict(zip(budgets, "v<>o"[-len(budgets):]))
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.4))
    for it in budgets:
        d = link[(link.scheme == "ldpc") & (link.algorithm == "spa") & (link.max_iter == it)
                 & (link.ber > 0)]
        axes[0].semilogy(d.ebn0_db, d.ber, color=colors[it], marker=markers[it],
                         label=f"$I_{{\\max}}={it}$")
    axes[0].set_xlabel(r"$E_b/N_0$ (dB)")
    axes[0].set_ylabel("Bit error rate")
    axes[0].set_title("(a) Link level, SPA", loc="left")
    axes[0].legend(loc="lower left")

    combo = cfg.images.combos[0]
    it_rows = summary[(summary.combo == combo.name) & (summary.scheme == "ldpc")
                      & (summary.algorithm == "spa")]
    budget_points = it_rows.groupby("ebn0_db").max_iter.nunique()
    points = budget_points[budget_points > 1].index        # Eb/N0 of the budget sweep
    for it in budgets:
        d = it_rows[(it_rows.max_iter == it) & it_rows.ebn0_db.isin(points)].sort_values("ebn0_db")
        if not d.empty:
            axes[1].plot(d.ebn0_db, 100 * d.macro_f1, color=colors[it], marker=markers[it],
                         label=f"$I_{{\\max}}={it}$")
    axes[1].set_xlabel(r"$E_b/N_0$ (dB)")
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_title("(b) Classification, pipeline A", loc="left")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def _render_payload(payload: bytes) -> np.ndarray | None:
    """Best-effort display decode (the classifier's own decoder decides decodability)."""
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        return np.asarray(Image.open(io.BytesIO(payload)).convert("L"))
    except Exception:  # noqa: BLE001 - any decoder failure means "nothing to show"
        return None


def fig_examples(cfg: Config, summary: pd.DataFrame, top_iter: int, path: Path) -> str:
    combo = cfg.images.combos[0]
    pred_clean = pd.read_csv(cfg.output_dir / "predict" / combo.name / f"{CLEAN}.csv")
    idx = int(np.flatnonzero(pred_clean.label == pred_clean.pred)[0])
    image_id = pred_clean.image_id.iloc[idx]

    s = summary[summary.combo == combo.name]
    clean_f1 = s[s.scheme == CLEAN].macro_f1.iloc[0]
    thr = clean_f1 - cfg.report.f1_tolerance
    picks: list[tuple[str, str]] = [(CLEAN, "Ideal link")]
    for key, offsets in (("uncoded", (-3.0, -1.0, 0.0)), ("ldpc-spa", (-0.5, -0.25, 0.0))):
        rows = _scheme_rows(summary, combo.name, key, top_iter)
        req = required_ebn0(rows, thr)
        if math.isnan(req):
            continue
        for off in offsets:
            r = rows[np.isclose(rows.ebn0_db, req + off)]
            if not r.empty:
                name = "Uncoded" if key == "uncoded" else "LDPC-SPA"
                picks.append((r.condition.iloc[0], f"{name}, {req + off:.2f} dB"))

    fig, axes = plt.subplots(1, len(picks), figsize=(PAGE_W, PAGE_W / len(picks) + 0.35))
    for ax, (cond, title) in zip(np.atleast_1d(axes), picks):
        if cond == CLEAN:
            payload = (combo.data_dir / image_id).read_bytes()
        else:
            payload = load_payloads(cfg.output_dir / "received" / combo.name / f"{cond}.npz")[idx]
        pred = pd.read_csv(cfg.output_dir / "predict" / combo.name / f"{cond}.csv").iloc[idx]
        img = _render_payload(payload) if pred.decodable else None
        if img is None:
            ax.imshow(np.full((8, 8), 0.92), cmap="gray", vmin=0, vmax=1)
            ax.text(0.5, 0.5, "not\ndecodable", ha="center", va="center",
                    transform=ax.transAxes, fontsize=7, color=INK_2)
            verdict = "-"
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            verdict = cfg.images.classes[int(pred.pred)]
        ax.set_title(f"{title}\npred.: {verdict}", fontsize=6.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout(w_pad=0.3)
    _save(fig, path)
    return image_id


def fig_confusion(cfg: Config, summary: pd.DataFrame, top_iter: int, path: Path) -> None:
    combo = cfg.images.combos[0]
    s = summary[summary.combo == combo.name]
    thr = s[s.scheme == CLEAN].macro_f1.iloc[0] - cfg.report.f1_tolerance
    panels = [(CLEAN, "Ideal link")]
    for key, offset, name in (("uncoded", -1.0, "Uncoded"), ("ldpc-spa", -0.25, "LDPC-SPA")):
        rows = _scheme_rows(summary, combo.name, key, top_iter)
        req = required_ebn0(rows, thr)
        r = rows[np.isclose(rows.ebn0_db, req + offset)]
        if not r.empty:
            panels.append((r.condition.iloc[0], f"{name}, {req + offset:.2f} dB"))
    classes = cfg.images.classes
    short = [c[:4] + "." if len(c) > 5 else c for c in classes]
    fig, axes = plt.subplots(1, len(panels), figsize=(PAGE_W, 2.4))
    for ax, (cond, title) in zip(np.atleast_1d(axes), panels):
        p = pd.read_csv(cfg.output_dir / "predict" / combo.name / f"{cond}.csv")
        cm = np.zeros((len(classes), len(classes) + 1), dtype=int)   # last column: undecodable
        for t, q in zip(p.label, p.pred):
            cm[t, q if q >= 0 else len(classes)] += 1
        ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=cm.sum(axis=1).max())
        for (r_, c_), v in np.ndenumerate(cm):
            light = v > 0.55 * cm.sum(axis=1).max()
            ax.text(c_, r_, str(v), ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if light else INK)
        ax.set_xticks(range(len(classes) + 1), short + ["undec."], rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), short)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("Predicted")
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("True")
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------------------- #
# LaTeX fragments
# --------------------------------------------------------------------------- #
def _fmt(x: float, nd: int = 2) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _tex_sci(x: float) -> str:
    """1.5e-03 -> $1.5\\times10^{-3}$ (for use in running text)."""
    mant, exp = f"{x:.1e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def write_hardware_tex(info: dict, path: Path) -> None:
    ghz = info["cpu_max_mhz"] / 1000 if info.get("cpu_max_mhz") else None
    ram_gb = int(8 * math.ceil(info["ram_gb"] / 8))          # usable GiB -> installed size
    gpus = info["gpus"]
    gpu_txt = (f"{len(gpus)}$\\times$ {gpus[0]['name'].replace('NVIDIA ', '')} "
               f"({round(gpus[0]['memory_gb'])}~GB)") if gpus else "no GPU"
    pk = info["packages"]
    lines = [
        "% generated by ldpc_mri.report_assets - do not edit",
        f"\\newcommand{{\\HwCPU}}{{{info['cpu_model']} ({info['cpu_physical_cores']} cores / "
        f"{info['cpu_logical_threads']} threads" + (f", up to {ghz:.1f}~GHz" if ghz else "") + ")}",
        f"\\newcommand{{\\HwRAM}}{{{ram_gb}~GB RAM}}",
        f"\\newcommand{{\\HwGPU}}{{{gpu_txt}}}",
        f"\\newcommand{{\\HwOS}}{{{info['os_pretty']}}}",
        f"\\newcommand{{\\HwDriver}}{{{info.get('nvidia_driver') or '--'}}}",
        f"\\newcommand{{\\SwVersions}}{{Python {info['python']}, PyTorch {pk.get('torch')}, "
        f"TensorFlow {pk.get('tensorflow')} with tf\\_keras {pk.get('tf_keras')}, "
        f"Sionna {pk.get('sionna-no-rt')}}}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(cfg: Config, summary: pd.DataFrame, link: pd.DataFrame, k: int, n: int,
                 top_iter: int, gen: Path) -> dict[str, str]:
    """Write the three tables; return headline numbers for results.tex."""
    macros: dict[str, str] = {}
    letters = "AB"
    # -- clean baseline ----------------------------------------------------------
    rows = []
    for L, combo in zip(letters, cfg.images.combos):
        c = summary[(summary.combo == combo.name) & (summary.scheme == CLEAN)].iloc[0]
        rows.append(f"{L}: {_tex_escape(combo.short_label)} & {_fmt(100 * combo.reported_accuracy)} & "
                    f"{_fmt(100 * combo.reported_macro_f1)} & {_fmt(100 * c.accuracy)} & "
                    f"{_fmt(100 * c.macro_f1)} \\\\")
        macros[f"CleanAcc{L}"] = _fmt(100 * c.accuracy)
        macros[f"CleanFone{L}"] = _fmt(100 * c.macro_f1)
        macros[f"NumTest{L}"] = str(int(c.n_images))
    (gen / "tab_baseline.tex").write_text(
        "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
        " & \\multicolumn{2}{c}{Reported} & \\multicolumn{2}{c}{Reproduced} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n"
        "Pipeline & Acc. & M-F1 & Acc. & M-F1 \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

    # -- required Eb/N0 and coding gain at the application layer ---------------
    names = {"uncoded": "Uncoded BPSK", "ldpc-spa": "LDPC, SPA", "ldpc-nms": "LDPC, NMS",
             "sionna_5g": "5G NR LDPC"}
    rows = []
    for L, combo in zip(letters, cfg.images.combos):
        s = summary[summary.combo == combo.name]
        thr = s[s.scheme == CLEAN].macro_f1.iloc[0] - cfg.report.f1_tolerance
        req_unc = required_ebn0(_scheme_rows(summary, combo.name, "uncoded", None), thr)
        for key, label in names.items():
            d = _scheme_rows(summary, combo.name, key, top_iter)
            if d.empty:
                continue
            req = required_ebn0(d, thr)
            gain = req_unc - req if key != "uncoded" else float("nan")
            at = d[np.isclose(d.ebn0_db, req)] if not math.isnan(req) else d.iloc[:0]
            uses = at.channel_uses_per_image.iloc[0] / 1e3 if not at.empty else float("nan")
            iters = at.avg_iter.iloc[0] if not at.empty else float("nan")
            rows.append(f"{L} & {label} & {_fmt(req)} & {_fmt(gain)} & "
                        f"{_fmt(uses, 1)} & {_fmt(iters, 1)} \\\\")
            tag = {"uncoded": "Unc", "ldpc-spa": "Spa", "ldpc-nms": "Nms", "sionna_5g": "Nr"}[key]
            macros[f"Req{tag}{L}"] = _fmt(req)
            if key != "uncoded":
                macros[f"Gain{tag}{L}"] = _fmt(gain)
                macros[f"Iter{tag}{L}"] = _fmt(iters, 1)
            if key in ("uncoded", "ldpc-spa") and not at.empty:
                # share of images with any residual bit error at gamma*
                macros[f"ImgErr{tag}{L}"] = _fmt(100 * at.image_error_rate.iloc[0], 1)
        rows.append("\\midrule")

    # -- cliff effect: image errors predicted from the BLER, combo A ---------------
    combo = cfg.images.combos[0]
    spa = _scheme_rows(summary, combo.name, "ldpc-spa", top_iter).sort_values("ebn0_db")
    bits = spa.payload_bits_per_image.iloc[0]
    blocks = math.ceil(bits / k)
    macros["PayloadKB"] = _fmt(bits / 8 / 1000, 1)        # kB
    macros["BlocksPerImage"] = str(blocks)
    req = required_ebn0(spa, summary[(summary.combo == combo.name)
                                     & (summary.scheme == CLEAN)].macro_f1.iloc[0]
                        - cfg.report.f1_tolerance)
    below = spa[spa.ebn0_db < req - 1e-9]
    if not below.empty:
        r = below.iloc[-1]
        macros["CliffEbno"] = _fmt(r.ebn0_db)
        macros["CliffBler"] = _tex_sci(r.bler)
        macros["CliffPred"] = _fmt(100 * (1 - (1 - r.bler) ** blocks), 1)
        macros["CliffObs"] = _fmt(100 * r.image_error_rate, 1)
        macros["CliffFone"] = _fmt(100 * r.macro_f1, 1)
    at = spa[np.isclose(spa.ebn0_db, req)]
    if not at.empty:
        macros["ReqSpaBlerA"] = _tex_sci(at.bler.iloc[0])
        macros["ReqSpaBerA"] = _tex_sci(at.ber.iloc[0])
    (gen / "tab_required_ebn0.tex").write_text(
        "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
        "Pipe. & Scheme & $E_b/N_0^{\\star}$ & Gain & Ch. uses & Iter. \\\\\n"
        " & & (dB) & (dB) & ($\\times 10^3$) & (avg.) \\\\\n\\midrule\n"
        + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

    # -- iteration statistics, combo A -------------------------------------------
    combo = cfg.images.combos[0]
    it_rows = summary[(summary.combo == combo.name) & (summary.scheme == "ldpc")]
    pts = it_rows.groupby("ebn0_db").max_iter.nunique()
    pts = sorted(pts[pts > 1].index)
    budgets = sorted(it_rows[it_rows.algorithm == "spa"].max_iter.unique())
    rows = []
    for db in pts:
        cells = []
        for it in budgets:
            r = it_rows[(it_rows.algorithm == "spa") & (it_rows.max_iter == it)
                        & np.isclose(it_rows.ebn0_db, db)]
            cells.append(_fmt(100 * r.macro_f1.iloc[0]) if not r.empty else "--")
        r50 = it_rows[(it_rows.algorithm == "spa") & (it_rows.max_iter == top_iter)
                      & np.isclose(it_rows.ebn0_db, db)]
        avg = _fmt(r50.avg_iter.iloc[0], 1) if not r50.empty else "--"
        bler = (f"{r50.bler.iloc[0]:.1e}" if not r50.empty and r50.bler.iloc[0] > 0 else "0")
        rows.append(f"{_fmt(db)} & " + " & ".join(cells) + f" & {avg} & {bler} \\\\")
    head = " & ".join(str(it) for it in budgets)
    (gen / "tab_iterations.tex").write_text(
        f"\\begin{{tabular}}{{@{{}}c{'c' * len(budgets)}cc@{{}}}}\n\\toprule\n"
        f" & \\multicolumn{{{len(budgets)}}}{{c}}{{Macro-F1 (\\%), $I_{{\\max}}=$}} & "
        f"\\multicolumn{{2}}{{c}}{{$I_{{\\max}}={top_iter}$}} \\\\\n"
        f"\\cmidrule(lr){{2-{len(budgets) + 1}}}\\cmidrule(l){{{len(budgets) + 2}-{len(budgets) + 3}}}\n"
        f"$E_b/N_0$ (dB) & {head} & Avg. iter. & BLER \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

    # -- link-level headline numbers ------------------------------------------
    macros["CodeN"], macros["CodeK"] = str(n), str(k)
    macros["CodeRate"] = f"{k / n:.3f}"
    macros["ShannonLimit"] = f"{biawgn_shannon_limit_db(k / n):.2f}"
    for key, sel in (("Spa", ("ldpc", "spa")), ("Nms", ("ldpc", "nms")),
                     ("Nr", ("sionna_5g", ""))):
        d = link[(link.scheme == sel[0]) & (link.algorithm.fillna("") == sel[1])
                 & (link.max_iter == top_iter)].sort_values("ebn0_db")
        macros[f"LinkBERfive{key}"] = _fmt(_crossing_db(d, 1e-5))
    # Agreement with Sionna only where both estimates rest on enough block errors.
    min_err = cfg.link.min_block_errors
    bp = link[link.scheme == "sionna_bp"].set_index("ebn0_db")
    own = link[(link.scheme == "ldpc") & (link.algorithm == "spa")
               & (link.max_iter == top_iter)].set_index("ebn0_db")
    common = [x for x in bp.index.intersection(own.index)
              if min(bp.block_errors[x], own.block_errors[x]) >= min_err]
    if common:
        dev = max(abs(own.ber[x] / bp.ber[x] - 1) for x in common)
        macros["SionnaMaxDev"] = _fmt(100 * dev, 1)
    macros["SionnaMinErrors"] = str(min_err)
    return macros


def _crossing_db(curve: pd.DataFrame, target: float) -> float:
    """Eb/N0 at which a BER curve crosses ``target`` (log-linear interpolation)."""
    pts = curve[curve.ber > 0].sort_values("ebn0_db")
    above, below = pts[pts.ber > target], pts[pts.ber <= target]
    if above.empty or below.empty:
        return float("nan")
    x0, y0 = above.ebn0_db.iloc[-1], math.log10(above.ber.iloc[-1])
    x1, y1 = below.ebn0_db.iloc[0], math.log10(below.ber.iloc[0])
    return x0 + (math.log10(target) - y0) * (x1 - x0) / (y1 - y0)


def write_results_tex(macros: dict[str, str], path: Path) -> None:
    lines = ["% generated by ldpc_mri.report_assets - do not edit"]
    lines += [f"\\newcommand{{\\Res{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def build_report_assets(cfg: Config) -> None:
    from .pipeline import gallager_code

    _style_matplotlib()
    fig_dir, gen = cfg.report_dir / "figures", cfg.report_dir / "generated"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(cfg.output_dir / "summary.csv")
    summary["algorithm"] = summary.algorithm.fillna("")
    link = pd.read_csv(cfg.output_dir / "link" / "link_curves.csv")
    link["algorithm"] = link.algorithm.fillna("")
    code = gallager_code(cfg)
    top = cfg.decoder.max_iter

    fig_link(link, max(cfg.link.iter_budgets), code.k, code.rate, fig_dir / "fig_link.pdf")
    fig_task(cfg, summary, top, fig_dir / "fig_task.pdf")
    fig_iterations(cfg, link, summary, fig_dir / "fig_iterations.pdf")
    example_id = fig_examples(cfg, summary, top, fig_dir / "fig_examples.pdf")
    fig_confusion(cfg, summary, top, fig_dir / "fig_confusion.pdf")

    info = json.loads((cfg.output_dir / "sysinfo.json").read_text())
    write_hardware_tex(info, gen / "hardware.tex")
    macros = write_tables(cfg, summary, link, code.k, code.n, top, gen)
    macros["ExampleImage"] = _tex_escape(example_id)
    macros["FoneTolerance"] = _fmt(100 * cfg.report.f1_tolerance, 1)
    write_results_tex(macros, gen / "results.tex")
    # Compact CSV copies for the repository (the full outputs stay out of git).
    summary.to_csv(gen / "summary.csv", index=False)
    link.to_csv(gen / "link_curves.csv", index=False)

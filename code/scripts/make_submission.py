"""Build the eCourse2 submission archive.

    python code/scripts/make_submission.py [--student-id 614410170 --name TranQuangHung]

The ZIP contains the compiled PDF, every LaTeX source needed to rebuild it
(tex, bib, cls, bst, figures, generated fragments) and the code (without
virtual environments, datasets, checkpoints or run outputs).  Afterwards the
archive is extracted to a temporary folder and recompiled with pdfLaTeX to
prove that the sources are complete.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_FILES = ["main.tex", "refs.bib", "IEEEtran.cls", "IEEEtran.bst"]
REPORT_DIRS = ["figures", "generated"]
CODE_EXCLUDE = {".venv", "data", "outputs", "checkpoints", "__pycache__", ".pytest_cache",
                "ldpc_mri.egg-info"}


def _code_files() -> list[Path]:
    files = []
    for p in (ROOT / "code").rglob("*"):
        rel = p.relative_to(ROOT / "code")
        if p.is_file() and not CODE_EXCLUDE.intersection(rel.parts):
            files.append(p)
    return sorted(files)


def build(student_id: str, name: str) -> Path:
    report = ROOT / "report"
    pdf = report / "main.pdf"
    if not pdf.exists():
        raise FileNotFoundError("report/main.pdf missing - compile the report first")
    stem = f"115-1_Wireless_Assignment_{student_id}_{name}"
    out = ROOT / f"{stem}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(pdf, f"{stem}.pdf")
        for f in REPORT_FILES:
            z.write(report / f, f)
        for d in REPORT_DIRS:
            for p in sorted((report / d).iterdir()):
                z.write(p, f"{d}/{p.name}")
        for p in _code_files():
            z.write(p, f"code/{p.relative_to(ROOT / 'code').as_posix()}")
    return out


def verify(archive: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                           cwd=tmp, check=True, capture_output=True)
            subprocess.run(["bibtex", "main"], cwd=tmp, check=False, capture_output=True)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=tmp, check=True, capture_output=True)
        log = (Path(tmp) / "main.log").read_text(errors="ignore")
        if "undefined" in log.lower():
            raise RuntimeError("recompiled PDF has undefined references or citations")
    print(f"verified: {archive.name} recompiles from its own sources")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student-id", default="614410170")
    ap.add_argument("--name", default="TranQuangHung", help="name without spaces")
    args = ap.parse_args()
    if " " in args.name:
        raise ValueError("the name in the file name must not contain spaces")
    archive = build(args.student_id, args.name)
    print(f"wrote {archive} ({archive.stat().st_size / 2**20:.1f} MB)")
    if shutil.which("pdflatex"):
        verify(archive)


if __name__ == "__main__":
    main()

# Research proposal: LaTeX sources

Build with pdfLaTeX (not XeLaTeX):

```bash
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

* `main.tex`: the proposal (IEEEtran, journal mode).
* `refs.bib`: references. Every entry was checked against the publisher, DBLP, arXiv or the standards body.
* `figures/`, `generated/`: produced by `python -m ldpc_mri report --config configs/full.yaml` (in `../code`). Do not edit them by hand. Every number in the text that comes from an experiment is a macro defined in `generated/results.tex` or `generated/hardware.tex`.

## Placeholders to fill in

Placeholders are printed in **red** by `\placeholder{...}`. Replace each call with the final text. For a link, use `\extlink{URL}{visible text}`, which prints it blue, italic and underlined.

| # | Where | What to put |
|---|-------|-------------|
| 1 | `main.tex`, `\thanks` in the author block | Laboratory name and advisor |
| 2 | `main.tex`, *Code and Data Availability* | Google Drive link for the preprocessed datasets, e.g. `\extlink{https://drive.google.com/...}{Google Drive: preprocessed test sets}` |
| 3 | `main.tex`, *Code and Data Availability* | Google Drive link for the two EfficientNet-B4 checkpoints |
| 4 | `main.tex`, *AI Usage Disclosure*, Scope | Confirm or adjust the scope of AI use |
| 5 | `main.tex`, *AI Usage Disclosure*, Extent | Describe the extent of AI use |
| 6 | `refs.bib`, entry `labpaper` | Venue and status of the lab paper (`howpublished`) |
| 7 | `refs.bib`, entry `labpaper` | Year |

To find any placeholder that is left: `grep -n placeholder main.tex refs.bib`.

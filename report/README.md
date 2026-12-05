# Research proposal: LaTeX sources

Build with pdfLaTeX (not XeLaTeX):

```bash
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

* `main.tex`: the proposal (IEEEtran, journal mode).
* `refs.bib`: references. Every entry was checked against the publisher, DBLP, arXiv or the standards body. DOIs were checked on Crossref and doi.org; they are written as `note = {\doi{...}}`, because `IEEEtran.bst` does not print the `doi` field, and `\doi` (defined in `main.tex`) prints them as links.
* `figures/`, `generated/`: produced by `python -m ldpc_mri report --config configs/full.yaml` (in `../code`). Do not edit them by hand. Every number in the text that comes from an experiment is a macro defined in `generated/results.tex` or `generated/hardware.tex`.

## Links and references

* External links use `\extlink{URL}{visible text}`, which prints them blue, italic and underlined.
* The reference list is limited to the sources the proposal relies on; `refs.bib` also keeps entries that are no longer cited, and BibTeX prints only the cited ones. The course lectures are cited first, so they are reference [1].
* The document compiles with pdfLaTeX (`latexmk -pdf main.tex`) and with `latex` + `bibtex` + `dvipdfmx` (TeXstudio's quick build).

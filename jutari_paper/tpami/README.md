# Paper 1 for IEEE TPAMI (double-blind)

IEEE Computer Society journal format (`IEEEtran`, `journal,compsoc`), converted from the
TMLR manuscript in `../tmlr/`. That folder stays as the TMLR/arXiv record. TMLR closed new
submissions until 2027-01-04, so the venue was changed to TPAMI on 2026-12-08.

| File | Upload as |
|---|---|
| `main.pdf` | main manuscript (limit: 12 pages incl. references and biographies) |
| `supplement.pdf` | supplementary material: the former appendices A-G, numbered S1-S7 |
| `code_anonymous.zip` | supplementary material: anonymous code, results, ROM hashes, video (built, not committed) |

## Build

    bash jutari_paper/tpami/build.sh            # main.pdf + supplement.pdf (cross-referenced via xr-hyper)
    bash tools/make_tpami_code_zip.sh            # from the committed HEAD; must print "leak scan CLEAN"
    python3 tools/p1_gradient_calibration/plot_study.py --ieee   # Fig. 6, one-row two-column layout

Commit the `.tex` files and the rebuilt PDFs together.

## What changed from the TMLR version

- Citations: numeric (`IEEEtran.bst`, `cite` with `nocompress`). `\citet` became "Name et al. [n]".
- The appendices moved to `supplement.tex`. The main text cites them as "Supplementary Section S*n*",
  and the restated theorems in the supplement keep the main-text numbers.
- The Broader Impact statement (a TMLR requirement) became "Code and Data Availability" plus an
  AI-use disclosure under "Acknowledgments", where IEEE policy puts it.
- Fig. 6 (`p1_gradcal`) is redrawn as one row across both columns from the same scores file.
  Tables 1-3 use footnote-size type to fit one column, and the intervention equation is split
  over two lines.
- The video title slide now reads "Supplementary Video" instead of "TMLR Supplementary Video"; see
  `../tmlr/presentation/make_video.md`.

## Open items for the authors (marked `TODO(authors)` in `main.tex`)

- Single- or double-blind review (TPAMI offers both). This version is double-blind: anonymous
  author block, no biographies, no repository link.
- Index Terms (drafted; IEEE Computer Society taxonomy).
- AI-use disclosure wording in Acknowledgments (names the AI systems, as IEEE requires).
- After review: names, affiliations, biographies, funding, and the repository link.

# Paper 1 for IEEE TPAMI (single-anonymous)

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

Commit the `.tex` files and the rebuilt PDFs together.

## What changed from the TMLR version

- Citations: numeric (`IEEEtran.bst`, `cite` with `nocompress`). `\citet` became "Name et al. [n]".
- The appendices moved to `supplement.tex`. The main text cites them as "Supplementary Section S*n*",
  and the restated theorems in the supplement keep the main-text numbers.
- The Broader Impact statement (a TMLR requirement) became "Code and Data Availability" plus an
  AI-use disclosure under "Acknowledgments", where IEEE policy puts it.
- Fig. 6 (`p1_gradcal`) is the TMLR figure unchanged, set at its natural size in a two-column
  (`figure*`) float.
- Tables 1-3 use footnote-size type to fit one column, and the intervention equation is split
  over two lines.
- The video title slide now reads "Supplementary Video" instead of "TMLR Supplementary Video"; see
  `../tmlr/presentation/make_video.md`.

## Submission rules applied (IEEE Computer Society author guidelines, checked 2026-12-09)

- **Review mode:** single-anonymous (the Computer Society default; double-anonymous needs a written
  justification and the editor-in-chief's approval, and the paper is on arXiv under the authors'
  names). Author block with names and affiliations; repository link in Code and Data Availability.
- **Abstract:** 100-200 words for regular papers, no mathematical expressions or references
  (now 197 words, no math).
- **Length:** 12 formatted pages including references and biographies (main text: 11 pages).
  Appendices are supplemental material in a separate file (`supplement.pdf`).
- **Keywords:** chosen from the ACM taxonomy in ScholarOne; the printed Index Terms stay as drafted.
- **AI use:** disclosed in the Acknowledgments with the systems, the affected parts and the level of
  use (IEEE policy on AI-generated content).
- **Video:** supplemental videos need a description file: `supplementary_video_description.txt`
  (also in the code archive).

## Still open for the authors

- Authors: Maier, Chen, Bayer, Krauss (Siqi Chen added as second author on 2026-12-09). No external
  funding, so no funding statement.
- Biographies are in `main.tex` behind `\ifbios` (now `\biostrue`: main = 12 pages, the limit;
  `\biosfalse` -> 11 pages). Sources: Maier from the known-operator TPAMI paper (git5:
  `maier/EmpiricalBoundsKnownOperator`); Chen, Bayer, Krauss written from public profile pages
  (lme.tf.fau.de, sites.google.com/view/patrick-krauss); photos of Bayer (lme.tf.fau.de) and
  Krauss (personal website). No public photo of Siqi Chen was found: add
  `author_photos/chen.jpg` and switch Chen's entry to `IEEEbiography` with the photo.

## arXiv

`bash make_arxiv.sh` builds `arxiv/arxiv_source.zip` and `arxiv/arxiv_preview.pdf` (git-ignored):
the same paper with IEEE's preprint notice, a "Preprint" running head, the video link, and the
supplement appended as Sections S1-S7.

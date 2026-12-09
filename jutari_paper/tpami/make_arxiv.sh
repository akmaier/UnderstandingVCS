#!/usr/bin/env bash
# Build the arXiv update (v2 of arXiv:2606.22447) in the TPAMI (IEEE Computer Society) style:
# ONE named PDF = main paper + the supplement as Sections S1-S7, the repository and video
# links, and IEEE's notice for preprints of submitted work. Produces
#   jutari_paper/tpami/arxiv/arxiv_source.zip   (upload to arXiv; arXiv compiles it)
#   jutari_paper/tpami/arxiv/arxiv_preview.pdf  (local check)
# Both are git-ignored. The double-blind TPAMI sources (main.tex, supplement.tex) are not
# modified. This script carries the real author names, so it lives outside tools/ (which the
# anonymous code archive bundles).
#
#   bash jutari_paper/tpami/make_arxiv.sh
set -euo pipefail
cd "$(dirname "$0")"
OUT="arxiv"; STAGE="$OUT/src"
REPO_URL="https://github.com/akmaier/UnderstandingVCS"
VIDEO_URL="$REPO_URL/blob/main/jutari_paper/tmlr/presentation/presentation.mp4"
rm -rf "$OUT"; mkdir -p "$STAGE/figures"

python3 - "$STAGE" "$REPO_URL" "$VIDEO_URL" <<'PY'
import re, sys
stage, repo, video = sys.argv[1:4]
main = open("main.tex").read()
supp = open("supplement.tex").read()

def must(s, old, new, count=1):
    assert s.count(old) == count, f"anchor not found exactly {count}x: {old[:60]!r}"
    return s.replace(old, new)

# --- preamble: one document, no cross-document references ---
main = must(main, "\\usepackage{xr-hyper}          % cross-references between main.tex and supplement.tex\n", "")
main = must(main, "\\externaldocument{supplement}\n", "")

# --- the TPAMI sources are single-anonymous (named); add IEEE's notice for preprints of
#     submitted work, the preprint running head, and the video link ---
main = must(main, "Neuroprosthetics, Heidelberg University, Germany.}}",
            "Neuroprosthetics, Heidelberg University, Germany.\n"
            "\\IEEEcompsocthanksitem This work has been submitted to the IEEE for possible publication.\n"
            "Copyright may be transferred without notice, after which this version may no longer be\n"
            "accessible.}}")
main = must(main, "\\markboth{Manuscript submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence}",
            "\\markboth{Preprint. Submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence}")
main = must(main, "\\IEEEpeerreviewmaketitle\n", "")
main = must(main, "\\url{%s}." % repo, "\\url{%s}; the five-minute video is at \\url{%s}." % (repo, video))

# --- append the supplement after the references ---
body_start = supp.index("\\maketitle") + len("\\maketitle")
body = supp[body_start:supp.index("\\end{document}")]
body = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\n?", "", body)      # one bibliography for both parts
body = re.sub(r"\\bibliography\{[^}]*\}\s*\n?", "", body)
body = body.replace("This supplement accompanies the main paper. Sections, figures, tables, and equations\nnumbered with a leading ``S'' (e.g., Section~S2, Fig.~S1, Eq.~(S3)) are in this\ndocument; all other numbers refer to the main paper.",
                    "Sections, figures, tables, and equations numbered with a leading ``S'' belong to this\nsupplement; all other numbers refer to the main paper above.")
supp_block = r"""
\clearpage
\onecolumn
\begin{center}{\LARGE Supplementary Material}\end{center}
\setcounter{section}{0}\setcounter{figure}{0}\setcounter{table}{0}\setcounter{equation}{0}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\theequation}{S\arabic{equation}}
\twocolumn
""" + body
main = must(main, "\\end{document}", supp_block + "\n\\end{document}")
open(f"{stage}/main.tex", "w").write(main)
PY

cp references.bib "$STAGE/"
cp figures/*.pdf "$STAGE/figures/" 2>/dev/null || true
cp -r author_photos "$STAGE/"   # used when \biostrue (biographies) in main.tex
( cd "$STAGE" && latexmk -pdf -interaction=nonstopmode -halt-on-error -silent main.tex >/dev/null 2>&1 ) \
  || { echo "build failed (see $STAGE/main.log)"; exit 1; }
undef=$(grep -cE "LaTeX Warning: (Reference|Citation) .* undefined" "$STAGE/main.log" || true)
cp "$STAGE/main.pdf" "$OUT/arxiv_preview.pdf"
# arXiv source: tex + bbl (arXiv does not run bibtex reliably on every bib) + figures
( cd "$STAGE" && zip -qr ../arxiv_source.zip main.tex main.bbl references.bib figures author_photos )
echo "arxiv_preview.pdf: $(pdfinfo "$OUT/arxiv_preview.pdf" | awk '/^Pages/{print $2}') pages, $undef undefined references"
echo "arxiv_source.zip:  $(du -h "$OUT/arxiv_source.zip" | cut -f1)"

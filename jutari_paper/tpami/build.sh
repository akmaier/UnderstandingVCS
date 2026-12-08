#!/usr/bin/env bash
# Build the TPAMI submission: main.pdf (the paper) and supplement.pdf (appendices).
# The two documents cross-reference each other through xr-hyper, so each is built,
# then both are rebuilt once so every \ref into the other document resolves.
set -euo pipefail
cd "$(dirname "$0")"

for force in "" "-g"; do
  for doc in supplement main; do
    latexmk -pdf -interaction=nonstopmode -halt-on-error -silent $force "$doc.tex" >/dev/null 2>&1 \
      || { echo "build failed: $doc.tex (see $doc.log)"; exit 1; }
  done
done

for doc in main supplement; do
  pages=$(pdfinfo "$doc.pdf" | awk '/^Pages/{print $2}')
  undef=$(grep -cE "LaTeX Warning: (Reference|Citation) .* undefined" "$doc.log" || true)
  echo "$doc.pdf: $pages pages, $undef undefined references/citations"
done

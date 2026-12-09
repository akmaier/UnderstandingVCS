#!/usr/bin/env bash
# Build the anonymized IEEE TPAMI code archive from a clean git export (adapted from the
# TMLR version, tools/make_tmlr_code_zip.sh, which came from the AAAI-27 one).
#
# Produces  jutari_paper/tpami/code_anonymous.zip  containing the two ports (incl. the
# FASTHARD jit/vmap engine), the conformance/benchmark tooling, the gradient-calibration
# study (code + small result files), the supplementary video (top level, as
# supplementary_video.mp4), an artifact README, and the ROM hash manifest --
# with every author
# identifier scrubbed (double-blind). The working repo is NOT modified: the real
# repo keeps its real attribution (released with the author's name on publication);
# only the EXPORT is anonymized. The script FAILS if any identity string survives,
# so a leaky zip can never be produced.
#
# Usage:  bash tools/make_tpami_code_zip.sh
# The companion XAI study (tools/xai_study, xai_paper/) is NOT included: its results
# are not part of this paper.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/jutari_paper/tpami/code_anonymous.zip"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
step() { echo; echo "=== $* ==="; }

# --- 1. export a CURATED set of tracked files (no .git, no ROMs, no dev docs) ---
step "1/5 export curated tracked files"
git archive --format=tar HEAD -- \
    jutari jaxtari tools \
    results/gpu results/p1_gradcal \
    jutari_paper/tmlr/presentation/presentation.mp4 \
    LICENSE \
  | tar -x -C "$STAGE"
# drop anything heavy/irrelevant that lives under the included trees, and the
# packaging script itself (meta-tooling, not part of the artifact -- and its own
# grep pattern literally contains identity words, which would trip the leak scan).
rm -f  "$STAGE"/tools/make_supplement_zip.sh "$STAGE"/tools/make_tmlr_code_zip.sh \
       "$STAGE"/tools/make_tpami_code_zip.sh 2>/dev/null || true
# the video sits at the top level: no venue-specific paper folder inside the archive
mv "$STAGE"/jutari_paper/tmlr/presentation/presentation.mp4 "$STAGE"/supplementary_video.mp4
git show HEAD:jutari_paper/tpami/supplementary_video_description.txt > "$STAGE"/supplementary_video_description.txt   # IEEE: a video needs a description file
rm -rf "$STAGE"/jutari_paper
rm -rf "$STAGE"/tools/xai_study 2>/dev/null || true      # companion study (separate paper)
rm -rf "$STAGE"/tools/comparison_videos "$STAGE"/jaxtari/.venv "$STAGE"/**/__pycache__ 2>/dev/null || true
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name '.DS_Store' -delete 2>/dev/null || true
echo "  staged $(find "$STAGE" -type f | wc -l | tr -d ' ') files"

# --- 2. surface the ROM hash manifest at top level (ROMs themselves are NOT shipped) ---
step "2/5 ROM hash manifest"
# rom_sha256.txt holds the full SHA-256 per ROM (`shasum -a 256 roms/*.bin`);
# manifest.txt is only the game -> source-file name mapping.
if [[ -f "$STAGE/tools/rom_sweep/rom_sha256.txt" ]]; then
    sort -k2 "$STAGE/tools/rom_sweep/rom_sha256.txt" > "$STAGE/ROMS.sha256"
    echo "  copied tools/rom_sweep/rom_sha256.txt -> ROMS.sha256 ($(wc -l < "$STAGE/ROMS.sha256" | tr -d ' ') ROMs)"
else
    echo "FATAL: tools/rom_sweep/rom_sha256.txt missing -- ROMS.sha256 must carry real hashes" >&2
    exit 1
fi

# --- 3. anonymize the EXPORT in place (text files only) ---
step "3/5 anonymize export (author name / handle / absolute paths)"
# LICENSE copyright holder
perl -0pi -e 's/Copyright \(c\) \d{4} .*/Copyright (c) 2026 Anonymous (under double-blind review)/' "$STAGE/LICENSE" 2>/dev/null || true
# all text files: scrub paths, handle, name (longest path first)
find "$STAGE" -type f \( -name '*.py' -o -name '*.jl' -o -name '*.toml' -o -name '*.sh' \
    -o -name '*.sbatch' -o -name '*.md' -o -name '*.txt' -o -name '*.cfg' -o -name '*.ini' \
    -o -name '*.yml' -o -name '*.yaml' -o -name '*.jsonl' -o -name '*.json' -o -name 'LICENSE' -o -name '*.cpp' -o -name '*.tsv' -o -name '*.patch' -o -name '*.h' -o -name '*.hxx' -o -name '*.cxx' -o -name '*.c' -o -name 'Makefile' -o -name '*.csv' -o -name '*.log' -o -name '*.tex' \) -print0 \
  | xargs -0 perl -pi -e '
      s{/Users/maier/Documents/code/UnderstandingVCS}{/path/to/repo}g;
      s{/cluster/maier}{/path/to/scratch}g;
      s{/Users/maier}{/path/to/repo}g;
      s{/home/maier}{/path/to/repo}g;
      s{\bakmaier\b}{anonymous}g;
      s{Andreas(?:\\u2019|\x{2019}|\x27)?s?-(?:MacBook-Pro|MacBook-Air|iMac-\d+)}{laptop}g;
      s{\bAndreas\b}{Anonymous}gi;
      s{Andreas\s+Maier}{Anonymous}g;
      s{\bmaier\b}{anonymous}gi;
      s{\blme(\d+)\b}{node$1}g;
      s{\bLME cluster\b}{compute cluster}g;
      s{\bLME\b}{cluster}g;
      s{UnderstandingVCS}{anon-vcs}g;
  '
echo "  scrubbed"

# --- 4. artifact README (anonymous) ---
step "4/5 write ARTIFACT_README.md"
cat > "$STAGE/ARTIFACT_README.md" <<'README'
# Code — A Differentiable Atari VCS: A Complex, Fully Known Mechanism for Explainable AI

Anonymized artifact for double-blind review (IEEE TPAMI). Contents:

- `jutari/`  — the Julia / Zygote differentiable VCS port (hard machine, full-system SOFT-STE).
- `jaxtari/` — the JAX / XLA differentiable VCS port: SOFT-STE record/replay (`jaxtari/diff/`),
  exact difference propagation (`jaxtari/diff/shadow.py`), and FASTHARD, the jit/vmap-able
  full-system hard machine (`jaxtari/fast/`, design and measurements in `jaxtari/FASTHARD.md`).
- `tools/` — conformance harnesses (xitari-trace comparison, 64-ROM sweeps), throughput
  benchmarks, the fixed action stream, the gradient-calibration study
  (`tools/p1_gradient_calibration/`: recording, interventions, Jacobians, boundary terms,
  joystick causes, scoring, figure; method notes in `BOUNDARY.md`), and the single-kernel GPU
  prototype (`tools/fasthard/pallas_proto/`).
- `results/p1_gradcal/` — the study's scores, reports and small result files (Jacobians,
  boundary-term predictions); `results/gpu/` — GPU throughput measurements.
- `supplementary_video.mp4` (described in `supplementary_video_description.txt`) — a ~5-minute narrated walkthrough of the
  paper (anonymous synthetic voice), including xitari-vs-port comparison clips.
- `ROMS.sha256` — SHA-256 of every cartridge used.

## ROMs are NOT included

The Atari 2600 cartridge ROMs are copyrighted and are not redistributed. Obtain the standard
set via ALE / AutoROM; identities are pinned by `ROMS.sha256`. Place them in
`tools/rom_sweep/roms/` (see `tools/rom_sweep/`).

## Running

- jutari:  Julia 1.10+, then `cd jutari && julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'`.
- jaxtari: Python 3.12, then `cd jaxtari && pip install -e . && pytest -n 0` (FASTHARD tests:
  `tests/test_fast_stage*.py`, `tests/test_fast_paddle.py`; they build cached eager references
  on the first run, which takes hours).
- Gradient-calibration study: `tools/p1_gradient_calibration/run_all.sh`, `run_boundary.sh`,
  `run_joystick.sh`; scoring with `analyze.py`, `contexts.py`; figure with `plot_study.py`.
- The xitari reference needs two small patches before building `tools/trace_dump`:
  `tools/xitari_conformance_seed.patch` (deterministic Superchip-RAM seed) and
  `tools/xitari_bus_trace_hook.patch` (bus-trace hook); `git apply` both in the xitari
  checkout, then `make` there and in `tools/`.

Released under the MIT License upon publication.
README
echo "  written"

# --- 5. leak scan (FAIL if any identifier survives), then zip ---
step "5/5 leak scan + zip"
# A real cluster-home leak (/cluster/maier) is caught by \bmaier\b; the repo's own
# tools/cluster/ dir and the generic /cluster/<user> placeholder are not identity.
# Hostnames are caught by \blme[0-9]+\b.
HITS=$(grep -rIinE 'andreas|akmaier|\bmaier\b|siqi|fau\.de|erlangen|/Users/|/home/[a-z]|\blme[0-9]+\b|\bLME\b|UnderstandingVCS|claude\.ai/code|Co-Authored' "$STAGE" || true)
if [[ -n "$HITS" ]]; then
    echo "FATAL: identity strings still present in the export:"; echo "$HITS" | head -40
    echo "(zip NOT written)"; exit 1
fi
echo "  leak scan CLEAN (no author/handle/host/path identifiers)"

rm -f "$OUT"
( cd "$STAGE" && zip -rqX "$OUT" . )
echo
echo "wrote $OUT"
echo "  size:  $(echo "$(stat -f %z "$OUT")/1048576" | bc -l | cut -c1-5) MB"
echo "  files: $(unzip -l "$OUT" | tail -1 | awk '{print $2}')"
echo "  top-level:"; unzip -l "$OUT" | awk 'NR>3{print $4}' | sed '/^$/d' | cut -d/ -f1 | sort -u | sed 's/^/    /'

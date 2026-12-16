# Paper 2 regression check: the battery re-run on the 6 core games at `6560fe81`

**Question.** The Paper 2 records come from the 44-game battery at `56e3a03` (2026-10-26,
cluster jobs 780453/780454). Since then, two commits changed jutari code that the runners use:
the exact STE join `hard + (soft - sg(soft))` (`52e8ac5e`) and the relaxed-CPU hook
(`48670207`); both touch `jutari/src/cpu/M6502.jl`, `jutari/src/diff/SoftStep.jl` and
`jutari/src/diff/SoftSystem.jl`. Do the records still come out the same?

**Answer (run 2026-12-11).** No number reported in the paper changes.

- All 31 runners were re-run on the 6 core games (pong, breakout, space_invaders, seaquest,
  ms_pacman, qbert) at `6560fe81`, and all 263 committed per-game records were compared:
  - **145** are identical, both the JSON and the sibling `.npz` arrays;
  - **107** differ only by floating-point rounding: every difference is below 1e-6, and 92 of
    them are at most 1e-12;
  - **11** differ more, all explained below.
- The aggregates regenerated from these records change no value at 3 decimals:
  - all-regime gap **0.324**, 95% CI [0.297, 0.351];
  - position gap **0.338**, 95% CI [0.293, 0.383];
  - every leaderboard row unchanged at 4 decimals.

No commit between `6560fe81` and this file changes `jutari/` or `tools/`, so the result also
holds for the code at this commit.

Follow-up checks on 2026-12-15: the frame-105 streams are unchanged (44/44); the optional
end-to-end gradient check did not finish within 24 h. See [Follow-up checks](#follow-up-checks-2026-12-15).

## What was run

1. **Checkout.** A separate git worktree at `6560fe81`.
   - Julia 1.12.6. The packages were resolved fresh within the `jutari/Project.toml` bounds:
     Zygote 0.7.22, JSON 1.13.4, ChainRulesCore 1.26.10. The battery's exact package versions
     are not recorded, since `jutari/Manifest.toml` is not committed.
2. **Runs.** [`p2_regress.sbatch`](p2_regress.sbatch) ran the runners in
   [`p2_regress_runners.txt`](p2_regress_runners.txt) with their default settings and
   `--game <g>`.
   - pong ran first as a pilot (job 783780); the other five ran as an array, two at a time
     (job 783794). Pong ran on one compute node, the other five on another.
   - All 186 runner runs exited with 0.
   - Each runner took 2-8 min (na_audit a few seconds), each game 12-16 min on 8 cores (pong:
     82 core-min), and the peak memory was 1.2 GB per runner process.
   - The committed `p2_regress.sbatch` is the script that ran, with the site paths replaced by
     variables.
3. **Records.** `p2_regress_compare.py records` compared every committed per-game record of
   the 6 games with the re-run one. One row per record is in
   [`p2_regress_records.csv`](p2_regress_records.csv).
4. **Aggregates.**
   - First, a copy of `6560fe81` was made that holds the re-run records of the 6 games and the
     committed records of the other 38. The combined and `*summary*` files, which the
     single-game runs overwrite, were reset to the committed versions.
   - In that copy, `compare/leaderboard.py`, `compare/uncertainty.py`,
     `compare/position_bootstrap.py` and `compare/faithful_demo.py` were run (Python 3.11.8,
     numpy 1.26.4; the cluster's compute nodes have no numpy).
   - Then `p2_regress_compare.py aggregates` compared the outputs with the committed ones.

## Records per game

| game | records | identical | rounding only (< 1e-6) | larger difference |
|---|---|---|---|---|
| pong | 44 | 44 | 0 | 0 |
| breakout | 44 | 19 | 23 | 2 |
| space_invaders | 44 | 18 | 24 | 2 |
| seaquest | 44 | 25 | 16 | 3 |
| ms_pacman | 43 | 17 | 23 | 3 |
| qbert | 44 | 22 | 21 | 1 |
| **total** | **263** | **145** | **107** | **11** |

## The 11 larger differences

| record | what differs | effect |
|---|---|---|
| `kernelshap_ms_pacman_content`, `kernelshap_space_invaders_content` | `extra.output_note` prints a completeness residual into prose: "residual 0.0" is now "residual 2.8e-14"; all numeric differences are at most 3.3e-12 | none |
| `activation_patching_seaquest` | `extra.triad.S_note` prints `+0.0` as `+-0.0` | none |
| `A4_qbert` | F 0.04871 → 0.04812 (S and M unchanged). A4 ranks cell couplings (Spearman), and rounding-level differences reorder near-ties | A4's mean F over its 36 games moves by 1.6e-5 |
| `A5_breakout`, `A5_seaquest` | the per-region clock-variance fractions, by up to 8.5e-4 (record value 0.8143 → 0.8141 and 0.6944 → 0.6945) | leaderboard row unchanged at 4 decimals |
| `logit_lens_breakout`, `logit_lens_space_invaders` | F changes by 1.8e-6 and 3e-7; the tuned lens is an iterative fit | none at 4 decimals |
| `dictionaries_ms_pacman`, `dictionaries_seaquest` | the second dictionary size of the sweep (`by_rank[1]`) converges slightly differently. In seaquest, one of its atoms is now labelled `clock` instead of none | record value unchanged |
| `sae_ms_pacman` | one point of the sparsity sweep (`sweep.grid[2]`): held-out FVE 0.8501 → 0.8496, mean L0 2.26 → 2.27 | record value unchanged (0.818) |

The `A7_dimred` records of the five non-pong games are in the rounding-only group, but their
`pca_loadings` arrays differ by up to 2. This is not a change in the result.
- Almost all of the differing loadings belong to components with variance around 1e-33. These
  are directions in which the data do not vary at all, so any orthonormal basis for them is
  equally valid.
- One component in ms_pacman flipped sign.
- Variance explained and all A7 scores are identical.

## Aggregates

- **`leaderboard.json`.**
  - Every row is the same at 4 decimals.
  - One value differs: `phase_rollups.phaseA_kording.plausibility_proxy_mean` 0.6688 → 0.6687
    (0.669 at 3 decimals either way).
  - Each row's `commits` field reads `56e3a03;6560fe81`, because the re-run records carry the
    new commit.
- **`leaderboard_ci.json`, `position_bootstrap.json`, `faithful_demo.json`.** Every numeric
  value is identical.

## Notes

- **Pong is bit-identical, the other five drift at the rounding level.** They ran on different
  compute nodes. The check does not separate whether the drift comes from the node or from the
  STE join; a run of `56e3a03` on the same node would tell. At the paper's precision it makes no
  difference either way.
- **The known A3_tuning qbert case did not appear.** This is the tie-order case in
  `bug_fix_log.md`, 2026-10-26.
- **Combined and summary files are overwritten.** The runners also rewrite them (e.g.
  `A1_connectomics.json`, `*_core_summary.json`, `phaseB_attribution/na_audit.md`) with
  single-game versions. Reset them before regenerating the aggregates.
- **`tools/cluster/xai_array_jl.sbatch` does not fit this check.**
  - It takes one runner per submission.
  - It passes `--shard`, which most runners ignore: every array task would run all core games
    and write the same files.

## Follow-up checks, 2026-12-15

The Paper 2 plan lists two more checks for this regression: the frame-105 stream check and an
optional end-to-end gradient spot check.

### Frame-105 streams: 44/44 unchanged

- **Question.** [`p2_stream_check.md`](p2_stream_check.md) (commit `9103eb8e`) shows that
  jutari and xitari agree on RAM and screen at every frame 0-105 of the 44 scored games. Does
  this still hold after the jutari changes?
- **What was compared.** Only that table was committed, not the xitari dumps behind it. xitari
  is the fixed reference, so jutari was compared with itself: `p2_stream_dump.jl` dumped the 44
  streams at `9103eb8e` and at `f6987a03`, and the files were compared byte for byte.
- **Result** (cluster job 784682, 2 min). All 44 games are identical: the RAM and screen of
  every frame (`<game>.jutari.bin`) and the effective actions (`<game>.actions.txt`). Only the
  ROM path in `<game>.meta.json` differs, because the two checkouts are in different folders.
- So the 44/44 table still holds at `f6987a03`. No commit between `f6987a03` and this one
  changes `jutari/` or the dump script.

```bash
# in a worktree at 9103eb8e (ROM links as in Reproduce below) and in the checkout under test:
julia --project=jutari tools/xai_study/repro/p2_stream_dump.jl --out <dir>/old   # resp. <dir>/new
cmp <dir>/old/<game>.jutari.bin <dir>/new/<game>.jutari.bin   # and <game>.actions.txt, per game
```

### End-to-end gradient spot check (optional): not completed

- **What.** `e2e_gradient.jl --game pong` at `f6987a03`. This arm runs the soft CPU
  (`jutari/src/diff/`) through every instruction of the 15-frame horizon, the code that the
  STE join and the relaxed-CPU hook changed. The goal was to compare its maps with the 4
  committed pong `e2e_*` records.
- **Outcome.** Cluster job 784683 (1 core, 8 GB, qos `miti`, node lme51) reached the 24 h
  limit between chunk 451 and 501 of 510 (about 485 at the measured pace). The script writes
  nothing until every chunk is done, so there was nothing to compare. The check was not
  repeated, since the plan marks it optional.
- **Cost.** The time per 50 chunks kept growing: 15, 40, 71, 105, 135, 166, 202, 231 and 266 min
  (read from the log every 5 min). Memory stayed at about 1 GB. Extrapolated, the whole run
  needs about 27 h. The committed pong records (run at `3d9f8be`) report `backward_seconds`
  66,264 (18.4 h). The cause of the difference (node, load or code) is not known.
- **To run it** the job needs more than 24 h (qos `miti48`, which this account does not have;
  users cannot raise a running job's limit) or a resume option in `e2e_gradient.jl`.
  `p2_regress_compare.py records` skips `e2e_*` records; comparing them needs a switch that
  selects them and ignores `backward_seconds`.

## Reproduce

```bash
git worktree add --detach ../p2_regress <commit>    # a separate checkout: the runners overwrite out/
cd ../p2_regress
ln -s <main>/tools/rom_sweep/roms tools/rom_sweep/roms    # ROMs, gitignored (the 2026-12-11 run
mkdir -p xitari && ln -s <main>/xitari/roms xitari/roms  # also linked xitari/roms)
cp <main>/jutari/Manifest.toml jutari/                    # optional: same package versions
mkdir -p results/slurm
sbatch --export=ALL,GAME=pong tools/xai_study/repro/p2_regress.sbatch
GAMES="breakout space_invaders seaquest ms_pacman qbert" \
  sbatch --export=ALL --array=0-4%2 tools/xai_study/repro/p2_regress.sbatch
python3 tools/xai_study/repro/p2_regress_compare.py records . \
  pong breakout space_invaders seaquest ms_pacman qbert --csv p2_regress_records.csv
# reset everything under out/ that is not a per-game record of these games, then:
for s in leaderboard uncertainty position_bootstrap faithful_demo; do
  python3 tools/xai_study/compare/$s.py; done
python3 tools/xai_study/repro/p2_regress_compare.py aggregates .
```

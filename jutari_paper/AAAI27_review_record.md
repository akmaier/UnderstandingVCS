# AAAI-27 review record (Paper 1: the differentiable VCS substrate)

The jutari/jaxtari substrate paper was submitted to AAAI-27 and rejected on 2026-12-01.
It is being revised for TMLR. This file records what the review round said, which
points were right and led to changes, and where the final decision rests on
statements that do not match the record. It explains several changes in the
repository history after October 2026.

Review texts are confidential and are not reproduced. All claims below are
paraphrased; reviewers are identified by their anonymous OpenReview IDs. Results of
the companion XAI study (Paper 2, unpublished) are not reported here.

## Timeline

| Date | Event |
|---|---|
| Jul–Aug 2026 | AI review and five reviews posted |
| Oct 2026 | Author responses (one per review, ≤1,500 characters each) |
| 2026-11-10 | Senior PC meta-review: "lean towards weak reject" |
| 2026-11-17 | Area Chair recommendation: agrees with the SPC |
| 2026-12-01 | Program Chairs' decision: reject |

Ratings (1–10): sMEZ 4, n5Pb 5, dHb1 3 → 4 after the rebuttal, eArQ 5, nEzx 6.
Final mean 4.8.

## Criticism we accepted, and what changed

Most criticism was correct and has been acted on in the TMLR version
(`jutari_paper/tmlr/`).

| Point (reviewers) | Change |
|---|---|
| The paper called surrogate gradients "ground-truth gradients", which suggests they are the reference (sMEZ, dHb1, nEzx, AI) | Ground truth is now defined as exact intervention on the hard machine; every gradient (naive, STE, sampler, leaky) is a method under test |
| The XAI evidence is one qualitative scene (all) | New study inside Paper 1: surrogate gradients scored against exact interventions over many Space Invaders scenes and RAM→RAM dependencies over 1–64 frames in 10 games (30 scenes) (`tools/p1_gradient_calibration/`) |
| Theorem 2: missing coupling of α and T; "forward-exact for small T" overstated (sMEZ, AI) | Finite-parameter exactness proved by rounding (Proposition: α ≥ 6, T ≤ 0.14); limit theorem kept separate |
| Relaxed opcode dispatch not fully defined (AI) | Stated that the relaxed variant runs hard dispatch |
| Shipped jaxtari screen sweep said 62/64; long-horizon file stale; ROM manifest without hashes (nEzx) | The reviewer was right: the files were stale. Sweep re-run (64/64), long-horizon re-run, SHA-256 manifest `tools/rom_sweep/rom_sha256.txt`, opcode coverage `results_opcode_coverage.md` |
| Conformance protocol not in the main text (nEzx, AI) | Boot, frame windows, action stream and claim scope ("exact on the tested trajectories") moved to the main text |
| Too much space on agent-assisted development; authors' own contribution unclear (dHb1, eArQ, nEzx, AI) | Reduced to "active development time"; authors' contributions stated |
| Execution modes used without definition (AI) | Execution-mode table (hard, soft-STE, full, naive, sampler, leaky) |
| Tracr/InterpBench comparison missing (AI) | Added |
| Minor: audio in Fig. 1, Fig. 4 label, Gumbel wording, throughput setup, xitari `time(NULL)` seed (AI) | All fixed; xitari seed patch shipped (`tools/xitari_conformance_seed.patch`) |

A review comment also exposed one of our own gaps: before October 2026 the SOFT
step was not a full-system step, so "every gradient is taken on the true
trajectory" was not yet true for all paths. It was fixed before the rebuttal
(full-system SOFT-STE; soft == hard on 64/64 jutari and 9/9 tested jaxtari ROMs).
See `bug_fix_log.md`.

## Statements in the decision that do not match the record

The meta-review is the basis of the decision. Four of its statements do not
match what the authors can see on OpenReview or what the submission contains.

1. **"Three reviewers replied to the rebuttal."** The forum visible to the authors
   has 16 notes: 5 reviews, the AI review, 5 author responses, a PC phase update,
   the meta-review, the AC recommendation and the decision. No reviewer replied to
   any author response. If the replies happened in a reviewer-only discussion, the
   authors could not see or answer them.
2. **"The reviewer who pressed hardest on circularity accepted the answer and
   raised their score."** One reviewer (dHb1) raised 3 → 4, which is still a reject
   score. The reviewer who named the "circularity risk" explicitly (nEzx) kept a 6,
   above the acceptance bar. "None moved to accept" leaves out that one reviewer
   was already there.
3. **The withheld follow-up results came "with no protocol".** The author responses
   gave the protocol: exact intervention on the hard map as the reference, and a
   faithfulness score defined as agreement with the exact effect size, scaled from
   chance (0) to exact (1), with 95% confidence intervals. That results from
   unpublished work cannot be fully assessed is fair; that no protocol was given is
   not.
4. **Robustness to relaxation and sampler choices "undemonstrated".** The submission
   compared naive and sampler gradients (Fig. 5), STE and soft rules, and the
   relaxation parameters α and T (Suppl. Sec. 3–4). This evidence was limited, but
   it was not absent.

One meta-review point was accurate: long dependency chains were untested. The new
RAM-horizon study addresses exactly that.

The authors did not appeal. The paper moved to TMLR, whose open review process
publishes reviews, responses and decisions.

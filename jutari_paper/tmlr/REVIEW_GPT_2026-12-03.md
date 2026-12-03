# ChatGPT consistency read-through of main.pdf (2026-12-03) — work list

ChatGPT said:

The headline results are largely consistent, but there are substantive problems in the exactness arguments, the descriptions of gradient propagation, and several experimental protocols. I checked all 32 pages, including the rendered figures, tables, references, and PDF metadata. Page numbers below are the printed page numbers in 
main(1).pdf
.

The list distinguishes definite contradictions from statements that need clarification to make the reported results interpretable.

Correctness and mathematical consistency

Appendix D, “Delayed divergence,” p. 27 — divergence is reported inside the guaranteed exact region. Quote: “2365 (approximately 40 seconds) at 
𝑇
≤
0.1444
T≤0.1444.” This statement is for 
𝛼
=
20
α=20, so the inequality includes 
𝑇
≤
0.14
T≤0.14, where Propositions 1 and 2 guarantee exact execution. Minimal fix: give the actual tested temperature or bounded interval. If the intended value is 
𝑇
=
0.1444
T=0.1444, replace “
≤
≤” with “
=
=”; verify this against the experiment.

Appendix B, Theorem 3 proof, p. 20; Eq. (4), p. 5 — the floating-point exactness proof has a gap. Quotes: “This equality holds for every value of 
𝑠
𝑗
s
j
	​

” and “The STE join likewise returns the hard integer value.” The algebraic identity 
𝑠
+
(
ℎ
−
𝑠
)
=
ℎ
s+(h−s)=h is not unconditional in float32 merely because 
ℎ
h is exactly representable. For example, float32 
ℎ
=
1
,
 
𝑠
=
−
0.3
h=1, s=−0.3 produces 
0.99999994
0.99999994 in the stated operation order. This challenges the proof, not necessarily the tested implementation. Minimal fix: specify a custom derivative whose forward operation explicitly returns the hard value, or prove the additional properties of reachable soft values that make the implemented arithmetic exact.

Appendix A, Eq. (20), p. 19 — the relaxed-read formula does not provide the claimed address gradient. Quote: “the address carries a nonzero gradient for 
𝑇
>
0
T>0.” The displayed weights 
𝑤
𝑘
∝
𝑒
−
∣
𝑘
∣
/
𝑇
w
k
	​

∝e
−∣k∣/T
 do not depend on 
𝑎
a; the address appears only in the discrete index 
𝑟
𝑎
+
𝑘
r
a+k
	​

. Minimal fix: define weights over fixed memory indices, such as 
𝑤
𝑖
(
𝑎
)
∝
𝑒
−
∣
𝑖
−
𝑎
∣
/
𝑇
w
i
	​

(a)∝e
−∣i−a∣/T
, and specify the continuous-address/backward convention. Change “a nonzero gradient” to “can carry a nonzero gradient,” since constant memory still gives zero.

§3.1, pp. 4–5; Tables 2 and 4, pp. 5 and 19; Appendix D, p. 25 — FULL’s backward rule is unresolved. Quotes: “without STE, rounding their results to integers” and “retaining a useful relaxation gradient.” Ordinary differentiation through rounding does not preserve the unrounded derivative, yet the tables label FULL’s backward rule “Relaxed.” Minimal fix: state whether gradients come from an unrounded auxiliary computation or a custom derivative through rounding. If rounding itself uses a straight-through rule, distinguish that from the final SOFT-STE state correction.

§3.1, p. 6; Appendix C and Figure 7, pp. 23–24 — screen gradients are conflated with full-system SOFT-STE. Quotes: “sprite colours, graphics bits, and priority compositing” and “The forward render in this STE gradient experiment remains the exact hard one (Theorem 3).” Elsewhere, full-system SOFT-STE explicitly gives no gradient to devices or the frame buffer. The rendering examples therefore require a separate differentiable path. Minimal fix: identify these as standalone rendering/sampler experiments, define their backward path, and explain their forward exactness separately from the full-system theorem.

Appendix C, Eq. (40), p. 23, and Figure 7, p. 24 — the equation does not explain the displayed gradient image. Quote: “This produces a dipole at the two sprite placements.” Equation (40) differentiates a scalar position; obtaining a screen derivative also requires a renderer Jacobian. A difference between two complete sprite images instead corresponds to blending rendered alternatives. Minimal fix: supply the renderer chain rule, or write the image-mixture derivative if that is what was implemented. Rename the position variable 
𝑝
𝑐
pc, which already denotes the CPU program counter.

§6, p. 9, versus §9.2, p. 13 — the approximation claim excludes acknowledged implementation limitations. Quote: “The only approximation is the first-order composition of interior and decision effects.” The results also identify I/O-first misses and “unsupported decision kinds,” which are coverage limitations beyond first-order composition. Minimal fix: qualify the sentence with “For the supported operations and decision kinds,” and state the I/O treatment and unsupported cases. Ensure the exactness condition surrounding Eq. (11) includes any required fixed I/O outcomes.

§10, p. 14 — the “only indices” account is outdated. Quote: “only discrete indices need a sampler or a boundary term.” Section 6 explicitly says that shifts, masks, and other integer operations also block value gradients, motivating exact difference propagation. Minimal fix: remove “only” and mention exact differences for integer value operations alongside samplers or boundary terms for discrete selections.

Table 6 caption, p. 28, versus abstract, p. 1; §7, p. 10; Appendix E, p. 27 — the RAM conformance input protocol disagrees. Quote: “30 NOOP frames for RAM.” The other descriptions say the RAM and pixel windows follow a fixed action stream. These describe different tests behind the same 64/64 claim. Minimal fix: correct the caption if RAM used the fixed stream; otherwise distinguish the RAM and pixel input protocols consistently throughout.

Appendix E, “Opcode coverage,” p. 27 — frames are called steps. Quote: “boot plus 3,600 steps covers 135/151 in 1.21 billion.” Sections 7 and F explicitly define a step as one CPU instruction, while the corresponding long-horizon experiment uses 3,600 frames. Minimal fix: replace “steps” with “frames,” if that is the intended experiment. In the following paragraph, specify “60 times the screen conformance window,” since the RAM window is only 30 frames.

Experimental claims, definitions, and numerical reporting

§9.1, p. 12; Table 3, p. 14; Figure 6, p. 15 — the main score aggregation is unspecified. Quotes: “At each scene and horizon” and “Scores pool 30 scenes.” Summing counts before division, averaging scene-level percentages, and taking unions of RAM pairs give different results. The repeated-context experiment explicitly uses unions, making the omission particularly consequential. Minimal fix: state the actual aggregation for all four metrics, including whether scene identity is retained. If microaveraging is used, specify counts over 
(
scene
,
𝑜
,
𝑢
)
(scene,o,u) triples.

§9.1–9.2, pp. 12–13 — the joystick baseline and evaluated subset need definitions. Quotes: “SOFT-STE-style interior” and “the eight joystick games.” Ordinary full-system SOFT-STE treats device reads as constants, so nonzero joystick gradients require a modified construction. The eight games are also not named. Minimal fix: identify the subset and explain where joystick-bit perturbations enter, how a held direction affects repeated reads, and how the joystick “one-sided variant” is formed. This is necessary to interpret the abstract’s 88.5% versus 12.9% comparison.

§9.2, p. 12 — two comparators are insufficiently specified. Quotes: “a softmax window over neighbouring cells” and “a tangent-based interior with one-sided address differences.” Neither the window size and boundary convention nor the one-sided difference rule is defined elsewhere. Minimal fix: provide the window radius and edge/wrap handling, plus a short formula or precise definition for the one-sided interior. Explicitly distinguish this 
𝑇
=
1
T=1 address-relaxation baseline from FULL/LEAKY.

§8, p. 10; Appendix B, p. 21 — “uncorrected” handler equality is ambiguous. Quote: “zero uncorrected soft-handler disagreements in CPU registers or RAM.” Equation (3) generally produces a fractional branch PC at finite sharpness. Equality could follow from the chosen float32 saturation setting or an internal cast/join, but the test description does not say. Minimal fix: report the tested 
𝛼
,
𝑇
α,T and define whether “uncorrected” means before the final state join only, whether local hardening remains, and whether PC is included.

§4, Eq. (5), p. 7; Appendix B, Eq. (25), p. 21 — the bound reuses the wrong transition notation. Quote: 
∥
Φ
𝑆
𝑇
,
𝛼
(
𝑥
)
−
Φ
𝐻
(
𝑥
)
∥
∞
∥Φ
S
T,α
	​

(x)−Φ
H
	​

(x)∥
∞
	​

. Previously, 
Φ
𝑆
Φ
S
	​

 denotes the complete forward-exact SOFT-STE map; here the expression denotes local, unrounded FULL branch/read deviations. Minimal fix: use a distinct local-deviation symbol, such as the existing 
𝛿
s
t
e
p
δ
step
	​

 in Eq. (32), and preserve 
Φ
𝑆
Φ
S
	​

 for the full-system SOFT-STE transition.

§10, p. 14 — the shortened method description over-attributes the recall improvement to boundary terms. Quote: “Adding decision boundary terms recovers most dependencies.” The one-sided interior + boundary variant reaches only 45.5% and 43.4% recall at the endpoint horizons. The majority result belongs to exact differences + boundary. Minimal fix: use that full method name and retain “measured” or “in the pooled study.”

§5, p. 8; Appendices C–D, pp. 23 and 25 — gradient quality is asserted more strongly than demonstrated. Quotes: “where selected-value gradients are valid” and “retaining a useful relaxation gradient.” Available or nonzero derivatives do not establish faithful finite-intervention effects; the paper’s own evaluation makes that distinction. FULL’s attribution quality is not systematically scored. Minimal fix: describe “conditional surrogate sensitivities” and “nonzero relaxation gradients,” reserving validity or usefulness claims for the effects actually checked against interventions.

§5, p. 8 — the scoring claim covers more methods and metrics than the results show. Quote: “Every method is scored,” followed by naive gradients, SOFT-STE, the sampler, relaxed gradients, and boundary terms. Table 3 evaluates a particular subset; the sampler receives different sign/support checks, and FULL/LEAKY do not receive the same quantitative scoring. Minimal fix: distinguish the common evaluation principle from the methods actually scored in §9, and identify the separate qualitative/sampler evaluations.

§9.2, cost paragraph, p. 14; abstract, p. 1 — the 8.6× cost ratio lacks an experimental scope. Quote: “The cost study records 10,052,926 instructions … over 30 scenes.” The horizon or aggregation is not given, so the reader cannot tell whether 8.6× applies to 
𝐻
=
64
H=64, all horizons together, or another workload. The 843 s and 14,151 s interior timings also lack a local hardware/backend specification. Minimal fix: state the horizon, timing platform, and aggregation, then qualify the headline ratio accordingly. The reported ratio’s arithmetic is consistent.

§9.2, p. 13 — the remaining-miss audit lacks a reproducible sampling and classification rule. Quotes: “8 sampled causes per scene” and “None remain unexplained.” The selection procedure and the rule assigning misses to the reported categories are not described; “I/O read deciding first” and “unsupported decision kinds” are not operationally defined. Minimal fix: add the sampling rule or seed and concise category definitions, including how overlapping explanations are resolved.

§1, p. 2; §9.2, p. 14; §10, pp. 15–16 — the 352M-instructions/s prototype result has much less supporting protocol than the other throughput results. Quote: “already bit-exact … and reaches 352M instructions/s.” The A6000 and batch size are given, but the benchmark game/trace length, statistic, and validation extent are not. Minimal fix: add these details in Appendix F and specify which state components were compared. Retain the existing qualification that rendering and flip rollouts are still being added.

§8.1, p. 10, versus Table 1, p. 4 — the source-line total is stale. Quote: “∼18,700 source lines.” Table 1 reports 8,585 and 12,838, totaling 21,423. Minimal fix: update the prose to approximately 21,400, or identify the earlier revision/subset represented by 18,700.

Appendix H and Table 11, p. 32 — the consolidated settings omit the central evaluation. Quote: “consolidates the fixed settings and relaxation parameters used across the paper’s experiments,” followed by 
𝛼
=
2
,
6
,
20
α=2,6,20. Section 9 uses 
𝛼
=
{
3
,
10
,
30
}
α={3,10,30}, address-relaxation 
𝑇
=
1
T=1, four horizons, and four intervention magnitudes, none of which appears there. Minimal fix: add experiment-specific rows for §9, or narrow the table’s stated scope to the parameter illustrations.

Table 11, p. 32, versus Tables 8 and 10, pp. 29 and 31 — the throughput settings are not universal. Quote: “Throughput rollout length: 3,000 CPU instructions.” Full-system replay uses 400 instructions. The batch-size list also omits 
𝑁
=
128
N=128, which appears in Table 8. Minimal fix: separate soft-core and full-system replay settings, include the actual CPU batch sizes, and scope repeat counts by benchmark.

Table 11, p. 32 — an unexplained random-start setting conflicts with the otherwise fixed protocol. Quote: “0–30 random NOOPs (Mnih-style).” The principal experiments use fixed scenes after a specified boot and action stream, without identifying random offsets or a seed. This is an ambiguity rather than proof of inconsistent execution. Minimal fix: name the experiment using this randomization and provide its seed/policy, or remove the row if it is an unused option or older setup.

Appendix F, p. 29, versus §6, p. 10 — the hard-engine description is outdated. Quote: “The jaxtari hard interpreter remains eager and sequential.” Section 6 already reports a jit-compiled GPU implementation of the hard machine, also represented in Table 1. Minimal fix: say “The eager console used for recording remains sequential,” and distinguish it from the newer compiled hard engine.

Appendix F, p. 31 — “flat gradient cost” confuses total runtime with throughput. Quote: “jaxtari replay has flat gradient cost across window lengths.” The surrounding measurements report instructions per second, so the intended claim appears to be roughly constant cost per instruction, not constant total cost as the trace grows. Minimal fix: say “approximately constant per-instruction gradient cost over the tested 100–3,000-instruction windows.”

Figure 10, embedded annotation, p. 26 — active hours are converted to the wrong kind of day. Quote: “137 active h (≈5.7 working days).” The calculation uses 24-hour days; Appendix G correctly calls them “round-the-clock days.” Minimal fix: use “≈5.7 24-hour days,” or specify eight-hour working days and report approximately 17.1.

Figure 4, embedded annotation, p. 6 — a nonzero gradient is labeled zero. Quote: “
𝛼
=
20
α=20: saturated, no gradient.” At the marked 
𝑧
=
0.25
z=0.25, the derivative is approximately 
0.133
0.133, about 0.149 of the 
𝛼
=
6
α=6 derivative. This agrees with Figure 7’s relative peak of 0.15. Minimal fix: replace “no gradient” with “small gradient” or “reduced gradient.”

Introduction, p. 1 — two categorical motivation claims exceed the argument. Quotes: “testing an XAI method on nothing it could get wrong” and “have no independently known mechanism.” Simple models can still receive incorrect explanations, while a specified network’s computation is known even when a validated mechanistic explanation is absent. Section 2 itself discusses known-circuit transformer benchmarks. Minimal fix: describe simple models as offering limited mechanistic complexity and distinguish known computation from an independent reference for explanation faithfulness.

Tables 1, 7, and 8, pp. 4 and 29 — single-environment throughput labels hide different execution regimes. Quotes: “Soft CPU core, 1 env (CPU)” with 1,178, and 
𝑁
=
1
N=1 with 30,200. Appendix F explains that these are eager single-instruction execution and a compiled rollout, respectively, but the tables alone look inconsistent. Minimal fix: label the former “eager, single-instruction” and the latter “compiled rollout.”

Table 7, p. 29, versus Appendix F, p. 31 — the precise GPU summary lacks provenance. Quotes: “3,119,115” and “3,117,908 ± 2,871.” These values are compatible with different measurements, but the first does not specify its device or statistic. Minimal fix: use the detailed mean in the summary, or label the separate device/run/statistic behind 3,119,115.

§9.2, p. 13 — minor rounding drift in the precision range. Quote: “about 83–85% at longer horizons.” The corresponding values are 85.7%, 84.9%, and 83.1%. Minimal fix: use “83.1–85.7%” or “about 83–86%.”

Terminology, references, redundancy, and editing

Figure 9, embedded panel headings, p. 26 — old mode names remain inside the image. Quotes: “SOFT a=6 T=0.14” and “SOFT a=5.5 T=0.145.” The caption correctly identifies these as FULL and LEAKY. “SOFT” risks suggesting that SOFT-STE’s forward result changes with these parameters. Minimal fix: relabel the panels “FULL (
𝛼
=
6
,
𝑇
=
0.14
α=6,T=0.14)” and “LEAKY (
𝛼
=
5.5
,
𝑇
=
0.145
α=5.5,T=0.145).”

§5, p. 8 — an explicit companion-work reference remains. Quote: “Ranking established attribution methods is left to companion work.” No companion study is identified, and §10 instead presents this as future work. Minimal fix: replace “companion work” with “future work.”

Appendix F, p. 31 — Table 10 is cited for a result it does not contain. Quote: “
𝐵
=
4096
B=4096 gradients exceed 48 GB (Table 10).” The table contains only 
𝐵
=
256
B=256 and 
𝐵
=
1024
B=1024, and its memory column gives GPU capacity. The same page also says “below, Table 10,” although the table is above. Minimal fix: add an out-of-memory note/row for 4096 or remove that table citation; remove “below” from the other reference.

§4, pp. 7–8, and Appendix B, pp. 20–22 — identical results receive new theorem numbers. Quotes: “Theorem 1 (Exact forward equivalence)” and “Theorem 3 (Exact forward equivalence).” The same duplication occurs for Theorems 2/4, Propositions 1/2, and Assumptions 1/2. All references exist, but the second numbering makes restatements look like additional results. Minimal fix: use “Theorem 1 (restated)” or “Proof of Theorem 1,” preserve the original numbering, and update appendix references.

Appendix A, pp. 18–19, versus §3.1, pp. 4–6 — the setup and mode table are substantially duplicated. Quote: “STE(soft, hard) = soft + sg(hard − soft)” appears as both Eqs. (4) and (19); the read, selection, and branch equations are also repeated. Table 4 largely duplicates Table 2. Minimal fix: refer back to the main definitions and mode table, retaining the appendix’s additional relaxed-read definition, assumptions, and numerical scope.

Appendix D, “Choosing 
𝛼
α and 
𝑇
T,” p. 24 — the exactness derivation is repeated again. Quote: “Proposition 2 gives program-independent sufficient conditions.” The paragraph repeats the 202.2 branch bound, 0.40 read bound, and 0.1443 threshold already derived in Appendix B and summarized in §4. Minimal fix: replace it with a short reference to the proposition and proceed to the empirical measurements.

§8, p. 10, and Appendix B, p. 21 — handler-validation results are repeated nearly verbatim. Quote: “jax.grad through 100 full-system steps reaches ROM bytes.” The 64-ROM/3,000-instruction and nine-ROM/1,500-instruction results also recur. The appendix adds useful ROM names and bug details. Minimal fix: retain that detailed evidence in Appendix B and shorten the main passage to the counts, zero-disagreement result, and appendix reference.

§7, p. 10; Appendix E, p. 27; Table 6, p. 28 — the conformance protocol is repeatedly restated. Quote: “The conformance protocol uses the standard ALE boot … followed by a fixed action stream.” Boot, action stream, both frame windows, and the finite-test qualification appear in all three places. Minimal fix: after resolving item 9, make Appendix E refer to §7 and retain its new opcode-coverage, long-horizon, and determinism information.

§10, p. 14, and Appendix G, pp. 31–32 — development-time material can be shortened. Quotes: “Active development took about 137 hours” and “including travel without reliable internet access.” The estimate is already given in §8.1, Figure 10, and Appendix G; the travel aside adds no reproducibility information. Minimal fix: remove the repeated estimate from the discussion and delete the travel aside. The latter is unnecessary personal context, although it does not identify an author.

Appendix C, p. 23 — the announced parameter study is broader than the presented one. Quote: “illustrate how 
𝛼
α and 
𝑇
T affect surrogate gradients.” This appendix presents only the 
𝛼
α gradient sweep. Figure 3’s 
𝑇
T sweep shows averaged forward occupancy, not gradient measurements. Minimal fix: change the phrase to “how 
𝛼
α affects surrogate gradients,” unless an actual temperature-gradient result is added or referenced.

Appendix C, p. 23, and Figure 7, p. 24 — the magnitude description does not match the color map. Quote: “Intensity denotes magnitude.” The rendered map is white near zero and dark red/blue at larger magnitudes, so the weakest sprites look brightest. Minimal fix: say “color saturation denotes magnitude” and explain the black masked background, or use opacity proportional to absolute magnitude.

Introduction, pp. 1–2 — the CPU model is named inconsistently. Quote: “The MOS 6502 is the CPU at the heart of the Atari 2600 VCS.” Elsewhere, including Figure 1 and §2.2, it is correctly identified as a 6507 with a 6502 core. Minimal fix: say that the MOS 6502 architecture underlies the VCS’s 6507 CPU.

§9.2, p. 13 — the disassembly addresses ambiguously identify branches or block starts. Quotes: “Freeway’s branch at $F441, LDA $E6; BNE” and “Space Invaders’ branch at $F524, LDA $CA; LSR A; BCC.” The first displayed instruction is not the branch, so it is unclear which instruction the address labels. Minimal fix: explicitly identify the branch PC and mark preceding instructions as context, or label the address as the block’s beginning. The PDF alone does not establish that the addresses themselves are wrong.

§6, pp. 9–10 — two citations are grammatically stranded. Quotes: “boundary contribution Li et al. (2018)” and “one emulator per thread Dalton et al. (2020).” Minimal fix: use parenthetical citations: “boundary contribution (Li et al., 2018)” and “one emulator per thread (Dalton et al., 2020).”

Checks that did not reveal a problem

The abstract’s SOFT-STE recall, precision, and sign ranges agree with Table 3 and the intermediate-horizon prose. The exact-differences endpoint results and the 88.5% versus 12.9% joystick comparison also agree. The scene counts reconcile, including the 71-scene probe and its 36/31/4 partition. The short-window 64/64 results are explicitly distinguished from the longer-window 63/64 RAM and 62/64 pixel results; those are not contradictory.

I found no reference to a nonexistent “supplement.” All explicitly named sections, figures, tables, and formal results exist, subject to the support and numbering issues above. The only occurrence of “ground truth” is in a bibliography title, not a claim about the manuscript’s gradients. The current abstract and conclusion correctly foreground the 30-scene/10-game study; the older single-scene demonstration is explicitly labeled a proof of concept.

I found no direct anonymity leak: the author metadata are blank, there are no acknowledgements or identifying author statements, and the external URLs point to cited third-party projects. Visual inspection found no unresolved ??, literal LaTeX commands, or clear broken equation rendering.


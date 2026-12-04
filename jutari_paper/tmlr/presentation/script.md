# Speaker Script

A ~6-minute narrated walkthrough of the paper and supplement, in the first-person
plural, matching the paper's voice. Each block is one timeline segment, keyed as
`## Slide N` (N is the timeline order, not the beamer page). Segments 5, 6, and 8
are gameplay or animation clips. Their narration guides the viewer through the
moving footage. The fifteen segment durations total 360 seconds.
Scientific content follows the manuscript, especially Sections 6 and 9 and Table 3.

**TTS authoring rules (Chatterbox).** No LaTeX is read out. Every symbol is
paraphrased in English, because the synthesiser cannot read math. Sentences stay
under roughly twenty words. No dashes, semicolons, or colons in the spoken text.
Numbers are written as words. `tts_chatterbox.py` synthesises one sentence at a
time, so clean periods give clean audio. The headings are production cues and
are not spoken.

## Slide 1 — Title (12 s)

We present a differentiable Atari Video Computer System. We use its known mechanism to test explanations. Our question is whether gradient predictions match actual interventions.

## Slide 2 — Motivation (18 s)

We need a complex system with a known mechanism to verify explanations. Knowing the implementation lets us inspect how an effect occurs. Exact interventions tell us whether the predicted effect happens. We combine these checks in a working computer running real game programs.

## Slide 3 — The Atari VCS (17 s)

The Atari connects a processor, memory, a graphics chip, and a cartridge through a shared bus. Game code controls both computation and display timing. This creates dependencies across instructions, memory accesses, and pixels. We reproduce the full machine state.

## Slide 4 — Two independent ports (20 s)

We built two independent ports called jutari and jaxtari. Jutari uses Julia and Zygote. Jaxtari uses JAX. We compare both with the xitari reference. Both match memory and screen exactly across sixty four games in the tested windows. Agreement also checks our experiments.

## Slide 5 — Conformance in one game (18 s)

We first compare one game. Xitari appears on the left and jutari in the middle. The right panel shows their pixel differences. Watch that panel as the game moves. It stays black because corresponding pixels match throughout the displayed sequence.

## Slide 6 — Conformance across both ports (18 s)

We now compare both ports in a grid. The upper row shows jutari and the lower row shows jaxtari. Each row includes xitari and a difference panel. Watch both difference panels while the games run. Both remain black through the displayed comparisons.

## Slide 7 — Soft equals hard (28 s)

We combine the full hard machine with soft surrogates using straight through estimation. The join adds a soft value minus its stopped copy to the hard value. That difference is zero forward, but carries the soft derivative backward. Theorem one proves exact forward execution for reachable states and finite positive relaxation parameters. This guarantees the trajectory, not the accuracy of its gradients.

## Slide 8 — The relaxation animated (22 s)

We now show the underlying relaxation. As alpha increases, watch the branch gate sharpen. As temperature falls, watch the soft selection concentrate on fewer alternatives. These animations show how the soft components change. Our straight through join keeps forward execution exact throughout. Changing the relaxation changes the surrogate, without validating its predictions.

## Slide 9 — Interventions are the reference (23 s)

We change one input or memory value and rerun the hard machine. Everything else starts unchanged. The resulting output difference is our reference. Gradients are predictions under test. We check whether they find an effect, predict its direction, and recover its size. Exact forward execution alone does not establish any of these properties.

## Slide 10 — Why surrogate gradients see little (25 s)

We find three structural blind spots. Branches select instructions through a hard program counter. Computed addresses select memory cells. Integer shifts and masks block value gradients. Consider max pooling. Its gradient reaches the selected input but does not differentiate the choice of winner. Our surrogate similarly follows the recorded path while missing dependencies carried by changed decisions.

## Slide 11 — Interior effects and decision boundaries (35 s)

We propagate exact value differences through operations along the recorded path. This is the interior term. We also identify decisions that would change under a unit intervention. For each changed decision, we restore its recorded state, force the alternative, and run the hard continuation. Its output difference supplies a boundary term. This resembles edge sampling for visibility changes in rendering. We add interior and boundary contributions. Each boundary contribution names the responsible cartridge instruction. This first order construction omits interactions between decision changes.

## Slide 12 — The RAM study (50 s)

We test memory to memory effects in thirty scenes from ten games. Horizons are one, four, sixteen, and sixty four frames. Soft straight through gradients find three percent of dependencies at one frame and one point nine percent at sixty four. Precision is about ninety two percent at these endpoints. Exact differences with boundary terms reach sixty four point seven and fifty nine point five percent recall. Their precision falls to eighty three point one percent at sixty four frames. At one frame, fifty four point nine percent of unit sensitive pairs have both unit effects exactly predicted. We explain every sampled remaining miss. Some respond only to changes of plus or minus sixteen. Others involve nested flips, earlier device read differences, or unsupported decisions.

## Slide 13 — The joystick as a cause (29 s)

We also intervene on the joystick across eight games. At one frame, our method finds eighty eight point five percent of effects. The surrogate finds twelve point nine percent. At sixty four frames, four games yield no surrogate detections because shifts and masks decode the port. We predict the Space Invaders cannon position exactly through sixteen frames in all three scenes. Later wall contact exposes a nested decision.

## Slide 14 — Engines and computational cost (33 s)

Our Jutari hard machine reaches about three point three million instructions per second per processor thread. Jaxtari provides Fast Hard, a compiled and batched full system hard machine. It is bit exact across sixty four tested games. Its processor prototype reaches three hundred fifty two million instructions per second in one graphics processor kernel. We measure this on an R T X A six thousand. Rendering remains in progress. At sixty four frames, boundary rollouts execute eight point six times the intervention oracle instruction count.

## Slide 15 — Conclusion (12 s)

We find precise gradients with substantial blind spots. Exact differences and boundary terms recover most measured dependencies and name responsible code. This makes explanations testable.
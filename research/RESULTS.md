# SONAPSE-AXIOM · what should a tiny controller remember?

Kai William Piper (kai9987kai) · SONAPSE, SUPERMIX and PICO · CPU laboratory, version 0.2

[Reproduce](../REPRODUCTION_GUIDE.md) · [Experiment index](../reports/research-index.json) · [Dependencies](SOURCES.md) · [Initial A0–A11 comparison](../SCIENTIFIC_REPORT.md) · [Limitations](../NEGATIVE_RESULTS.md)

## Main result

A courier hears two of four destinations. A second sensor supplies all four in unknown order. If the connection between sensors usually persists, what should a single byte of memory store? Across **20 trained sensor pairs and 40 simulated streams** per alphabet, spending the byte on a set of plausible wirings improved successful deliveries by **3.91 and 4.26 percentage points** over using it for the most likely wiring and a confidence level. The 192-byte Bayesian baseline remained stronger. When wiring changed independently every trip, memory could reduce accuracy.

The useful structure was ambiguity. For example, an observation can establish which two devices belong together and leave their order unresolved. A point estimate forces a guess. Reducing its confidence spreads probability over unrelated alternatives. A matching set can retain precisely the alternatives still in contention. This explanation motivates the controlled comparison. It is not a general proof of benefit.

There is a complementary analytical result. Two different distributions over the 24 wirings can predict *every* next sensor observation identically while preferring different routes. The missing direction is the sign of a permutation. On the deployed set family the ambiguity disappears. Under a specified continuous noise model, ordinary Bayesian updates from a uniform start can produce it after just four packets. [Derivation, assumptions and counterexample](OBSERVABILITY.md) · [Exact witness and empirical checks](../reports/observability-v1/receipt.json)

## Design and sources of uncertainty

We separate four kinds of evidence.

1. **Prior research.** The [source audit](SOURCES.md) and each linked protocol identify which mechanisms informed this work. No upstream performance number is counted as an AXIOM result.
2. **Finite mathematics.** Algebraic arguments are accompanied by independently implemented enumerations or arithmetic checks. The checkers and implementations are from the same project. They have not undergone outside replication or proof-assistant verification.
3. **Empirical measurements.** Fixed seeds, data digests and individual outcomes accompany each report. Local commits give an order of development. They are not external preregistrations. Follow-ups reuse known benchmarks and are identified as such.
4. **Runtime conformance.** Agreement across Python and compiled C99 on a suite establishes reproducibility on those cases. It cannot prove correctness on every machine, absence of hidden behaviours, calibrated confidences or real-world safety.

Most paired 95% intervals use Student t over **training seeds** on shared tasks, or over independently seeded blocks where the episode design varies too. Published paired summaries retain differences, standard deviations, wins, ties and standardised effects where defined. For the 40-stream comparisons we average the paired differences first over streams and then separately over models. The working interval is the grand mean ± $t_{19,.975}\sqrt{s^2_{\mathrm{models}}/20+s^2_{\mathrm{streams}}/40}$. It intentionally counts the interaction contribution twice under a simple crossed additive model. See the [analysis plan](FACES_PROTOCOL.md) for limits. We do not treat 102,400 decisions in a cell as independent human observations. Intervals are descriptive across many exploratory comparisons, with no family-wide multiplicity correction.

Two disjoint symbol groups recur throughout the report. Columns are in the order **0–3** and **6–9**. Both use the same four class indices. UCI provides real handwriting and speech features with documented train/test cohorts. The pairing, arithmetic assignments, feedback, missingness, shifts, deadlines and maps are generated. Held-out examples recur. No newly collected human subjects or physically linked audiovisual recordings are involved. [Dataset and processing record](../DATASET_CARD.md)

## Delivery under missing instructions

Each 128-trip stream starts uniformly over $4!=24$ camera wirings. A wiring is redrawn uniformly with probability 0.08 under drift, or on every mission in the stress condition. A redraw can repeat the old value. Each mission supplies two pooled speech observations at known positions and four optical images in camera order. The word of four pickups is fixed before movement. Breadth-first planning uses the partial wall map, local moving gate observation and known station locations. A trip succeeds only if the requested items were collected in order and returned by the deadline of 12 times the board width. The controller receives no completion labels or change flags. [World and observation contract](COURIER_PROTOCOL.md)

### Stage 1 · exact hard assignment memory

Under uniform resets strictly between 0 and 1, exact observations with equal likelihood on consistent wirings, and two missing slots, the posterior rank depends on the longest compatible suffix. A local update of edge recency followed by taking each matching's weakest edge recovers this order. Distinct reachable rankings can be separated by a continuation requiring different **sets of all most likely wirings**. We count 899,375 states, hence exactly 20 bits in the worst case for that output. A deterministic one-choice policy or a posterior with unequal positive likelihoods has a different contract.

[Proof](WIRING_THEOREM.md) · [Table-free implementation](EDGE_CODEC.md) · [Certificate](../reports/wiring-v1/certificate.json) · [Native comparison](../reports/courier-native-v1/receipt.json)

The checker considered 24,576 raw packets, 9,528 possible ones, 311 distinct supports, 2,939 nonempty intersections and 45,382 strict arcs. All 899,375 identifiers round-trip. A second test used 2,048 integer Bayesian updates. That update test is sampled. The C99 ordinal codec reconstructs subtree sizes from graph properties without storing the full graph. It uses three physical bytes per stream, 1,388 bytes of shared geometry and working arrays.

On the [original simulated delivery sample](../reports/courier-v1/receipt.json), 512 missions per group using boards of width 7 and 11, the ordinal decoder scored **79.01% / 80.17%** under drift versus **52.41% / 54.58%** with no history. Against a three-byte intersection filter the gains were only **+0.205** [0.105, 0.306] and **+1.641** [1.483, 1.799] points. Numeric Bayesian inference reached **82.15% / 84.03%**. First after a change, the ordinal controller fell to 47.05% / 53.55%. Forgetting walls reduced its drift delivery to 16.33% / 19.49%. The [released AXW1 commands](../docs/COURIER.md) implement perception and order selection. Planning remains in the simulator.

### Stage 2 · posterior compression and a failed criterion

A [fresh 512-mission test](POSTERIOR_PROTOCOL.md) evaluated a 24-bit soft approximation, including rational count vectors and uniform subsets. The candidate improved delivery over ordinal memory by 1.52 / 4.14 points. Relative to full filtering, the differences were **−0.361** [−0.556, −0.166] and **−0.537** [−0.724, −0.350] points. Both lower endpoints failed the predeclared −0.5-point margin. The simpler uniform subset was competitive enough to motivate testing much smaller families. [All paired results](../reports/posterior-v1/receipt.json)

### Stage 3 · one byte, many alternatives

The [next study](FACES_PROTOCOL.md) introduced new streams and larger boards of widths 13 and 15. For a posterior p and a uniform distribution on a set S, the squared distance is $\|p\|^2+(1-2p(S))/|S|$. Maximising $(2p(S)-1)/|S|$ selects a support. The system serialises an identifier, discards the detailed posterior, then decodes and mixes in the reset distribution. This is a closed-loop compression test. A one-step projection optimum need not maximise long-run delivery.

| Memory rule | Persistent bytes | Drift 0–3 | Drift 6–9 |
|---|---:|---:|---:|
| Uniform each step | 0 | 56.69% | 53.85% |
| Top permutation and confidence, 241 states | 1 | 82.51% | 77.27% |
| Matching supports, 251 states | 1 | 86.41% | 81.53% |
| Allowed-edge graph, 7,443 nonempty matching sets | 2 | 87.18% | 82.54% |
| Unrestricted uniform set | 3 | 87.38% | 82.63% |
| Numeric Bayesian distribution | 192 | 87.44% | 83.28% |

The 251-state rule gained **+3.908** [2.856, 4.961] and **+4.257** [3.234, 5.279] points over the one-byte confidence control. Against the numeric reference the changes were **−1.024** [−1.511, −0.538] and **−1.746** [−2.510, −0.982]. It passed the gain criteria but failed the joint two-point preservation test. The two-byte graph also failed its joint half-point test. The comparison matches persistent bytes for the two one-byte methods and uses identical sensors. Generation, lookup tables, operation counts and total RAM differ. [All 20 × 40 cell means, failures and uncertainty](../reports/faces-v1a/receipt.json)

### Stage 4 · correcting a numerical reproducibility issue

A short live batch exposed a discrepancy with an archived confidence state. The [post-hoc audit](TIE_PROTOCOL.md) changed only the batching of identical inputs. In 409,600 decisions **3,311** confidence states changed. Removing algebraically constant erased-position likelihoods reduced this to **23**. The 251-state code never changed between the two original batch shapes, but **82** selected orders changed. The inspector retains the original padded row order when reproducing the earlier floating studies. [Numerical audit](../reports/ties-v1/receipt.json)

A fresh [AXF1 contract](FIXED_FACES_PROTOCOL.md) fixes sensor reduction order, converts the scores to integer counts summing to 512 per observed row, then makes the wiring update and itinerary decision entirely in bounded integer arithmetic. It keeps all original weights. For any non-full support of size k the predictive weights are one plus $276/k$ on S, one elsewhere. They sum to 300. For the full set use 24 ones. The maximum word score is at most $300\cdot512^6<2^{63}$. Erased inputs have no likelihood effect. This is exact optimisation of the **new** score. It does change decisions from floating softmax.

| AXF1 minus comparison, percentage points | 0–3 drift | 6–9 drift |
|---|---:|---:|
| Floating 251 groups | −0.005 [−0.218, +0.208] | −0.047 [−0.284, +0.190] |
| One-byte confidence | +3.903 [2.879, 4.927] | +4.210 [3.210, 5.210] |
| Full numeric Bayesian | −1.029 [−1.512, −0.547] | −1.793 [−2.542, −1.044] |

Both lower bounds against the floating 251 groups exceeded the −0.5-point margin on these reused streams. In absolute terms AXF1 delivered **86.409% / 81.484%** under drift. Relative to the floating controller it gained 572 / 544 deliveries and lost 577 / 592. First after changes, delivery was just 53.52% / 46.60%. With independent wiring the overall rates were 55.23% / 53.09%, below the no-history rates by 1.46 / 0.77 points. [Every score, state and movement](../reports/fixed-faces-v1/receipt.json)

**Fast path.** For each permutation find its best word. Select the strongest component's leader as a proposal. When the proposal's total score exceeds the sum of the strongest alternatives in each component, no rival can win. Otherwise exhaust all words, using 35 histograms for the uniform contribution and only the stored support for the rest. On drift the strict certificate fired in 89,375 / 88,522 of 102,400 cases respectively, including **4,996 / 9,290 wrong digit orders**. The shortcut never changed a maximiser. It verifies search, while the recognisers and wiring estimate remain fallible.

![A tie that requires the exhaustive path](../docs/images/courier-proof.png)

Native x64 batch medians in microseconds per frame, nine interleaved samples, deployment seed 211. Include both sensor decodes, projection, score search, table generation amortised per batch and output. Exclude disk, file digest, text parsing and simulated motion. Windows ARM64 host running x64 code. CPU load and emulation can affect small differences.

| Input | Direct search | Histogram search | Guarded histogram |
|---|---:|---:|---:|
| 0–3 drift | 41.17 | 39.10 | 34.33 |
| 6–9 drift | 47.07 | 38.51 | 37.26 |
| 0–3 independent | 46.76 | 42.93 | 42.20 |
| 6–9 independent | 48.94 | 45.94 | 44.70 |
| Uniform counts, excludes perception | 13.54 | 9.81 | 10.70 |

The guarded path saves little when the scores are diffuse. In the uniform stress control the histogram alone was faster. All three x64 implementations matched every Python word and next state on the 409,600 cases. The guarded version also matched the proposal, mass, upper bound and strict flag. **Each** standalone Windows command reproduced 20,480 deployment rows and 10,240 resumed rows and rejected 67 malformed fixtures. [Raw samples and verification](../reports/fixed-native-v1/receipt.json) · [Run the bundle](../docs/FACES.md)

## What the state can identify

The [observability test](OBSERVABILITY.md) asks which memory differences affect the law of the next packet. For all six visible masks and every camera array, the likelihood of a permutation is unchanged when we swap the two unobserved positions. Distinct camera digits realise 72 pairs of permutations joined by transpositions. Connectivity of those pairs leaves exactly one unobservable direction. Write s for the vector of permutation signs. Every prior with identical one-step forecasts has the form $p+t s$ over a bounded interval of t. Two consecutive observations in the joint law can separate the priors when there is a positive chance of retaining the wiring. The prediction horizon for n positions, m visible at a time and uniformly redrawn wirings under the specified model is $\lceil(n-1)/m\rceil$.

* **Action cost.** In a binary ideal experiment the history tells us whether a wiring is uniform over even or over odd permutations. Both histories have the same distribution of readings. Using the history raises exact-order accuracy from 5/8 to 43/64. The difference of **3/64** is sharp for the stated binary history and exact observations. The count used 36,864 equally weighted camera, mask and permutation triples, prior to movement.
* **A useful restriction.** The minimum mass on even permutations equals that on odd permutations for every deployed matching group, including after uniform mixing. That constraint identifies one point on the segment. The checker recovers all 7,443 nonempty graph supports and verifies 251 distinct normalised deployment signatures. This argument assumes knowledge of a whole probability law, not just a few samples.
* **Soft evidence.** With the positive sensor channel in the proof, four packets raise the verified local dimensions from 6 to 12, 18 and finally 23. An exact nonzero integer minor at an order tie and a local inverse argument establish reachable next-packet equivalents that require different optimal orders. The noise law was chosen for the construction. We have no proof that the trained neural recognisers visit such a pair.
* **Measured sensitivity.** In the 409,600 AXF1 trials, replace only the current predictive weights by either unrestricted equivalent endpoint. These counterfactual priors generally violate the controller's reset floor. Endpoint winners differed in **1,681 / 1,662** of 102,400 drift cases per alphabet and **7,131 / 7,389** of 102,400 independent cases. Across both schedules the perturbation left all packet totals identical. A zero camera determinant implied no change. With a nonzero determinant, a change was possible but not necessary. Each endpoint both rescued and lost orders. All eight crossed working intervals for the endpoint accuracy changes included zero.

[Finite certificate, rank witness and per-model sensitivity](../reports/observability-v1/receipt.json) · [Exact checker](../experiments/observation_checks.py) · [Readout audit](../experiments/observability.py)

## Where the learned inputs came from

### Handwriting from terminal arithmetic answers

The [first analysis plan](OUTCOME_PROTOCOL.md) preceded model fitting. On UCI Optdigits, each digit means add modulo eight, XOR, minimum or maximum. A question uses two images and three selected operands. The simulator supplies only the result of the two operations. The neural loss is

$$-\log\sum_{(i,j):f_j(f_i(a,b),c)=y} P_\theta(i\mid x_1)P_\theta(j\mid x_2).$$

The CPU campaign trained 960 small ReLU networks and evaluated 960 centroid controls. The primary hypothesis **failed**. After 128 answers on digits 0–3, maximising marginal credit scored 96.875% symbol accuracy against 97.083% for uniform random operands. The paired difference was −0.208 points [−0.395, −0.021], standardised effect −0.522. Five seeds improved, two tied and thirteen lost. The 512-reply, seed-211, INT8 release condition was set in advance. Its two checkpoints recognise 705/720 and 693/714 test images. Retaining all answer paths with an eight-state accumulator on 0–3 scored 982, 950 and 934 of 1,024 final answers at lengths 2, 4 and 8 versus 978, 927 and 847 for greedy execution. More paths also cost time.

[All training arms](../reports/outcomes-v1/receipt.json) · [Independent process replay](../reports/outcomes-replay.json) · [Native comparison](../reports/glyph-native-verified/receipt.json)

### Asking questions to recover a shared rule

Once an episode draws a new digit-to-operator bijection, pixels alone cannot reveal the assignment. A posterior over 24 mappings can use the reply to choose the next question. On the [first 96 episodes](../reports/remap-v1/receipt.json), two information-seeking replies led to 82.76% held-out answer accuracy against 66.53% with random operands. At four replies the figures were 95.69% and 88.03%.

A [transfer protocol](TRANSFER_PROTOCOL.md) used new streams for each seed and both groups, 3,840 episodes total. At two clean replies restricting the 512 candidate triples to four scored 79.635% / 76.387% versus 79.603% / 76.185%. Both lower endpoints cleared the −1-point margin. Median selection times over the recorded clean queries fell from 374.45 to 47.40 µs and 365.10 to 46.71 µs. That measurement excludes the subsequent update. [Results](../reports/transfer-v1a/receipt.json) · [Timing](../reports/transfer-v1a/runtime.json)

For a perfect uniform stream, the [one-extra-bit result](ONE_EXTRA_BIT.md) proves that offering a fourth bit only on question one, and only when its two symbols differ, reaches the unrestricted-width optimum for **whole-mapping recovery** at every positive horizon h. The gap to always using three bits is exactly $16^{-h}$. The [width checker](../reports/width-v1/) and [independently enumerated certificate](../reports/probe-theorem/) supplement the proof.

On [imperfect images](../reports/bit-budget-v1/receipt.json), first-question mapping gains over narrow probes were +5.885 and +6.458 points. At two replies the downstream answer difference versus always wide was −0.394 [−0.874, +0.086] and −0.895 [−1.419, −0.372]. The second group missed the one-point criterion. A [follow-up objective](PREDICTIVE_PROTOCOL.md) compiled agreement on 8,388,608 possible four-step problems. Its primary Brier-score test [failed on both groups](../reports/predictive-v1/receipt.json).

### Independent labels and the price of a reply

[Independent item annotation](ANNOTATION_RATE.md) has a different prior and goal. With no informative inputs, independent uniform operation labels, learner-chosen indices, repeated indices allowed and truthful terminal answers, the limiting three-bit rate is 19/13 exact labels per interaction. The [variable-width bound](REPLY_CHANNEL.md) is 7/4 per interaction, attained with four-bit questions. At a raw reply-bit budget width two reaches 1/2 label per bit. For widths at least three the best limiting raw-bit rate is 19/39. These are ratios of expectations, excluding operands, indices, sensor access, model bytes and local work. [Three-bit verification](../reports/rate-v1/) · [406,028 channel checks](../reports/channels-v1/)

The AXR1 transport uses a prefix representation for the replies. Across a complete stream it spends two payload bits per recovered item plus framing and padding. On a 1,024-label example it needed 583 wide questions versus 696 narrow ones. AXR1 used 264 bytes. Direct two-bit labels used 256 bytes and were simpler and faster. Improving interactions with a constrained oracle does not imply superior storage to direct supervision.

### Generalisation beyond Optdigits

* **External raster transfer.** The [AXT1 study](EXTERNAL_PROTOCOL.md) evaluated 126 geometry choices on Semeion and PenDigits. Only the Semeion 6–9 subset cleared the planned positive comparison. On PenDigits 6–9 a small centroid control outscored the adapted decoder, 92.68% to 83.63%. [All four results](../reports/external-v1/receipt.json)
* **Pen trajectories.** For a [separate study](ANNOTATION_PROTOCOL.md) we reserved the original training writers for evaluation, since the original test file had already informed the prior experiment. With 64 replies the adaptive three-bit procedure gained +1.846 points [0.085, 3.607] and +0.332 [−0.116, 0.780] over one item per question. The joint criterion failed. At equal response bits, directly supplying 96 labels was competitive. Seed 211's INT8 kernel models retain 93 and 95 supports and score 2,983/3,058 and 2,760/2,936. [160 paired trials](../reports/annotation-v1/receipt.json)
* **Speech.** The [speaker-separated experiment](SPEECH_PROTOCOL.md) used 384 unlabelled training utterances per pool, pooled into 8 × 13 features. It includes 400 trained neural models and 1,200 kernel controls. With 32 interactions, four-bit terminal feedback versus two-bit repeated-index feedback on random order improved kernel accuracy by +2.917 [1.385, 4.450] and +2.275 [0.682, 3.868] points. Four-bit replies carry more bits. At that same four-bit budget, selecting examples by posterior variance reduction added +0.725 [0.268, 1.182] and +0.889 [0.215, 1.563] points over random order. Farthest-first was competitive. Direct labels at equal bits were slightly stronger. The released fixed-size neural models use 64 variance-selected four-bit questions and score 859/869 and 857/866. [Complete speech evidence](../reports/speech-v1/receipt.json)

## Cross-modal reasoning and computation on demand

A program contains eight operations but only four latent symbols. It can reuse the same symbol twice. A compiler that treats the second occurrence as a new independent draw double-counts uncertainty. [Binding](BINDING_PROTOCOL.md) instead sums 256 consistent worlds over a four-variable layout. We checked against ordinary arithmetic, including adjacent, crossed and nested repeats. On the primary crossed layout, maintaining consistency decreased speech-only Brier loss by 0.004889 / 0.004796. With aligned images the shared decoder scored 99.419% / 99.436% compared with 95.479% / 95.852% on speech alone. Hard fusion was slightly better at 99.490% / 99.465%. Feeding the wrong links cut the shared model to 53.728% / 51.440%. [All layouts and controls](../reports/binding-v1/receipt.json)

On [fresh programs with uncertain correspondence](ALIGNMENT_PROTOCOL.md), consider a known equal prior over correct order, an unknown rotation, an arbitrary permutation, and unrelated images. Grouping identical terms by symmetry permits exact reduction. The mixture averaged **97.470% / 97.706%** across the four regimes compared with 95.239% / 95.759% for speech and 69.108% / 68.661% for always assuming paired inputs. The paired mixture gains over speech were +2.231 [2.035, 2.427] and +1.947 [1.586, 2.308] points. With unrelated images the mixture lost to speech. With reliably aligned images the paired decoder is preferable. [Per-regime evidence](../reports/alignment-v1/receipt.json)

| Question | Result with the same observations and registered controls |
|---|---|
| Can integer early stopping preserve all floating actions? | [Integer certificates](../reports/certification-v1/receipt.json) agreed with integer enumeration on 737,280 cases. Four-bit rounding changed three floating decisions. |
| Is there a speed benefit for known bindings? | The [Boolean-plane implementation](PARALLEL_PROTOCOL.md) retained all 737,280 reference decisions. Median paired speedup over scalar enumeration was 1.86× without a majority shortcut and 21.99× with it. [Timing](../reports/parallel-v1/runtime.json) excludes sensors and fusion. |
| Can the decision determine which camera to query next? | On 40,960 [new cases](../reports/acquisition-v1a/receipt.json), the [discrete planning rule](ACQUISITION_PROTOCOL.md) read 0.473 / 0.470 images on average out of four. No choices changed. The Python planner took more time than reading every already available score. A simple 0.99 threshold changed two answers. |
| Can skipping a whole input save CPU time? | A [five-term sufficient condition](OPTICAL_SKIP_PROTOCOL.md) skipped the camera on 61.13% / 55.47% of these cases with zero changes. Median paired native speedup was 2.109× with speech prepared, **1.397× including both sensor networks**, and 0.914× on diffuse speech scores. [Decisions](../reports/skip-v1/receipt.json) · [Raw timings](../reports/skip-v1/runtime.json) |
| Can an ignored image matter later? | [Causal deferral](DEFERRED_PROTOCOL.md) used 295,808 of 655,360 possible image reads, including 45,622 late reads, and reproduced 163,840 full-history choices. Simply discarding unread data changed 379 choices. Python was slower and retained old inputs. [Traces](../reports/deferred-v1/receipt.json) |
| Can both networks fit under 5,000 bytes? | AXJ1 occupies 4,992 B including contract and digest. At 4,448 B optical INT4 changed 172 of 327,680 full-reference choices. The [mixed precision comparison](../reports/joint-v1a/receipt.json) retained both losses and recoveries. |

The single-frame and deferred methods address different costs. In-memory classifier calls, disk reads, physical sensor power, downstream correctness and end-to-end latency are distinct measurements. We did not measure power. On the released seed, the 4,992-byte packages scored 8,036/8,192 and 8,067/8,192 on the uncertainty test. [Joint runtime](../docs/SENSORS.md) · [C99 comparison](../reports/joint-native-v1/receipt.json)

## Revisiting the original sensor-shift failure

In the [original pilot](../SCIENTIFIC_REPORT.md) the explicitly composed system clearly outperformed several end-to-end neural baselines. The same trained decoder feeding ordinary software tied accuracy and was much faster. In the shift assay the software control A3-M scored 70.74% and A10 scored 68.54%. The exploratory [context bank](../reports/context-bank-v1/receipt.json) stores four separate calibrated prototype banks. It reached 99.77% hybrid and 99.98% software on restored familiar inputs and 99.36% for both on the original shift. This changes memory and access to support examples, and the control remains competitive.

A fixed persistence assumption in the [initial stream experiment](../reports/streams-v1.json) helped blocks and hurt independently changing contexts. A [follow-up router](SWITCHING_PROTOCOL.md) maintained a 3 × 4 posterior over hazard modes and contexts, 96 bytes at binary64. With noise standard deviation 1.5 on persistent blocks, adaptive 83.97% exceeded memoryless 80.37% by 3.601 points [3.181, 4.021], while a well-matched fixed prior reached 84.13%. On independent contexts adaptive and memoryless scored 80.49% each and the fixed low-hazard filter fell to 75.06%. At the very first step after change the adaptive rule still lagged. [All 327,680 decisions and controls](../reports/switching-v1/receipt.json)

## Conclusion and reproducibility boundary

The strongest evidence here supports explicit structure for certain **tasks**, particularly where repeated variables, wiring ambiguity or feedback constraints are known. The tested memory representation matters at a fixed state budget. Conventional methods remain essential. No universal gain in capability per parameter, per total byte or per training operation follows. The new tasks reuse sensory models rather than repeating the original A0–A11 comparison at every new interface. No broad language capability, biological fidelity or full seven-phase architecture is asserted.

Run `python -m scripts.check_research --list --full --native --retrain` to inspect the bounded suite, then follow the [reproduction guide](../REPRODUCTION_GUIDE.md). Consult [resource accounting](../RESOURCE_ACCOUNTING.md) for model, runtime and state boundaries. The [individual cards](../exports/) specify required inputs, file formats, data licensing and failure cases.

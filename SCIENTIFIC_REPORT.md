# SONAPSE-AXIOM scientific report

## Deployed models and action parity

Both Windows architectures matched the [recorded reference](research/ROUTE_RESULTS.md) on 917,504 full routes apiece. Of 81,920 requests at the fixed deployment seed, the sensors predicted 58,923 correctly. The original planner delivered 58,255, the packed bank 58,916 and ordinary waiting 58,917. Both alternatives returned on time in 81,912 instances. Counting deliveries exposed the additional wrong order returned by the bank. These descriptive totals reuse 40,960 missions across schedules and a single pair of deployed models. [Explore all four groups](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/0d2fb47571a64c4240d8093c77201217109d9baa/exports/SONAPSE-AXIOM-deliveries.html) · [Counts and uncertainty](reports/route-results-v1/receipt.json)

## Motion under a hidden clock

The [random-phase follow-up](research/CONTACT_RESULTS.md) tested a different observation on 32,768 additional simulated missions. The first-contact rule missed the target against monitoring six moves, with a difference of +0.024 points [−0.069, +0.117]. A packed bank descriptively gained 0.342 points [0.264, 0.419] over six moves, while waiting from the start had the highest average completion. All five new detectors preserved the original planner’s successful trajectories. Their [conditional proof](research/CONTACT_PROOF.md) depends on a single deterministic gate. The [full-state audit](reports/contact-witnesses-v1/receipt.json) used the simulator phase after the decisions were made.

The [movement study](research/LOOP_RESULTS.md) is a separate comparison on 32,768 new assigned orders and a retrospective transfer to frozen neural predictions. The original pilot results below retain their original environment and planner.

## Follow-up on the cost of trusting history

The [EX1 and EXG1 study](research/EXCHANGE_RESULTS.md) evaluates a failure of AXF1 under independent rewiring. The initial fixed gate missed its delivery tolerance. The separately specified follow-up learned four bytes of threshold instructions on frozen sensors, repeated the trial on larger new streams and cleared its four criteria. The improvement over the fixed gate appeared during gradual drift. The two tied on independent delivery, and both lost to unrestricted approaches during drift. [Evidence by seed](docs/verification/exchange-seeds.csv) · [Uncertainty and controls](docs/verification/exchange-comparisons.csv) · [Recovery after unannounced changes](docs/verification/RECOVERY.md)

## Follow-up on real sensor features and persistent memory

The [complete comparative study](research/RESULTS.md) reports the progression from terminal-answer learning to uncertain correspondence, exact search and constrained memory. Its strongest empirical result concerns the allocation of **one byte of persistent state**. With an 8% chance of redrawing the wiring on each simulated trip, the released AXF1 order selector plus the same planner improved delivery over a one-byte point estimate with confidence by **3.903** [2.879, 4.927] and **4.210** [3.210, 5.210] percentage points. These are paired working intervals across 20 sensor models and 40 streams in each digit group. A 192-byte Bayesian reference did better. Independent redraws removed the practical advantage over the no-history control.

The [observability analysis](research/OBSERVABILITY.md) identifies the lost direction in an exact one-observation forecast. Under its assumptions an action can depend on that direction, even when the observation law does not. The deployed family of 251 states has distinct forecasts. The result suggests testing an action objective before using prediction alone as a memory target.

The [decision supplement](docs/verification/ACTION_CODES.md) gives a tight one-shot message count with lexical ties and bounds the price of approximate decisions. Its independent arithmetic check recomputes the original continuous reachability witness by expanding reset histories. The exact side information, per-channel decision tables and their construction cost are outside the bit count. This result concerns a narrower interface than the deployed models.

These are closed-set tasks with simulated pairings of UCI handwriting and speech features. The following sections retain the original synthetic A0–A11 study, with its own task, controls and measurement units.

## Question and result

Can explicitly constructed computations combine with learned perception and adaptive routing to outperform conventional neural networks at comparable budgets? This release tests a bounded synthetic task with independent software and learned controls.

In the ten-seed campaign, the learned hybrid scored **99.82%** on unseen compositions, compared with **25.33%** for the MLP, **43.96%** for the GRU and **36.56%** for the small Transformer at a common 1,800-parameter ceiling. Ordinary software with the same learned decoder also scored **99.82%**, with median latency **0.065 ms** versus **0.497 ms** for the hybrid threshold graph. The ten-seed sensor shift comparison also reversed the pilot's directional result. The adaptive software control scored **70.74%** versus **68.54%** for A10, a hybrid deficit of **2.21 percentage points** with a 95% interval of **0.38 to 4.04 points**. [Ten-seed campaign receipt](reports/full/receipt.json)

Across five seeded trainings, A6 with learned perception and compiled INT8 Boolean-threshold execution reached **99.875%** on frozen, unseen two-operator compositions. At a 1,800-parameter ceiling, the end-to-end MLP, GRU and small Transformer averaged **24.25%**, **29.50%** and **32.875%**. The comparison uses different label granularity. A5 received the shared decoder representation and used a learned executor. It achieved **29.50%**. A3-L used the same A6 decoder and an ordinary software interpreter. Its answers matched A6 on the evaluated tasks and its median composition latency was **0.066 ms** versus **0.506 ms** for A6. A3 used the known synthetic codebook and reached **100%** at **0.038 ms**.

These results show the value of explicit operator structure in the constructed setting. They give no measured advantage for implementing the operators as threshold neurons. Both controls are retained.

## Protocol

Each training seed uses a distinct synthetic stream with fixed train/support separation. Evaluation observations are held fixed across model seeds. The in-domain split has disjoint hashed operand/program keys, composition uses mixed pairs, long uses four steps, and shift mixes and permutes sensor channels. Only the shift assay runs labeled support calibration before evaluation. The synthetic world control uses the same layouts and sensor streams across policies within each seed. Raw receipts expose the full per-seed breakdown, confidence intervals and failure examples.

- [Five-seed pilot receipt](reports/pilot/receipt.json) and [ten-seed full receipt](reports/full/receipt.json) have A0–A11, two conventional controls, shared and near-parameter budgets, measured model files, precision, native checks, memory-map trials, paired world trajectories and hardware. The full profile increases training, model seeds, frozen task counts and episodes on the same task generator.
- [Matched training operation proxy](reports/matched-compute.json) charges teacher training and the teacher forward pass and makes the learned comparators spend nearly the same estimated multiply-accumulate budget. These counts are analytical work proxies with different kernels and auxiliary supervision.
- [Curriculum and learned extraction](reports/adaptation/results.json) uses training-only feedback scheduling, fixed query amounts and independently frozen evaluation.
- [Mechanism report](reports/mechanisms.json) records five support streams for a single released decoder, graft restoration and reverse decoder approximation.
- [External asset reproduction](reports/upstream-reproduction-final.json) independently replays PICO-1 clean and noisy outcomes and audits licensed SUPERMIX lexical controls.
- [Learned lexical control](reports/lexical-learning.json) trains a compact spelling model on the pinned SUPERMIX training split. On the equally spelling-matched test choices, it reached 27.40% for synonyms and 32.79% for broader categories. Residual spelling cues remain learnable even though simple n-gram scores tie.
- [Biological topology proxy](reports/topology.json) compares a four-group projection of verified C. elegans counts with strength-permuted, random, modular and validation-selected networks. The projected topology tied the degree-matched and random graphs under shift. All five topologies averaged 99.90% on composition.

The 95% intervals use paired differences across model seeds and Student t intervals. They are descriptive across initialisations and training samples using one frozen evaluation set. They do not estimate variation across new task generators. A zero-width interval can reflect identical observed outcomes across the few seeds. The contrasts are exploratory and unadjusted for multiplicity.

Under the matched training proxy, each comparator spent within 0.07% of the hybrid's estimated budget. A6 led the MLP, GRU and Transformer by **78.25**, **82.13** and **82.25** percentage points on composition. The analytic work proxy does not represent measured training FLOPs.

## Adaptation and environment

A7 recurrent routing changed no composition accuracy relative to A6. Under sensor shift, accuracy grew from **37.375%** (A7) to **62.375%** (A8, eligibility calibration) and **81.125%** (A9, associative retrieval). Adding the A10 confidence-triggered vote reduced shift accuracy to **79.375%**. The conventional prototype adapted with the same support allowance reached **71.125%**. The paired A10 benefit over this control was **8.25 percentage points**, 95% interval **4.64 to 11.86**.

At both world sizes, all tested policies using the maintained wall map completed all 80 pilot episodes. The A10 intervention removing the wall map fell to **46.25%** on 7×7 and **36.25%** on 11×11. World completion saturates under the maintained map here. This assay gives no evidence of an AXIOM navigation advantage over the conventional planning policy.

In the full profile, the learned route moved from 37.15% shift accuracy without adaptation to 56.70% with local calibration, then 70.14% with associative retrieval. The additional fallback again reduced accuracy. Each policy with the wall map completed **479/480** trials at each grid width. Removing the wall map yielded **245/480** at 7×7 and **116/480** at 11×11.

The error-directed curriculum reached **60.36%** shifted accuracy versus **58.30%** fixed and **58.48%** random after 32 queries per seed. The paired improvement over random was 1.88 percentage points with a 95% interval from −4.46 to +8.21. Familiar accuracy remained near saturation under this short sequence. Negative and null mechanisms are detailed in [Negative results](NEGATIVE_RESULTS.md).

## Verification

The certificate checked **8,448** input/program cases at width 3 and up to two ops, in each of four representations. C99 and NumPy argmax matched on 320 sensor observations for each precision and scale combination in the pilot, with maximum logit discrepancy below **2×10⁻⁶**. It also passed 256 exact native operator cases and 160 paired end-to-end actions when substituting the native decoder into the Python runtime.

The full receipt recorded **0/512** action mismatches. The standalone ARM64 executable also matched all 320 frozen single-observation decisions. An independent process retrained all five pilot decoders with the same software environment and reproduced the packed SHA-256 digests.

The [separate native graph assay](reports/native-graph/receipt.json) checked all 8,448 exact one/two-step cases, 8,192 sampled four-step cases, and 512 grid masks. At two steps, the batched threshold graph took approximately 0.36 µs per case, versus 0.021 µs for the ordinary C99 interpreter. The threshold graph still costs more under native execution.

PICO-1 reproduced **807/1,000** clean and **46/500** noisy successes using untouched PICO v1 weight bytes and the locked original environments. Reusing clean seeds in the noisy condition yielded **49/500**, showing why the protocol's (+100,000) seed offset matters. The AXIOM and PICO task contracts differ, so this replay is a reproduction result, independent of the AXIOM performance comparison.

The [PICO-ASCENT replay](reports/ascent-reproduction.json) also matched the published Core28 **2,287/2,287** clean actions in both packed and expanded C99 modes. On paired noisy seeds, the original ego-consensus and c548 filters each achieved **31/50** successful episodes, versus **7/50** without a filter. The 4,888-byte Core28 weights plus its manifest total 6,014 bytes. This directly tests the upstream f16 bias runtime and filter behavior without changing the PICO container.

## Scope

The specialist uses a synthetic sensor vocabulary, finite integer tasks, partial-observation grid planning, support-driven plasticity and bounded memory. General language capability, a biological digital twin, cross-modal intelligence, large release tiers and a complete stand-alone native agent require additional research. The model card specifies the released artifact and its host runtime. The workbench is a real local execution interface over the tested components.

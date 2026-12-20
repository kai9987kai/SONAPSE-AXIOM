# Negative and inconclusive results

## Motion detectors

* In the [full native replay](research/ROUTE_RESULTS.md), the packed bank recovered 661 correct deliveries over the original. Waiting recovered 662 and used 23,908 fewer actions. The bank returned 22,996 incorrect orders. A return-only metric would give these two methods an exact tie. Only seven correct predictions with the bank missed the deadline in this data, leaving little room for further motion improvements on the same inputs.

* A [five-bit detector](research/LOOP_RESULTS.md) missed 94 longer cycles in the first study. A shorter trigger could disrupt successful paths. The compiled monitor had no measured speed advantage over ordinary updates.
* [First contact](research/CONTACT_RESULTS.md) gained 96 returns and lost 88 against six moves on randomly phased gates. The paired lower endpoint missed the target. Guaranteed eventual detection by counting contacts helped little with deadlines. The packed bank triggered on 971 recurring paths but three recoveries finished late. Always waiting completed two more missions than the bank, while losing one previously successful trip. No trained model or controller default changed.

## EX1 failures and EXG1 trade-offs

* Both EX1 independent-delivery lower bounds missed the −1.5 point margin. The 6–9 drift comparison against AXF1 missed −2. [Original evidence](reports/exchange-v1/receipt.json)
* EXG1 cleared the larger test's margins but **lost** 0.940 and 1.379 delivery points to AXF1 in gradual drift. Repetition, equal-budget search without the cap and the larger Bayesian filter also beat it there. The independent result tied the fixed rule. A tighter interval alone can change a threshold decision. [Full comparisons](research/EXCHANGE_RESULTS.md)
* Learned inference was slower than AXF1 in both drift timing cells. The byte measures persistent state, excluding runtime memory.
* The bound assumes independent wiring from reset. Trust remained high immediately after an unannounced change. The biased-swap gain against fixed rank reversed for one digit group in a [retrospective analysis](docs/verification/RECOVERY.md). No model was silently promoted.

## Sensor and memory studies

| Hypothesis at risk | Observation and consequence |
|---|---|
| Better questions improve optical training | At 128 answers the primary credit rule lost 0.208 percentage points to random operands. The 512-answer export follows the original choice of seed and condition. [Outcome study](reports/outcomes-v1/receipt.json) |
| Wider replies always save labelling effort | At a matched number of interactions wider answers helped speech. At equal raw reply bits direct labels remained competitive or better. AXR1 adds framing. The pen result failed the joint criterion. [Speech](reports/speech-v1/receipt.json) · [Pen](reports/annotation-v1/receipt.json) |
| More sensors are necessarily useful | Mispaired inputs cut accuracy almost in half. The uncertain-wiring mixture still lost to speech alone on unrelated examples. [Binding](reports/binding-v1/receipt.json) · [Mixture](reports/alignment-v1/receipt.json) |
| Skipping computation always accelerates inference | The native early-exit method slowed diffuse cases to 0.914×. Causal deferral saved reads at the cost of buffering and extra Python time. Discard changed 379 later decisions. [Early exit](reports/skip-v1/runtime.json) · [Delayed use](reports/deferred-v1/receipt.json) |
| One byte preserves the numeric Bayesian result to two points | The second alphabet's lower bound reached −2.510 points. Two-byte graph memory also missed its stricter comparison. The integer release trailed the numeric reference by 1.029 and 1.793 points. [Floating](reports/faces-v1a/receipt.json) · [Integer](reports/fixed-faces-v1/receipt.json) |
| A stable state implies a stable action | Reshaping the batch changed 82 floating orders despite identical 251-state codes. The new integer contract changed additional orders. Both studies remain available. [Tie analysis](reports/ties-v1/receipt.json) |
| A certified winner is necessarily right | AXF1's strict bound certified 4,996 and 9,290 **wrong orders** on the drift trials. It only proves the search result for the supplied scores. Independent rewiring made using prior state harmful. [AXF1 evidence](reports/fixed-faces-v1/receipt.json) |
| Prediction identifies every useful action distinction | One-packet forecasts lose a degree of freedom in the unrestricted family. The endpoint sensitivity test found changed choices and both wins and losses. Its net accuracy intervals all included zero. [Assumptions](research/OBSERVABILITY.md) |

These studies revisited benchmark examples. They share sensors and topology assumptions. Their failure cases should be retained when choosing subsequent independent tests. See [results and primary criteria](research/RESULTS.md).

## Original instruction pilot

- **Threshold circuits cost more on this CPU loop.** Using the same learned decoder, the Python threshold graph and software interpreter had equivalent accuracy. The interpreter was approximately 7.7 times faster at the median single composition task. Accuracy on the independent known-codebook software control was already saturated.
- **The recurrent route correction contributed no measured composition accuracy.** A7 tied A6 in the pilot. An error-driven graft also tied its restored control. Current evidence does not justify a performance claim for growing that topology.
- **The confidence fallback hurt shift accuracy.** A10 underperformed A9 by 1.75 points on the five-seed shifted assay. The fallback remains a configurable research variant in the workbench.
- **The pilot's shift advantage reversed.** A10 led the adaptive software control in the five-seed pilot but trailed it by 2.21 percentage points in the ten-seed campaign. The profiles differ in training and evaluation sizes, so this result limits the strength of any general shift claim.
- **Teacher transfer showed no validation gain in this pilot.** Students trained without distillation reached 99.73% mean symbol validation, compared to 99.65% with distillation. This task makes the comparison sensitive to a small number of observations.
- **Aggressive quantisation cost correctness.** Matrix INT2 reached 98.00% and row INT2 reached 98.63% on composition. FP32 and studied INT4/INT8 settings averaged 99.875%.
- **Navigation completion saturated with a maintained map.** The software baseline and hybrid both completed all 80 pilot episodes at each tested grid size. Map memory was useful under partial observability. A larger controlled benchmark is required for a planning advantage claim.
- **The smallest mmap case is already small.** A single packed decoder gives little scope for reducing resident memory. Sparse access to a 16 MiB bank reduced resident memory in the tested configuration and increased query time.
- **The PICO replay was sensitive to seed selection.** Before the published noisy seed offset was applied, the probe obtained 49/500 rather than the published 46/500. The corrected pinned replay matched both clean and noisy conditions. Both measurements remain visible.
- **The broader proposal remains unvalidated.** Language representation transfer, full native hybrid execution, direct comparator FLOP measurements, multiple long-horizon forgetting campaigns, complete PICO operator compatibility, larger model tiers and independent lab validation are outside this release's evidence.

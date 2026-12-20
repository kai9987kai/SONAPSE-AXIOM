# Ablation results

## Motion memory

With the [deployed EXG1 models](research/ROUTE_RESULTS.md), switching from the original planner to six moves, the packed bank or always waiting added 534, 661 or 662 correct deliveries respectively. All three preserved every original successful delivery on these previously evaluated 81,920 packet instances. Only the monitored policies have the corresponding conditional preservation argument for this simulator. The counts are descriptive at the deployed seed.

The [first study](research/LOOP_RESULTS.md) varied movement run length, removed the detector and always waited on a blocked preferred step. The [second study](research/CONTACT_RESULTS.md) used eight matched paths per mission. Tracking just the first obstruction could miss a later recurring obstruction. The [per-mission table](reports/contact-results-v1/misses.csv) lists returns and switch ticks for every original miss. Only a subset of detectors was evaluated on neural predictions in the first study.

## Trust in changing connections

[Eleven matched-sensor readouts](research/EXCHANGE_RESULTS.md) include memory off, two support families, restricted and unrestricted use, repetition, fixed rank, a two-byte variant, a 192-byte Bayesian estimate, and two equal-size searches. Under gradual drift, the learned gate gained 0.935 and 1.226 points over always restricting the answer, yet lost 0.194 and 0.340 points versus counting repetitions. The rank gate tied learned independent delivery. The [paired CSV](docs/verification/exchange-comparisons.csv) gives effects for both delivery and exact order. The [level-clearing intervention](docs/verification/RECOVERY.md) illustrates the cost of carried trust when a shift is signalled by the evaluator.

## Sensor and memory follow-up

Paired contrasts below are absolute percentage points. Columns show mean differences and working 95% intervals for the 0–3 and 6–9 problems. Each comparison holds the test cases fixed. The first two use training-seed contrasts. The delivery rows use crossed variation over models and streams, with 20 trained sensor pairs and 40 separate 128-trip streams per group. See [estimators and limits](research/RESULTS.md#design-and-sources-of-uncertainty).

| Intervention | 0–3 | 6–9 |
|---|---:|---:|
| [Speech KRR](reports/speech-v1/receipt.json), 32 four-bit questions, variance selection minus random | +0.725 [0.268, 1.182] | +0.889 [0.215, 1.563] |
| [Uncertain alignment](reports/alignment-v1/receipt.json), mixture minus speech over four regimes | +2.231 [2.035, 2.427] | +1.947 [1.586, 2.308] |
| [Floating support](reports/faces-v1a/receipt.json) minus top-wiring confidence at one byte in drift | +3.908 [2.856, 4.961] | +4.257 [3.234, 5.279] |
| [AXF1](reports/fixed-faces-v1/receipt.json) minus floating support in drift | −0.005 [−0.218, 0.208] | −0.047 [−0.284, 0.190] |
| AXF1 minus top-wiring confidence in drift | +3.903 [2.879, 4.927] | +4.210 [3.210, 5.210] |
| AXF1 minus full Bayesian filter in drift | −1.029 [−1.512, −0.547] | −1.793 [−2.542, −1.044] |

The floating comparison isolates the representation at a fixed persistent byte budget. AXF1 also changes arithmetic, tie handling and score quantisation. Uniformly redrawing the wiring every trip leaves the same model with a detrimental persistence assumption. Removing obstacle history also hurts, so map and association effects need separate controls. The [counterfactual forecast test](reports/observability-v1/receipt.json) changes only current decision weights and does not describe a deployable higher-accuracy filter.

## Original instruction pilot

Five seed pilot. Differences are absolute percentage points, computed within each seed on matching test observations. Intervals use Student t over the five paired differences.

| Comparison | Split | Difference | 95% interval |
|---|---|---:|---:|
| A6 minus A0, 1,800-parameter ceiling | Composition | +75.62 | +73.23 to +78.02 |
| A6 minus A0, measured storage ceiling | Composition | +82.87 | +78.40 to +87.35 |
| A6 minus A0, near hybrid parameter ceiling | Composition | +84.87 | +80.44 to +89.31 |
| A6 minus A3-L, same decoder with software | Composition | 0.00 | 0.00 to 0.00 |
| A7 minus A6, recurrent correction | Composition | 0.00 | 0.00 to 0.00 |
| A8 minus A7, local calibration | Sensor shift | +25.00 | +21.08 to +28.92 |
| A9 minus A8, associative retrieval | Sensor shift | +18.75 | +16.06 to +21.44 |
| A10 minus A9, confidence-based fallback | Sensor shift | −1.75 | −3.24 to −0.26 |
| A11 minus A10, row INT4 | Composition | 0.00 | 0.00 to 0.00 |
| A10 minus A3-M, software/calibrated prototype control | Sensor shift | +8.25 | +4.64 to +11.86 |

See [individual runs](reports/pilot/receipt.json) for effect sizes, distribution checks, recorded examples and per-case work counters. The matched-compute assay is a separate receipt.

The structural graft left accuracy unchanged in all five support-seed trials with the same decoder. Restoring the saved graph state restored the exact topology. A learned decoder reduced to four prototypes matched **92.83%** of its token choices on the sampled familiar and shifted tokens. The approximate prototypes used **256** raw bytes versus **1,024** FP32 parameter bytes. Their token labels were correct **70.40%** of the time on that mixed set, versus **67.71%** for the parent decoder. This is an empirical approximation and the result depends on the mix of shifted and familiar examples.

The crystallisation assay trained a shared one-bit XOR classifier and selected an algorithm from four hypotheses using successful trajectories. All five seeds yielded a uniquely matched circuit verified on all 64 word pairs. One learned seed only reached **42.19%** across that domain, producing five successful extraction examples out of sixteen. The original learned checkpoints were retained. This test has a tiny declared hypothesis class and explicit task feedback.

## Ten-seed campaign

| Comparison | Split | Difference | 95% interval |
|---|---|---:|---:|
| A6 minus A3-L, same decoder with software | Composition | 0.00 | 0.00 to 0.00 |
| A8 minus A7, local calibration | Sensor shift | +19.55 | +16.11 to +22.99 |
| A9 minus A8, associative retrieval | Sensor shift | +13.44 | +12.11 to +14.77 |
| A10 minus A9, confidence fallback | Sensor shift | −1.60 | −2.08 to −1.12 |
| A11 minus A10, row INT4 | Composition | −0.04 | −0.10 to +0.02 |
| A10 minus A3-M, adaptive software control | Sensor shift | −2.21 | −4.04 to −0.38 |

The [full receipt](reports/full/receipt.json) contains statistical summaries and individual runs. In this larger profile, the adaptive software control outscored the complete hybrid despite the positive component-level adaptation effects.

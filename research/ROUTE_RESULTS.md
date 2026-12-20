# From a sensor reading to a correct delivery

Kai William Piper · SONAPSE-AXIOM · EXG1 deployment validation

[Plan before replay](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/f918c7818ce65dba3a0af887f8b3b7d7fecc53ac/research/ROUTE_VALIDATION.md) · [Execution source](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/41b44fd61043741d461e61f5a23952fa47b6065a) · [Raw decisions and action index](../reports/route-parity-v1/receipt.json) · [All stream scores](../reports/route-results-v1/streams.csv) · [Independent recount](../reports/route-results-v1/receipt.json) · [Run locally](../docs/NATIVE_MOTION.md)

**The two Windows builds agreed with the reference on every tested output.** Each build processed 81,920 EXG1 feature packets and 32,768 explicitly assigned itineraries. Eight motion policies generated **917,504 paths and 59,432,016 actions per architecture**. These are repeated implementations of the same cases on one computer.

**A successful return can still be the wrong delivery.** Across the 81,920 model predictions the packed bank and ordinary waiting each returned 81,912 times. Yet waiting delivered 58,917 correct orders, one more than the bank. Two particular trips account for the discrepancy. A score consisting only of returns would conceal 22,996 wrong-order returns for the bank.

## Explore the results

[Download the complete interactive report](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/0d2fb47571a64c4240d8093c77201217109d9baa/exports/SONAPSE-AXIOM-deliveries.html). Save it as an HTML file and open it locally. It compares all eight motion policies, recomputes conditional intervals, contains the exact CSV and offers the three recordings below. Each recording can be saved separately. [Source files and hash](../exports/deliveries.json) · [Browser verification](../docs/verification/delivery-ui.json)

![Comparison table, delivery accounting and individual examples for the deployed model](../docs/images/delivery-results.png)

## A pair of counterexamples

Download a recording and open the HTML file locally. Each file contains 128 paired trips under both wiring schedules. Change **Motion policy** to compare paths. Change **Recording** to hold the trip, board, target and policy fixed while changing the wiring history. The page recomputes the path from the recorded prediction with a JavaScript planner. To repeat neural inference from reset, see the [stream replay command](../REPRODUCTION_GUIDE.md#native-motion-and-paired-replay).

| Recorded trip | What happened | What the score must do |
|---|---|---|
| [18,142 · drift, 6–9](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/839ea1c81d55ebd58017bfacb5d9d8edc29adf0d/exports/SONAPSE-AXIOM-trip-18142.html) | The model read the request correctly. Waiting returned at tick 153. The bank never triggered and timed out at 156. | Award one delivery to waiting. |
| [15,598 · independent, 6–9](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/839ea1c81d55ebd58017bfacb5d9d8edc29adf0d/exports/SONAPSE-AXIOM-trip-15598.html) | The model predicted order code 220 instead of 31. The original and the bank returned at the last possible tick, 156. Waiting timed out. | Both earn zero deliveries. A return metric would reward the bank. |
| [49 · drift, 0–3](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/839ea1c81d55ebd58017bfacb5d9d8edc29adf0d/exports/SONAPSE-AXIOM-trip-49.html) | The request and prediction were both 1021. The original timed out at 108. The bank switched at 20 and returned at 58. Waiting returned at 48. | Credit both interventions. |

There were nine packet instances in which at least one of waiting or bank timed out. Seven were shared misses and two were the disagreements above. [All nine cases](../exports/route-streams.json) include the encoded truth, prediction, schedule and both metric vectors. The recordings were selected for diagnosis after examining the data. They do not estimate comparative performance.

## Experiment boundary

The [sensor experiment](EXCHANGE_RESULTS.md) had 20 fits and 11 policies. This check uses only the two deployed EXG1 models at the previously designated seed 211, each with its own sensor weights and the same learned gate program. It keeps their inputs, wiring schedules, 128-trip resets, orders, maps and deadlines. The 40,960 underlying missions recur once per schedule. The separate [random-phase assignments](CONTACT_RESULTS.md) test the second input mode. They do not provide additional observations of the neural controller.

In drift the wiring is redrawn uniformly with 8% probability per trip. In independent mode it is redrawn every trip. Before any motion, the validation script sends the gate command's eight output integers unchanged to the route command. The simulation takes the predicted order and a board without a request label. The controller observes neighbouring obstacles and remembers revealed walls. A delivery requires an exact order match, four pickups and an on-time return. The deadline is 12 × side. The path cannot change the input to the next trip in this environment.

## All eight motion policies

The first four numeric columns give correct deliveries out of **20,480** per column. Totals count packet instances across both schedules. The last column counts actions, including waiting, pickup and actions taken on the wrong order.

| Policy | 0–3 drift | 0–3 independent | 6–9 drift | 6–9 independent | Returns | Wrong returns | Deliveries | Actions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 17,734 | 11,770 | 17,243 | 11,508 | 80,983 | 22,728 | 58,255 | 5,549,977 |
| Six moves | 17,895 | 11,871 | 17,403 | 11,620 | 81,729 | 22,940 | 58,789 | 5,505,151 |
| Wait when blocked | 17,931 | 11,890 | 17,446 | 11,650 | 81,912 | 22,995 | **58,917** | 5,469,195 |
| First contact | 17,911 | 11,877 | 17,426 | 11,639 | 81,826 | 22,973 | 58,853 | 5,498,363 |
| Streak | 17,878 | 11,860 | 17,385 | 11,608 | 81,649 | 22,918 | 58,731 | 5,508,546 |
| Count | 17,746 | 11,778 | 17,256 | 11,518 | 81,040 | 22,742 | 58,298 | 5,549,037 |
| Hybrid | 17,874 | 11,857 | 17,386 | 11,611 | 81,644 | 22,916 | 58,728 | 5,511,423 |
| Packed bank | 17,931 | 11,890 | 17,445 | 11,650 | 81,912 | 22,996 | 58,916 | 5,493,103 |
| Correct orders before motion | 17,932 | 11,891 | 17,448 | 11,652 | — | — | At most 58,923 | — |

The bank rescued 661 correct deliveries lost by the original planner. Another 268 additional returns were for incorrect orders. Seven correct predictions still missed the deadline. Waiting rescued 662 deliveries. Neither lost a successful delivery here. The [different random-phase study](CONTACT_RESULTS.md) shows why that empirical observation about waiting cannot be assumed generally. Earlier policies and model files remain unchanged.

All motion policies see the same recognition errors. Even a perfect courier following these orders would miss **22,997** of these deliveries. That is the largest observed limit in this replay. The two runtime implementations cannot be counted as independent estimates.

### Conditional uncertainty

The table compares bank with the original planner. Within a column we paired the 128-trip delivery fractions across 160 streams, computed the sample SD of the differences and used mean ± 1.974996 × SD / √160. The last column is mean difference divided by that SD. Intervals are descriptive for this seed and generator. They exclude variation from refitting the sensors, sampling new human populations or choosing among interventions. The [machine-readable results](../reports/route-results-v1/receipt.json) include every method.

| Digits | Wiring | Bank delivery | Gains / losses | Difference in percentage points [95% interval] | SD in points | Paired d |
|---|---|---:|---:|---:|---:|---:|
| 0–3 | Drift | 87.554% | 197 / 0 | +0.962 [0.824, 1.100] | 0.882 | 1.091 |
| 0–3 | Independent | 58.057% | 120 / 0 | +0.586 [0.480, 0.692] | 0.679 | 0.863 |
| 6–9 | Drift | 85.181% | 202 / 0 | +0.986 [0.860, 1.113] | 0.810 | 1.217 |
| 6–9 | Independent | 56.885% | 142 / 0 | +0.693 [0.582, 0.804] | 0.712 | 0.974 |

## Checks and limits

The offline viewer's [JavaScript solver](../dashboard/offline/check.js) separately regenerated the motion on each saved order and map. Under Node 24.13.1 it agreed on all [262,144 assigned routes](../docs/verification/route-js-assigned.json) and all [655,360 model routes](../docs/verification/route-js-neural.json). The 112 batch digests match the maps and canonical output lines used for the Windows commands. This check shares the Python world generator. It does not run the neural model or test the browser controls. Those have [separate tests](../docs/verification/combined-ui.json).

* For the model path we recomputed all eight prediction fields, compared each native response and replayed the **predicted** order in Python, including every incorrect order. All eight terminal metrics and every action matched on 655,360 routes with 44,084,795 actions per target. The [NumPy recount](../scripts/route_report.py) reconstructs prediction rows from the earlier records, checks every canonical output digest, checks prefixes and preserved actions, reconciles every original stream and confirms the [earlier totals](../reports/loop-results-v1/models.csv) for original, six and wait.
* The assigned path compared all 262,144 routes with 15,347,221 actions per target against the archived [random-phase tapes](../reports/contact-v1/receipt.json). Both programs also passed [all 256 assigned words and 45 invalid-input checks each](../reports/route-win-v1/build.json). The word sweep does not exhaust all maps or possible inputs.
* The 80 predicted-order batches hold 1,024 cases each. Within each batch, `decisions` has eight unsigned bytes per prediction, `truth` is the desired word and `metrics` contains eight unsigned 16-bit fields per policy. `tape` uses south, east, north, west, wait, pickup as 0–5 and 255 padding to 240 entries. [Interchange and memory](../docs/NATIVE_MOTION.md) describe how the simulator uses the data.
* This check took [1,652.61 s](../reports/route-parity-v1/runtime.json) including Python simulation, both command pairs and I/O on Windows 11 ARM64 with x64 emulation. It is not a latency benchmark. A [separate rebuild](../docs/verification/rebuilt-motion.json) matched all four program binaries from the bundled sources on this host. The executables are unsigned. Review the code and compare digests with a trusted copy.
* The rows re-evaluate known outcomes. No weights were fitted, no policy was promoted, and no claim of external replication, physical safety or general neural advantage follows.

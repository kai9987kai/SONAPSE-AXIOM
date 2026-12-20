# When should a courier trust its last trip?

Kai William Piper (kai9987kai) · SONAPSE-AXIOM · EX1 and EXG1

[Individual runs, CSV](../docs/verification/exchange-seeds.csv) · [Paired comparisons, CSV](../docs/verification/exchange-comparisons.csv) · [Test receipt](../reports/exg-test-v1/receipt.json) · [Native checks](../reports/exg-native-v1/receipt.json) · [Run the model](../docs/GATE.md) · [Switch analysis](../docs/verification/RECOVERY.md)

**Finding.** A four-byte learned rule improves how a one-byte memory handles changing connections in one precise sense. With an explicit bound on using unrestricted memory under independent camera assignments, the learned rule delivered **0.301 and 0.442 percentage points** more often than a fixed rule with the same cap under gradual drift. Both digit groups met all four criteria in the second study. The first study missed two criteria. The larger follow-up does not alter that outcome.

**There is a real cost.** Compared with the existing AXF1, the learned rule gained 1.458 and 1.596 points when connections changed independently each trip. Under gradual drift it **lost 0.940 and 1.379 points**. Simpler unrestricted rules also won on drift. If the wiring regime is known, the best choice can be simpler still. The new models are optional. No result here establishes a general advantage for constructed neural algorithms over conventional software.

## What was actually learned

A courier hears two known positions in a four-stop itinerary. Four images contain all four digits in unknown order. The digit features come from people, while the pairings, camera permutations, erasures, route maps, hazards and deadlines are simulated. A returned prediction counts for delivery only when the entire order is correct **and** the local planner returns to the depot on time. The model cannot see a wiring label, schedule, true word, outcome or future input. The board does not influence its prediction. The agent receives a fresh packet on every trip regardless of earlier delivery results.

The [existing 4,976-byte AXF1 model](FIXED_FACES_PROTOCOL.md) uses two frozen quantised neural recognisers. It projects beliefs onto 251 sets of plausible assignments, storing the set number in one byte. This helped with gradual rewiring but [hurt with independent wiring](RESULTS.md). The follow-up investigates whether that same byte can also represent **how far to trust its contents**.

1. A memoryless controller computes an answer $b$ from the current packet. If two destinations are unheard, swapping them gives an equally good answer under a uniform assignment prior. A restricted readout lets memory choose between those two orders.
2. Keep 155 of the 251 sets, using the freed 96 codes for four additional confidence levels among 24 individual assignments. Permit unrestricted output at **incoming** level four. The current evidence updates the level for the next trip.
3. In EX1, require four consecutive persistent assignments with inclusive rank at most six among 24. In EXG1, learn which ranks promote, hold or reset the level. Exact integer checks restrict the allowable rules. The four learned bytes plus format and binding information add 20 bytes to the model. The recurrent state is still one byte.

[Inspect a live trace](../docs/GATE.md#reproduce-a-dashboard-decision). The default case is the first open decision with distinct baseline candidates in stream 1. Swapping the two hidden tasks and the corresponding camera connections preserves every observed value. The same prediction now fails.

![A verified sensor packet, two possible itineraries, incoming confidence and measured outcomes](../docs/images/gate.png)

## Proof, checks and limits

The [exchange proof](EXCHANGE_THEOREM.md) characterises the largest class of decisions that preserve expected order accuracy for **every** conditional law invariant under a specified symmetry. Under independent uniform wiring and exchangeable unheard tasks, choosing within the baseline pair preserves expected order accuracy, even when a classifier or prior is poorly calibrated. A deadline can distinguish the two itineraries. The same claim about delivery would be false.

The [exposure proof](EXG_BOUND.md) uses a monotone five-state comparison process. The bound applies at any prespecified trip from reset under independently redrawn uniform assignments. It limits the chance of **permission** to choose outside the pair. It also bounds worst-case loss in expected order accuracy under the stated symmetry. A permission need not change an action. Selection on an observed failure, correlated wiring, an unknown change from a confident state and the chance of ever erring during an episode are separate questions.

The [switch analysis](../docs/verification/RECOVERY.md) finds that the released gate takes 13 fresh updates to bring the upper bound back within 1/256 from arbitrary old state. Nineteen eligible alternatives only approach the threshold asymptotically. A separate [offline explorer](../docs/verification/recovery-lab.html) lets readers edit the four bytes and recompute these bounds. All 18,201 browser classifications and stationary fractions matched the Python reference. The mathematical proofs are project-authored and have no independent formal certification.

## Study 1 · EX1

[Plan before testing](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/c208dbfc2f54a67f95be2e64dbfac9309179ce48/research/EXCHANGE_PROTOCOL.md) · [Configuration](../configs/exchange.json) · [Results](../reports/exchange-v1/receipt.json) · [CPU run](../reports/exchange-v1/runtime.json)

We evaluated nine policies on the same 20 sensor pairs, 40 streams of 128 trips per alphabet and four schedules. There are 102,400 decisions per table row per policy and 819,200 overall per policy. Boards have sides 9, 13, 17 and 19 with a moving obstacle and a deadline of 12 times the side. Drift retains the wiring except for an 8% chance of uniform redraw each trip. Independent redraw resamples every trip. Bursts alternate 32-trip periods. Swaps use a 25% chance of a random transposition and biased erasure positions. Values are mean percentages of deliveries.

| Digits | Wiring | Memory off | AXF1 | Restricted 155 | Fixed rank | Repeat only | FP64 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0–3 | Drift | 57.366 | 86.951 | 85.062 | 85.652 | 86.257 | 88.296 |
| 0–3 | Independent | 57.366 | 55.247 | 56.505 | 56.505 | 56.505 | 55.632 |
| 0–3 | Bursts | 57.366 | 71.433 | 71.299 | 71.567 | 71.810 | 72.009 |
| 0–3 | Swaps | 57.190 | 70.598 | 70.867 | 70.911 | 70.843 | 75.872 |
| 6–9 | Drift | 54.488 | 82.490 | 80.076 | 80.805 | 81.649 | 84.115 |
| 6–9 | Independent | 54.488 | 52.522 | 54.135 | 54.135 | 54.135 | 52.878 |
| 6–9 | Bursts | 54.488 | 67.877 | 67.489 | 67.870 | 68.217 | 68.885 |
| 6–9 | Swaps | 53.313 | 66.705 | 66.784 | 66.772 | 66.770 | 71.355 |

The fixed rule cleared the drift gain and value-of-exceptions criteria. On independent redraw the paired differences against memory off were −0.861 [−1.963, +0.240] and −0.354 [−1.506, +0.799] points. Both lower bounds missed −1.5. Against AXF1 during drift they were −1.299 [−1.664, −0.933] and −1.686 [−2.116, −1.255]. The second missed −2. The simple repetition counter beat the fixed gate by 0.604 and 0.845 points under drift. This motivated the next experiment.

The [finite checker](../experiments/exchange_checks.py) tested 393,216 action and truth pairs, 36,864 hidden swaps, 9,528 distinct hard packets, 3,456 column actions, all 2,048 weak rank patterns and 80 confidence histories. The [native study](../reports/exchange-native-v1a/receipt.json) checked three modes on each of the 819,200 cases. Each Windows CLI also checked 122,880 deployment rows, 3,072 resumed decisions and 17 malformed cases.

## Study 2 · EXG1

[Follow-up plan before fitting](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/ef2c7aa736cae56f09e991b762bd17619ec2d550/research/LEARN_EXCHANGE_PROTOCOL.md) · [Configuration](../configs/learn_exchange.json) · [All selected rules](../reports/learn-exchange-v1/receipt.json) · [Test outcomes](../reports/exg-test-v1/receipt.json)

**Training.** Enumerating 18,201 legal programs yielded 2,373 satisfying the stationary cap. The control samples 2,373 programs from the full space before labels, with 303 candidates in common. Each search sees the same 10,240 labelled training orders per sensor seed across both alphabets and executes 485,990,400 candidate transitions in total. This matches candidate evaluation work. The up-front enumeration and certification cost is additional. Both policies use the same model layout and state. Ties resolve by smaller bound then lexicographic bytes. The two searches scored 187,355 and 187,518 correct answers out of 204,800 training decisions respectively. None of the 20 unrestricted winners met the cap. Their empirical rates alone would not reveal this distinction.

The deployment seed was fixed at 211. Its program `23 23 27 27` has bound $16/5201$, about 0.308%, below 1/256. Seed 211 has two different neural packages and gate digests for the two digit alphabets. Each of the other 19 fits uses its own frozen sensor pair and corresponding fitted program. None is discarded from reporting.

**Test.** Use 160 new streams of length 128 for each alphabet, shared across all methods and 20 fits, with two wiring schedules applied to the same missions. This yields 40,960 underlying simulated missions and 1,638,400 policy decisions per method across seeds and schedules. The underlying human digit pools and task generator recur from earlier experiments. The design does not establish external replication. Timely delivery rates follow, in percent.

| Method | State | 0–3 drift | 0–3 independent | 6–9 drift | 6–9 independent |
|---|---:|---:|---:|---:|---:|
| Memory off | 0 B | 57.517 | 57.517 | 54.703 | 54.703 |
| AXF1 | 1 B | 87.563 | 55.989 | 83.070 | 52.884 |
| Restricted 251 | 1 B | 85.655 | 57.457 | 80.503 | 54.468 |
| Unrestricted 155 | 1 B | 87.610 | 55.987 | 83.051 | 52.891 |
| Restricted 155 | 1 B | 85.688 | 57.447 | 80.465 | 54.479 |
| Fixed rank | 1 B | 86.323 | 57.447 | 81.249 | 54.479 |
| Repetition only | 1 B | 86.817 | 57.445 | 82.031 | 54.478 |
| Full support with fixed rank | 2 B | 86.281 | 57.457 | 81.288 | 54.468 |
| Bayesian score filter | 192 B | 88.878 | 55.932 | 84.453 | 53.491 |
| Equal search budget, unrestricted | 1 B | 86.741 | 57.447 | 81.891 | 54.479 |
| **Learned EXG1** | **1 B** | **86.623** | **57.447** | **81.691** | **54.479** |

The FP64 reference stores 24 probabilities and assumes 8% drift. It is a stronger control under drift and receives no signal when a connection changes. The state column excludes the shared recognisers, controller, inference workspace and map.

### Prespecified tests

Each entry is learned EXG1 minus the named comparator in percentage points, with the paired working 95% interval. Each criterion must clear its threshold in **both** alphabets.

| Comparator and schedule | Required lower bound | 0–3 | 6–9 |
|---|---:|---:|---:|
| Memory off, drift | > +15 | +29.106 [28.356, 29.856] | +26.988 [26.201, 27.775] |
| Memory off, independent | > −1.5 | −0.070 [−0.694, 0.553] | −0.223 [−0.829, 0.383] |
| AXF1, drift | > −2 | −0.940 [−1.099, −0.781] | −1.379 [−1.611, −1.147] |
| Fixed rank, drift | > 0 | +0.301 [0.219, 0.382] | +0.442 [0.334, 0.550] |

All four passed. This is evidence of meeting chosen tolerances. A lower loss margin allows **actual losses**. More streams also narrowed uncertainty. Independent delivery tied the fixed gate in both groups, so its newly passing independent comparison cannot be credited to learning. Independent delivery against AXF1 improved by +1.458 [1.296, 1.619] and +1.596 [1.405, 1.787].

On drift, delivery versus repetition only was −0.194 [−0.247, −0.141] and −0.340 [−0.433, −0.247]. Against equal-budget unrestricted learning the change was −0.118 [−0.160, −0.076] and −0.200 [−0.280, −0.121]. Against the FP64 reference it was −2.254 [−2.564, −1.945] and −2.762 [−3.110, −2.415]. Requiring the certificate had a measurable price. Holding the level on uncertain evidence recovered part of that price relative to a fixed streak.

### Uncertainty and individual errors

For each paired comparison take a mean difference per model and per shared stream. The working interval uses $t_{19,0.975}$ times the square root of the sum of the two marginal sample variances divided by 20 and by the stream count. This can count their interaction twice. The interval is descriptive and unadjusted for multiple tests. It treats neither all individual predictions nor all simulated human samples as independent. For paired standardised effects, use the mean paired change divided by the corresponding marginal sample SD. When the SD is zero, the effect is undefined. [CSV tables](../docs/verification/exchange-comparisons.csv) report the two SDs, effect sizes, intervals, ties and win counts. [The individual runs](../docs/verification/exchange-seeds.csv) give counts before rounding.

| EXG1 | Correct orders | Deliveries | Delivery SD across fits / streams in pp | Allowed any answer | Actually left the pair |
|---|---:|---:|---:|---:|---:|
| 0–3 drift | 358,809 | 354,809 | 0.695 / 3.082 | 175,915 | 6,754 |
| 0–3 independent | 237,791 | 235,302 | 0.480 / 4.000 | 9 | 0 |
| 6–9 drift | 338,497 | 334,605 | 1.181 / 3.713 | 167,263 | 9,322 |
| 6–9 independent | 225,806 | 223,148 | 0.782 / 4.190 | 98 | 1 |

Each row contains 409,600 decisions. Compared with fixed rank under drift, EXG1 rescued 1,823 deliveries but lost 591 in the first group. In the second group it rescued 2,677 and lost 867. All 20 seed means improved in both groups, with paired model effects $d_z=3.978$ and $4.323$. The effects vary more by stream, $d_z=0.680$ and $0.753$. There were 29 and 27 streams with a worse mean across the models. This is why the crossed intervals matter.

### Secondary orientation analysis

Under independent wiring, exchange the hidden destinations and carry their camera assignments with them. The model cannot distinguish the two packets. Average the two scores conditional on this observation, sharing the orientation draw across models. The paired **order** change against memory off averaged exactly zero on these streams. For delivery the changes were +0.0093 [−0.0216, +0.0401] and −0.0040 [−0.0347, +0.0266] points. Orientation alone accounted for conditional standard deviations of 0.310 and 0.298 points in the raw contrasts. Averaging the orientations removes this particular source of variance. This was a prespecified diagnostic and contributed no new data. The primary tests used the raw delivery scores.

### Compute and portability

The study ran on Windows 11 ARM64, Python 3.12.10 and NumPy 2.4.3 with one thread per numerical library. The recorded EX1 evaluation took 412.98 s. The two gate searches together took 72.71 s including shared signal generation and excluding the previously trained neural bank. EXG1 evaluation took 1,251.17 s. Building EXG1 took 91.35 s and native verification including timing took 256.00 s. See [fit runtime](../reports/learn-exchange-v1/runtime.json), [evaluation runtime](../reports/exg-test-v1/runtime.json), [native compiler record](../reports/exg-native-v1/build.json) and [raw timing samples](../reports/exg-native-v1/runtime.json).

| Median batch time in µs per trip | AXF1 | Fixed rank | EXG1 |
|---|---:|---:|---:|
| 0–3 drift | 35.88 | 34.51 | 38.38 |
| 0–3 independent | 42.02 | 40.82 | 38.19 |
| 6–9 drift | 39.39 | 42.03 | 41.37 |
| 6–9 independent | 42.66 | 39.77 | 40.36 |

The timing uses a Windows x64 library on an ARM64 system, one warmup and nine measured 20,480-row batches per cell with rotating order. Includes sensor arithmetic and shared table initialisation. Excludes process startup, file I/O and navigation. Timing depends on interference and architecture. EXG1 does not consistently reduce latency.

The x64 batch matched all eight Python fields for 1,638,400 model decisions. Both Windows commands matched 81,920 deployment rows apiece, 2,048 additional resumed decisions apiece and rejected 37 invalid cases each. The grid comparison covered all 18,201 programs and 8,934,345 transition fixtures for accepted rules. These finite checks leave arbitrary other inputs and implementations outside their scope.

The files total 4,996 bytes per model including the control file. Separately, the C99 implementation uses 10,956 bytes of generated shared tables and a 2,760-byte scratch structure. The executables are 36,864 bytes for x64 and 34,304 bytes for ARM64. No claim is made that peak RAM or the executable fits in 5 KB. [Package hashes](../exports/gate-release.json) · [0–3 model](../exports/AXIOM-GATE-0123/README.md) · [6–9 model](../exports/AXIOM-GATE-6789/README.md)

## Research lineage

The project builds on finite-memory control, permutation tests, stochastic monotonicity and averaging over symmetries. [Kutay, Eryilmaz and Shroff](https://arxiv.org/abs/2611.03414) study the design and limitations of finite-memory policies. [Baumgartner et al.](https://arxiv.org/abs/2612.15300) investigate predictive initialisation of finite-state controllers. Both are recent preprints. Here the projected supports are fixed and the small transition program is selected by exhaustive empirical search. [Hemerik and Goeman](https://doi.org/10.1007/s11749-017-0571-1) explain permutation-rank testing, and [Keilson and Kester](https://doi.org/10.1016/0304-4149%2877%2990033-3) treat monotone stochastic matrices.

[Chen, Dobriban and Lee](https://arxiv.org/abs/1907.10905) analyse averaging over group transformations. The recent [Zhapa-Camacho and Hoehndorf preprint](https://arxiv.org/abs/2612.16741) applies symmetry to gradient estimation. Here hidden-world averaging is for paired **evaluation** and can change reward. The project contributions are the restricted decision comparison, the particular one-byte encoding, the exact threshold and recovery analyses and the measured trade-offs for this task. We do not claim priority for a broader mathematical method.

The [dataset card](../DATASET_CARD.md) records the attributed human examples and transformations. The [source graph](SOURCES.md) covers PICO, AI Village, SUPERMIX and the earlier experiments. [Replay instructions](../REPRODUCTION_GUIDE.md) separate exact checks, same-host re-execution and the still open need for independent replication.

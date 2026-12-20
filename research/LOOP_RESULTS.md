# A five-bit monitor for a hidden navigation loop

Kai William Piper · SONAPSE-AXIOM

[Prospective test](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/f5742919410d2e8be867b7ddc2a302dab6ab2191/research/LOOP_PROTOCOL.md) · [Proof](LOOP_PROOF.md) · [Implementation at execution](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/a96fb3bbf0cef7956304dcd26064bce6981db4b0) · [Recorded outcomes](../reports/loop-results-v1/receipt.json) · [Replay](../REPRODUCTION_GUIDE.md)

**The courier sometimes understood every instruction and still failed.** In 32,768 new simulated missions with assigned itineraries, the original controller failed 956 times. Monitoring six alternating moves on one edge salvaged 856 missions while preserving every action on all 31,812 previously successful routes. The estimated gain was **2.612 percentage points**, with a 95% paired interval of **2.425 to 2.800**. A simpler rule that always waited when its next static step was blocked completed 97 more missions at the long deadline. It could lose successful routes at shorter deadlines.

This finding concerns a deterministic partial-observation grid. It does not establish a real-world navigation guarantee. No model received route labels or additional neural training.

## An example to try

Start `python -m axiom.loop_lab --port 8805` and open [mission 14](http://127.0.0.1:8805/loops?source=fresh&number=14). The 5 × 5 map uses seed 376821624. After reaching station 0, the original planner tries to reach 3, turning north and south until time runs out. At tick 17 the new monitor has seen six alternating movements with no map changes. The next tick it waits. At tick 19 it crosses the gate. It delivers the repeated order 0, 3, 3, 3 on tick 30. The earlier four-move rule takes 28 ticks, and waiting from the start takes 24.

![Two live paths, gate visibility, circuit activity and deadline controls](../docs/images/loops.png)

The live page also accepts custom boards and predictions from the released EXG1 recognisers. All four paths are recomputed. The page verifies archived traces when the predicted word agrees with the designated mission. A wrong prediction follows its own route and earns no delivery even if it finishes. The full map is a viewing option. The policy sees adjacent obstacles and the current adjacent gate.

## Why the trigger is credible

On a stable map, a move that fails to reduce distance requires the moving gate to be blocking a unique downhill neighbour. A round trip contains at least one such move. Three identical back-and-forth trips place the gate at that same neighbour on three occasions two ticks apart. Each gate cell occurs in at most two phases. Two of the three observations therefore have identical phase. The deterministic original policy has returned to an earlier state and will keep repeating. This licenses an intervention without altering a successful route. The complete [argument](LOOP_PROOF.md) states the necessary assumptions and separates this guarantee from whether the rescue completes before the deadline.

The [automaton](../axiom/compiler/loop.py) has 22 distinguishable states. The language over arbitrary direction and reset signals needs five bits. In memory the monitor occupies one logical byte in C when encoded. The Python interpreter, map, BFS, order recognisers, route tape and simulator require separate storage. The comparison harness also logs a trigger tick. This byte is additional to the one-byte neural connection history in EXG1.

## Prespecified navigation test

Sample 32 independent pseudorandom blocks. Each contains 64 four-stop orders for each grid side 5 through 20. No world seed or full input repeated. Every policy used the same initial position, observations available at each visited cell, order and time budget. Their different actions can expose different walls. Searches use south, east, north, west tie breaking. The board is simulated for up to 12 times its width. Shorter deadlines censor the same trajectories. Failure costs the entire time budget.

| Deadline | Policy | On time | Gained | Lost | Triggers on original successes | Mean ticks |
|---|---|---:|---:|---:|---:|---:|
| 12 × side | Original | 31,812 | — | — | — | 59.33 |
| | Six moves | 32,668 | 856 | 0 | 0 | 58.28 |
| | Four moves | 32,693 | 881 | 0 | 636 | 58.19 |
| | Always wait if blocked | 32,765 | 953 | 0 | — | 57.69 |
| 6 × side | Original | 27,491 | — | — | — | 56.37 |
| | Six moves | 27,853 | 362 | 0 | 0 | 56.30 |
| | Four moves | 27,926 | 446 | 11 | 385 | 56.27 |
| | Always wait if blocked | 28,260 | 871 | 102 | — | 56.01 |
| 4 × side | Original | 12,142 | — | — | — | 46.86 |
| | Six moves | 12,170 | 28 | 0 | 0 | 46.86 |
| | Four moves | 12,190 | 51 | 3 | 75 | 46.85 |
| | Always wait if blocked | 12,290 | 330 | 182 | — | 46.81 |

The primary criterion passed. The six-move change was positive in all 32 blocks. Its paired block SD was 0.520 points and $d_z=5.026$. The interval uses $t_{31}$ and 32 block differences. The other comparisons are descriptive. The gain is strongly size-dependent. Of the 856 additional successes, 460 came from sides 5 and 6, and just three from sides 18 and 19. The median or mean over a different grid mix could look quite different. [Blocks](../reports/loop-results-v1/blocks.csv) · [Every grid size](../reports/loop-results-v1/grids.csv)

The stronger guarantee can cost aggregate success. At the long budget, the four-move heuristic intervened on 636 routes that would have finished. At the six-width budget [mission 5,280](http://127.0.0.1:8805/loops?source=fresh&number=5280) loses a success to that early switch. Use the four-move control and change the deadline to 6 × side. [Mission 1](http://127.0.0.1:8805/loops?source=fresh&number=1) is a counterexample for always waiting at 4 × side.

### What remained unsolved

An [exploratory follow-up](../reports/loop-diagnosis.json) examined all 100 remaining six-move misses, extending the horizon to 50 times the side. An offline audit compared complete simulator phase, location, cargo and wall memory. A repeated wall count implies an identical set within a single path because memory only grows. The hidden phase did not enter movement selection. Four interventions finished late. Two other paths also needed longer. The remaining 94 exhibited longer cycles, with 50 of length four, 30 of length six, 11 of length eight and three of length ten. [Mission 344](http://127.0.0.1:8805/loops?source=fresh&number=344) illustrates a six-tick cycle containing several different edges. The monitor looks for repetitions of one edge.

## Transfer to the neural controllers

This comparison reuses the scored [EXG1 missions](EXCHANGE_RESULTS.md). We replayed all 40,960 correct-word routes with each planner, separately checked the original return mask and reconstructed every model-by-stream delivery count. Since every wrong word earns zero and navigation does not change later observations, delivery is exactly the product of order correctness and the correct-word return. There is no assumption that wrong-word routes would finish. The same underlying missions recur across schedules and fits.

| EXG1 group | Schedule | Original | Six moves | Extra deliveries | Gain in points, 95% working interval | Wait rule |
|---|---|---:|---:|---:|---:|---:|
| 0–3 | Drift | 86.623% | 87.413% | 3,236 | +0.790 [0.652, 0.928] | 87.596% |
| 0–3 | Independent | 57.447% | 57.945% | 2,039 | +0.498 [0.395, 0.600] | 58.051% |
| 6–9 | Drift | 81.691% | 82.431% | 3,031 | +0.740 [0.620, 0.860] | 82.631% |
| 6–9 | Independent | 54.479% | 54.982% | 2,060 | +0.503 [0.403, 0.603] | 55.119% |

Each row covers 20 frozen fits and 160 shared streams of 128 simulated missions. All 20 model means improved in each row, for 10,366 extra scored deliveries in 1,638,400 decisions. The six-move change lost no deliveries in any of the 11 controllers. We use the earlier crossed model and stream intervals, with no multiplicity adjustment. No new human samples were acquired. These comparisons leave the previous study, including its independent-wiring memory costs, unchanged. [All policies](../reports/loop-results-v1/controllers.csv) · [Individual fits](../reports/loop-results-v1/models.csv)

## Computation and checks

The [threshold implementation](../axiom/compiler/loop.py) uses 50 nodes, 86 connections, depth 15 and binary inputs with INT8 weights. All 512 encoded inputs agreed with an independent suffix enumeration, including 160 invalid state encodings. Boolean, INT8, hard threshold and rounded smooth outputs agreed on binary inputs. The latter result says nothing about arbitrary fractional inputs. The reference motion implementation uses direct software updates. The workbench additionally evaluates the circuit on every monitored transition.

Median measured nanoseconds per independent update were 2.79 for C99, 133.01 for a Python lookup table, 487.92 for the batched NumPy circuit and 1,078.05 for the Python scalar calculation. Input coding is excluded. Each includes a checksum. This is not an equal-language comparison or a sequential throughput claim. Ordinary native software was fastest. With 128 prebuilt boards, median Python times were 1,088 µs per original episode and 1,191 µs with the six-move rule. The corresponding independent C99 implementation took 107 and 103 µs. These observations depend on the host, emulation and background load. [Raw measurements and compiler](../reports/loop-v1/runtime.json)

The bitset Python planner and a separate [forward queue implementation in C99](../native/c99/loop.c) agreed on 18,664,078 actions across 294,912 trajectories, including every full action sequence and terminal measurement checked by the native harness. Both studies ran on one Windows 11 ARM64 computer with x64 Python and GCC, in 557.31 s and 938.90 s of elapsed time. They ran partly concurrently. The independently compiled harness libraries each occupied 14,848 bytes. Their binary hashes differed. No claim of identical binary builds applies to these temporary libraries. The separate EXG1 release commands have their own [rebuild records](../docs/verification/rebuilt-gate.json).

[Fresh inputs and action archives](../reports/loop-v1/receipt.json) · [Transfer archives](../reports/loop-transfer-v1/receipt.json) · [Native runtime](../reports/loop-transfer-v1/runtime.json) · [Read-only recount](../scripts/loop_report.py) · [Mechanisms and original papers](LOOP_PROTOCOL.md#why-this-experiment)

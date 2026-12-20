# Can one byte spot a longer loop?

Kai William Piper · SONAPSE-AXIOM · Second motion study

[Protocol committed before running](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/6d68c3c24eca1e22522b241d9ecf239caa787756/research/CONTACT_PROTOCOL.md) · [Execution source](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/cb76e3bb1334cfea74893533a550e842d85b76a8) · [Proof and limits](CONTACT_PROOF.md) · [Numerical report](../reports/contact-results-v1/receipt.json) · [Clean replay](../docs/verification/contact-replay.json)

**The primary test failed.** The first-contact detector rescued 96 simulated missions that the six-movement rule missed and lost 88 that it finished. The net difference of eight runs in 32,768 was **+0.024 percentage points**, with a paired 95% interval of **−0.069 to +0.117**. The prespecified lower endpoint had to exceed +0.100 points. Both detectors preserved every action on all 31,795 successful routes of the original planner.

A secondary finding is more promising. A bank of counters taking 3 to 12 bytes detected all 971 recurring failures seen in the original traces. It completed **32,763** missions, gaining 112 and losing none relative to the six-movement detector. **Ordinary waiting completed 32,765**, the highest total. Waiting also broke one original success at the main deadline and 171 at the shortest deadline. None of the new rules replaces an existing default.

## A matched comparison with an unknown clock

The [first study](LOOP_RESULTS.md) left 94 observed longer cycles among 100 misses. For this follow-up we locked five candidate rules and three controls before generating another 32 blocks of 1,024 missions. Each block contains 64 ordered tasks per grid side from 5 to 20. All policies on a mission received the same map, itinerary, gate trajectory and deadline. The simulator drew the initial gate phase uniformly over its track. Phase zero came up 4,331 times. The sample had no duplicate input tuples or terrain seeds. One numeric seed appeared in the first study on a different board size. No (size, seed) pair was shared. Different seeds could still generate equivalent layouts. The two studies differ in both inputs and phase policy, so differences across them do not isolate the effect of initial phase.

A **contact** occurs when the gate blocks the first step of the static shortest plan through remembered terrain. Its label encodes the courier’s row and horizontal offset from the gate. A wall discovery or pickup clears earlier observations. Three matching labels within an unchanged map and target imply a repeated hidden state. After detection the courier waits for a blocked preferred step to clear. Clock values are restricted to simulation and retrospective checking. The assigned order isolates motion from neural recognition. This experiment did not use any new model training.

## Outcomes at 12 ticks per unit of side length

| Policy | Returns | Rate | Switches | Gains / losses vs original | Gains / losses vs six | Difference vs six in points [95% interval] | Block SD in points | Paired d |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Original | 31,795 | 97.031% | – | – | 0 / 856 | −2.612 [−2.790, −2.434] | 0.494 | −5.29 |
| Six moves | 32,651 | 99.643% | 859 | 856 / 0 | – | Reference | – | – |
| **First contact** | 32,659 | 99.667% | 866 | 864 / 0 | 96 / 88 | +0.024 [−0.069, +0.117] | 0.258 | 0.09 |
| Contact streak | 32,539 | 99.301% | 745 | 744 / 0 | 1 / 113 | −0.342 [−0.394, −0.290] | 0.145 | −2.36 |
| Count all | 31,879 | 97.287% | 129 | 84 / 0 | 2 / 774 | −2.356 [−2.531, −2.181] | 0.486 | −4.85 |
| Hybrid count | 32,536 | 99.292% | 786 | 741 / 0 | 3 / 118 | −0.351 [−0.424, −0.278] | 0.203 | −1.73 |
| Packed bank | 32,763 | 99.985% | 971 | 968 / 0 | 112 / 0 | +0.342 [+0.264, +0.419] | 0.215 | 1.59 |
| Wait when blocked | 32,765 | 99.991% | – | 971 / 1 | 115 / 1 | +0.348 [+0.271, +0.425] | 0.213 | 1.63 |

Each difference uses the 32 within-block differences in completion fractions. We report the sample SD, mean ± 2.0395134464 × SD / √32 and mean divided by SD. For first contact, 12 blocks improved, 12 regressed and eight tied. Bank improved in 30 and tied in two. Its gain against the original planner was 2.954 points [2.754, 3.154]. All comparisons except first versus six at the long deadline are descriptive, without adjustment for selecting from multiple candidates. The intervals describe this generator. The block effect sizes depend on block size.

### Shorter deadlines

| Policy | At 4 × side | Gains / losses vs original | At 6 × side | Gains / losses vs original |
|---|---:|---:|---:|---:|
| Original | 12,009 | – | 27,429 | – |
| Six moves | 12,035 | 26 / 0 | 27,823 | 394 / 0 |
| First contact | 12,063 | 54 / 0 | 27,894 | 465 / 0 |
| Contact streak | 12,051 | 42 / 0 | 27,839 | 410 / 0 |
| Count all | 12,009 | 0 / 0 | 27,429 | 0 / 0 |
| Hybrid count | 12,047 | 38 / 0 | 27,800 | 371 / 0 |
| Packed bank | 12,067 | 58 / 0 | 27,937 | 508 / 0 |
| Wait when blocked | 12,231 | 393 / 171 | 28,240 | 917 / 106 |

The shorter deadlines censor the same trajectories. A route arriving exactly at the limit counts. The count rule is guaranteed to switch eventually on an infinite loop under these assumptions. It needs 6 × side + 1 contacts, so even an obstruction every tick cannot activate it by the second deadline. A liveness proof can coexist with poor short-horizon performance.

## What actually went wrong?

A [separate checker](../scripts/contact_witnesses.py) replayed **every original miss**, working from the original action tape, coordinate sets and a forward breadth-first search. It ignored the internal monitor bytes and used lists of observed labels to recompute all 3,497 switches across five policies. They agreed. It compared position, cargo, the exact remembered wall set and hidden phase before each action. Every switch had an earlier or simultaneous full-state recurrence. The first triplicate gave equal-state separations of 2, 4, 6 or 8 ticks on 510, 400, 50 and 11 maps respectively. These separations need not be minimal periods.

The five bank failures were then replayed with an extended limit of 50 × side. The original prefixes were checked and the original scores retained.

| Mission | Deadline | Bank switch | Bank return | Diagnosis |
|---|---:|---:|---:|---|
| 14,447 | 72 | 17 | 75 | Recovered three ticks late |
| 22,165 | 180 | None | 198 | Original also returned at 198 |
| 25,854 | 96 | None | 103 | Original also returned at 103 |
| 27,724 | 72 | 39 | 74 | Recovered two ticks late |
| 29,852 | 84 | 27 | 86 | Recovered two ticks late |

[Full-state witnesses](../reports/contact-witnesses-v1/witnesses.csv) · [Extended outcomes](../reports/contact-witnesses-v1/receipt.json) · [All 973 original misses and alternative returns](../reports/contact-results-v1/misses.csv)

## Inspect two counterexamples

Start `python -m axiom.contact_lab --port 8806`. Open [mission 320](http://127.0.0.1:8806/contacts?number=320&arm=first&base=six). The five labels since the latest reset are 19, 20, 19, 20, 19. Select ticks 25, 29 and 33. On the third 19 the stored byte changes from hexadecimal `2F` to `FF`. Waiting for the gate lets the courier return at tick 50. Six moves misses the 108-tick deadline.

In [mission 18](http://127.0.0.1:8806/contacts?number=18&arm=first&base=six), the first label no longer recurs often enough. Six moves finishes at 43. Change the policy to **Packed bank**. At ticks 17, 19 and 21 label 9 meets phases 1, 3 and 1. The bank switches at 21 and returns at 41. In [mission 9,044](http://127.0.0.1:8806/contacts?number=9044&arm=wait&base=local), always waiting misses the 216-tick deadline while the original returns at 184.

![Two paths through the same terrain and the three observations that triggered the first-contact policy](../docs/images/contacts.png)

## Resource accounting

| Policy | Extra logical state | Ticks | Adjacent gate ticks | Searches | Total second searches | Median µs per simulation |
|---|---|---:|---:|---:|---:|---:|
| Original | None | 59.45 | 3.47 | 55.52 | 0 | 50.02 |
| Six moves | 5 bits | 58.36 | 2.16 | 54.37 | 0 | 48.86 |
| First contact | 1 byte | 58.29 | 2.14 | 55.08 | 25,565 | 50.11 |
| Contact streak | 1 byte | 58.44 | 2.33 | 55.49 | 33,608 | 51.15 |
| Count all | 1 byte | 59.43 | 3.37 | 57.16 | 54,989 | 49.46 |
| Hybrid count | 1 byte | 58.54 | 2.37 | 55.57 | 33,177 | 50.61 |
| Packed bank | 3–12 bytes | 58.14 | 1.98 | 54.80 | 21,609 | 52.02 |
| Wait when blocked | None | 57.70 | 1.34 | 53.70 | 0 | 50.02 |

Ticks, adjacency and search counts average over all 32,768 long-deadline missions including failures. A contact detector needs a second search around the current gate whenever the preferred step is obstructed and the detector has yet to switch. Logical state excludes the map, position, program, static configuration, transient arithmetic, stack and diagnostic outputs. The shared native implementation reserves the maximum 12-byte array even for smaller rules. Five trits per byte suffice for a maximum nominal alphabet of 60. The [96-bit lower bound](CONTACT_PROOF.md) is for immediate detection on arbitrary streams over that alphabet. It does not establish a lower bound on the memory needed by a navigation policy.

The [runtime record](../reports/contact-v1/runtime.json) contains 16 rotated timing batches after warmup, on the same 128 development layouts per policy with maps already allocated. Each reported time is the median batch mean. This includes ctypes and action copying, excludes map creation and inference, and comes from one Windows ARM host running x64 processes. The 18,432-byte C99 library contains all policies. The times are close and machine dependent. The bank used more CPU time than six moves on this run. Computation is outside the simulated deadline.

## Reproduction and scope

* [Raw index](../reports/contact-v1/receipt.json) lists all 32 compressed action archives, totalling 1,952,722 bytes. [Per-block results](../reports/contact-results-v1/blocks.csv) and [per-size results](../reports/contact-results-v1/grids.csv) are derived by a NumPy-only [recount](../scripts/contact_report.py).
* The initial Python and C99 sweep took 331.86 seconds. The replay regenerated 262,144 trajectories with **15,347,221** actions. Python and C99 agreed on all recorded actions and terminal metrics. [Encoding checks](../reports/contact-encoding.json) include 531,824 scalar transitions, 280,808 single-byte bank checks, 14,466 reserved cases and 924,816 adjacent positions and phases. They do not enumerate the Cartesian product of 12-byte states.
* [Command guide](../REPRODUCTION_GUIDE.md#contact-lab) · [Versioned design](CONTACT_PROTOCOL.md) · [Related motion research](LOOP_PROTOCOL.md#why-this-experiment). Replaying code on the same computer checks reproducibility of this artifact. Independent implementation by another group, physical obstacles and end-to-end gains with noisy sensors on these new maps remain untested.

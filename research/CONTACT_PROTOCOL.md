# Remembering a blocked step

Kai William Piper · SONAPSE-AXIOM · second motion study

The first [motion comparison](LOOP_RESULTS.md) left 100 failures. The exploratory [diagnosis](../reports/loop-diagnosis.json) exposed 94 longer cycles. These observations motivated the following test. The new protocol uses fresh terrain seeds, independently sampled initial obstacle phases and the same assigned-order task. It does not change existing planners or score neural perception.

## Which event?

Between pickups and new wall discoveries, the remembered map, target and deterministic BFS tie order are fixed. Compute the static preferred next step with the gate omitted. A **contact** is a tick when the gate is visible on that preferred cell. Record the courier’s row $y$ and the difference between its column $x$ and the gate column $g$. The token is $3y + (x-g)+1$ in $0,\dots,3n-1$ for side $n$. No access to the gate column is needed between contacts. Clear the summary before processing a contact on a wall discovery. Clear it on collection. No clock, true walls beyond adjacent sensing, future motion or reward enters the controller.

The gate column stays fixed, and one token identifies one position. At that position the preferred cell is determined by the fixed target and remembered terrain. The gate can occupy that cell in at most two phases. A third identical contact therefore witnesses recurrence of the original deterministic agent. The intervention may begin on that third tick. On intervention, take the first step of the static plan, waiting if it is occupied. Keep that policy for the rest of the mission.

## Fixed candidate list

Use the same unaltered local planner, six-movement rule and always-wait control as in the first study. Add five detectors. Their labels are fixed here for scoring.

| Key | Intervention trigger | Additional logical state |
|---|---|---:|
| first | The first contact token since the last reset has occurred three times, ignoring intervening other tokens. | 1 byte |
| streak | Three successive contact tokens agree. Noncontact ticks leave the count unchanged. | 1 byte |
| count | There have been $6n+1$ contacts since reset. | 1 byte |
| hybrid | Track the first token. At a mismatch before the third match, switch irrevocably for this leg and map to the count rule, crediting **all** contacts so far. | 1 byte |
| bank | Any token has occurred three times. Use five ternary counts per byte and a spare code to signal detection. | Up to 12 bytes |

The count rule and hybrid must fire eventually on a nonterminating path. The first and streak rules may miss a cycle. The bank tests the cost of the exact arbitrary-event language. The byte figures exclude the existing planner, position, accumulated terrain, observation, tables, code, diagnostics and process memory. Measure overhead separately. None of the new policies learns from test outcomes.

## Evaluation locked before running the new maps

* Use 32 equal blocks, sides 5 through 20 and 64 orders per side and block. Start `numpy.random.Generator(PCG64([1824079117, block, side]))` in each stratum. First draw 64 world seeds in `[0,2**32)`, then 64 × 4 station IDs in `[0,4)`. After constructing the 64 tracks, draw a uniform initial phase separately for each in order with `rng.integers(period)`. Rotate the cycle and keep its direction. No removal of duplicates. Count repetitions, overlap with the original benchmark and board sizes. The two test sets differ in both draw and phase policy. Match all inputs within this test.
* Keep `12 × side` as the primary deadline. Censor the identical actions after `4 × side` and `6 × side` for secondary comparisons. Match actions, entry constraints, pickup budgets and tie order. Log triggers, gains, losses, time, movement and every action or a losslessly reconstructible reference for each policy. Record individual runs. Reject any proposed protected detector if it changes any original success. Check the Python event summaries against a separate implementation. Any discrepancy requires investigation before reporting.
* The **primary empirical test** is `first` versus `six` at the long deadline. Require a lower paired two-sided 95% Student endpoint above +0.10 percentage point and no changed original successes. Use 32 paired block differences, sample SD and critical value 2.039513446396408. Report changes relative to both the local planner and the six-movement control. The first rule may lose some earlier rescues. Every comparison other than this one, including the 12-byte reference, is descriptive. Retain any failure of the chosen criterion.
* Separately prove or refute the conditional recurrence and eventual completion claims for count, hybrid and bank. Give a checkable derivation of the minimum information needed for the exact third-occurrence language over arbitrary tokens. Do not extend that bound to claims about all navigation methods.
* Report CPU timing with rotating order on matched inputs. Measure the cost of sensing and extra searches explicitly. Keep the ordinary wait control even when it wins. All adaptation is within a single mission.

## Related work

The [first protocol](LOOP_PROTOCOL.md#why-this-experiment) discusses safe interval planning, incomplete terrain, liveness witnesses and motion control. In particular [Biere, Artho and Schuppan](https://cse.usf.edu/~haozheng/teach/cda5416/doc/Biere2002-live2safety.pdf) exploit recurrence in full-state verification. The variable here is a partial observation with a bounded number of possible hidden phases. The argument uses elementary counting, deterministic shortest paths and finite automata. No claim is made to have invented those methods.

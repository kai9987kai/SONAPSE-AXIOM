# Research hypotheses

## Motion studies

The [native validation plan](research/ROUTE_VALIDATION.md) required exact agreement, retaining incorrect orders and reconciling three motion policies with earlier scores. Both Windows targets passed. The [return disagreements](research/ROUTE_RESULTS.md) were identified retrospectively. This deployment test did not select a controller.

The [first plan](research/LOOP_PROTOCOL.md) required a positive lower 95% endpoint against the original planner and no original successes lost. Six alternating movements passed. Its errors motivated the [second plan](research/CONTACT_PROTOCOL.md), which used new maps and random initial phases. First contact failed the lower endpoint criterion against six moves. The [packed bank](research/CONTACT_RESULTS.md) was a secondary comparison. Post-hoc full-state checks do not change the decisions.

## Additional tests of adaptive trust

The [EX1 protocol](research/EXCHANGE_PROTOCOL.md) and the subsequent [EXG1 protocol](research/LEARN_EXCHANGE_PROTOCOL.md) record separate decisions made before their respective runs. EX1 failed its overall criteria. EXG1 met its own tolerances and improved on fixed rank under drift. The [secondary recovery plan](docs/verification/RECOVERY_PLAN.md) uses known trials to characterise carry-over, without changing either outcome. These are internal versioned plans. [Read results](research/EXCHANGE_RESULTS.md).

## Sensor and memory tests

| Question | Prior decision rule or diagnostic | Disposition |
|---|---|---|
| Can operand selection improve training from terminal answers? | [128 interactions, credit vs random](research/OUTCOME_PROTOCOL.md) | Primary comparison failed. |
| Can a small query menu match a full search? | [Two clean replies, one-point tolerance](research/TRANSFER_PROTOCOL.md) | Four triples met the target on both groups. The later [one-time width increase](research/BIT_BUDGET_PROTOCOL.md) missed a downstream target. |
| Does feedback help away from the original training source? | [Pen](research/ANNOTATION_PROTOCOL.md) and [speech](research/SPEECH_PROTOCOL.md), paired support pools | The pen criterion failed jointly. The speech interaction gain held on both groups. Equal reply bits favoured direct labels. |
| Can uncertain correspondence be incorporated without blindly pairing the modalities? | [Mixture averaged across four regimes](research/ALIGNMENT_PROTOCOL.md) | Positive average against speech, loss on unrelated data. |
| How should a controller spend a single byte? | [251 matching groups vs confidence, 20 models × 40 streams](research/FACES_PROTOCOL.md) | Positive gain. Failed the joint two-point comparison to numeric Bayes. |
| Can an integer decision preserve the floating outcome within half a point? | [Paired criterion on the reused 40 streams](research/FIXED_FACES_PROTOCOL.md) | Both lower bounds exceeded −0.5 points. Individual orders changed. |
| Is a one-step forecast sufficient for decisions? | [Analytical diagnostic and endpoint perturbation](research/OBSERVABILITY.md) | Counterexample in the larger family. The deployed one-byte family has distinct signatures. |

Each link documents scope and timing. Local Git ordering records the sequence of decisions. The [results](research/RESULTS.md) label follow-ups and reused samples. None of these is an externally registered clinical or population study.

## Original pilot

1. A supervised sensor decoder plus an explicit interpreter generalises across operator sequences withheld during training better than compact end-to-end predictors. Compare A6 with A0, A1, A2 and A5 over frozen two- and four-step sequences under near-parameter and storage ceilings.
2. Replacing the software interpreter with verified threshold circuits may improve resource efficiency without changing exact outputs. Compare A6 with A3-L on identical decoded inputs. Report compiler gates and interpreter operations separately from measured latencies.
3. The sparse recurrent correction improves noisy perception over independent token decoding. Compare A7 with A6 and run modular, degree-matched and random topology controls.
4. Local calibration and associative retrieval recover shifted sensor performance from a fixed labeled support allowance. Check shift accuracy and retention of unchanged cases. Compare with a conventional matched filter using the same allowance.
5. Packed low-bit weights retain precision on finite perception and action parity fixtures. Compare matched FP32 A10 and packed A11 as well as row and matrix variants.

The structural split and comparisons are defined in the executable protocol. They are a pilot analysis plan and were not registered with an outside service. Multiple related contrasts are descriptive.

## Objective

For a policy distribution π and labeled output y, `L_task = E[-log π(y|x)]`.
The pilot decoder uses `L_distillation = T² E[KL(softmax(z_teacher/T) || softmax(z_student/T))]`.
A candidate joint objective is `L_total = L_task + λ₁L_distillation + λ₂L_complexity + λ₃L_stability + λ₄L_routing + λ₅L_forgetting`.

- `L_complexity = B/B_cap + W/W_cap`, with total inference assets B and a measured operation or latency proxy W.
- `L_stability = E[max(0, ||a[t+1]-a[t]||₂-δ)²]`, evaluated across registered recurrent traces.
- `L_routing = E[Σ c[module] × 1(module executed)]`, using a fixed module cost schedule.
- `L_forgetting = E_old[max(0, ℓ_new(x,y) - ℓ_reference(x,y))]`, with reference fixed before adaptation.

The decoder uses a 0.35 mixture weight and temperature 2, paired with weight 0. Sparse stability and storage use hard limits. Precision is searched explicitly. The joint objective, full coefficient sweeps and directly matched compute are future comparisons.

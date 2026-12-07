# Research hypotheses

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

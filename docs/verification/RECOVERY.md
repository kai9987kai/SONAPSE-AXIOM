# The price of keeping trust across a switch

Kai William Piper · SONAPSE-AXIOM · [Open the offline calculation](recovery-lab.html) · [Analysis plan](RECOVERY_PLAN.md) · [Source](recovery.py) · [Complete results](recovery.json)

## A distinction the initial bound leaves open

[EXG1](../../research/EXG_BOUND.md) can restrict memory's influence to two possible orders, or permit any answer when previous sensor evidence appears consistent. Imagine that a working camera rig is suddenly rewired uniformly and independently on **every subsequent trip**. The model has already accumulated confidence. The fresh-start guarantee does not immediately apply.

**From the most confident initial state, the deployment rule needs 13 independent updates to certify the 1/256 cap using the comparison process.** The upper probability is 0.436789% after 12 and 0.381294% after 13, straddling 0.390625%. Count updates *before* making the next decision. This is a conservative certificate on permission at a fixed time. The empirical gate can close earlier. A late delivery can still occur even if permission is never given.

The fixed rank rule recovers this bound after four updates. More surprisingly, there are **19 legal learned programs** that satisfy the cap from a fresh reset yet never reach it in finite time from the top of the comparison process. Their upper bounds approach the target from above. These are design alternatives, not selected deployment programs.

Download the [single-file explorer](recovery-lab.html) and open it in a browser. Compare `33 33 33 33` with `19 19 19 19`. Both have the same stationary bound, but the second rule can hold a level on inconclusive evidence. Slide the number of fresh observations or enter any of the four-byte programs. The chart uses exact integer tests and a log scale. It works without network access.

## Why a stationary guarantee can take forever to recover

Let $K$ be the [five-level comparison kernel](../../research/EXG_BOUND.md#domination-from-reset) obtained by ignoring failed singleton checks and supplying independent uniform ranks in 1–12. Let $f(i)$ indicate level 4. From any old state the actual probability of permission after $k$ fresh updates is bounded by

$$b_k=(K^k f)(4).$$

Since the kernel preserves increasing functions, $K^k f$ is increasing. The top entry dominates its stationary mean $\pi_4$ and cannot increase from one step to the next, since it is averaged over a row of $K$. Irreducibility and a positive reset probability at every level give $b_k\to\pi_4$. Thus when $\pi_4$ is strictly smaller than the cap, some finite $k$ suffices. Equality needs a separate argument.

For any function $g$ define its four adjacent differences $\Delta g(i)=g(i)-g(i-1)$ for $i=1,\ldots,4$. Write

$$D_{ij}=\sum_{\ell=j}^4 (K_{i\ell}-K_{i-1,\ell}).$$

Summation over cumulative thresholds gives $\Delta(Kg)=D\Delta g$. All entries are nonnegative. Each superdiagonal entry $D_{i,i+1}=u_i/12$ is strictly positive. The four diagonal entries are $D_{ii}=(v_i-u_{i-1})/12$. Here $u_i$ promotes at level $i$ and $v_i$ retains that level.

If any diagonal is positive there is a positive path of **every length** ending at index 4. For a long path, stay at the positive diagonal then use the superdiagonal steps. For a shorter path, start closer to 4. Since $\Delta f$ has only its last entry positive, $D^k\Delta f$ cannot vanish. The function $K^k f$ is therefore nonconstant and increasing for every finite $k$. Its largest entry strictly exceeds its stationary mean because every level has positive stationary mass. When $\pi_4=1/256$, no finite $k$ can certify the threshold via this chain.

If all diagonals vanish, $v_i=u_{i-1}$ throughout. Monotonicity of $v$ and $u_{i-1}\leq v_{i-1}$ force constant thresholds. On the boundary only `33 33 33 33` remains. Four consecutive top-quarter observations determine the open state regardless of initial level. At three steps the top-state probability is still 1/64. The finite recovery time of four is exact.

This argument concerns the ideal comparison kernel. It does not prove that a particular sensor can attain the worst case, or that an actual controller with a boundary rule is stuck.

## Finite enumeration

[Python verification](recovery.py) enumerates the legal thresholds, checks both candidate hashes against the fit, forms the integer matrix $12K$, verifies monotonicity and evaluates powers on the column $f$. It compares adjacent numerators to the exact threshold at the first crossing. The [browser implementation](recovery-lab.html) propagates a distribution from level 4 in the opposite direction of multiplication. The [browser test](check_recovery_ui.py) compares both the exact stationary fraction and the classification or first passage of all 18,201 legal programs. No simulation or floating-point tolerance decides a threshold.

| Population | Count | Result from a previously open state |
|---|---:|---|
| Above cap at stationarity | 15,828 | Rejected |
| Below cap at stationarity | 2,353 | All reach the cap within 36 updates |
| Equal to cap, constant thresholds | 1 | Four updates |
| Equal to cap, positive diagonal in $D$ | 19 | Strict excess at every finite time |
| Fitted rules over the 20 paired sensors | 20 | Four fits at 13 steps, nine at 14, six at 16, one at 26 |

The last row is a subset of the preceding design space with repeated programs. The latest first passage is 36 for 12 programs including `13 23 37 29`. No program remained unresolved at the search cutoff. The result concerns *first crossing of a probability bound*, never time until every trajectory has reset.

## What happened in the simulator

This is a **secondary reanalysis**. It uses [earlier EX1 trajectories](../../reports/exchange-v1/receipt.json) and [already fitted EXG1 thresholds](../../reports/learn-exchange-v1/receipt.json). There are no additional writers, speakers, streams or model fits. Support selection does not depend on the confidence level, so archived ranks and projected supports suffice to recompute every level. The checker reproduces the complete fixed byte and output histories before applying the new rule. Observations and future worlds are independent of earlier actions in this task. Delivery counts reuse the same recorded return condition. These assumptions would need retesting in an action-dependent setting.

| Digits | Schedule | Learned delivery | Fixed delivery | Learned − fixed, pp | SD over 20 fits / 40 streams, pp |
|---|---|---:|---:|---:|---:|
| 0–3 | 8% redraw | 86.042% | 85.652% | +0.390 | 0.116 / 0.384 |
| 0–3 | Independent | 56.505% | 56.505% | 0 | 0 / 0 |
| 0–3 | Bursts | 71.721% | 71.567% | +0.153 | 0.071 / 0.306 |
| 0–3 | Swaps with biased erasure | 70.840% | 70.911% | −0.071 | 0.070 / 0.252 |
| 6–9 | 8% redraw | 81.279% | 80.805% | +0.475 | 0.123 / 0.603 |
| 6–9 | Independent | 54.135% | 54.135% | 0 | 0 / 0 |
| 6–9 | Bursts | 67.995% | 67.870% | +0.125 | 0.076 / 0.346 |
| 6–9 | Swaps with biased erasure | 66.815% | 66.772% | +0.043 | 0.056 / 0.221 |

Differences use unrounded rates. The exchange pattern matters. The advantage over the fixed rule on gradual drift weakens in bursts and reverses in one group under the biased swaps. The repeat-only rule remains stronger under bursts at 71.810% and 68.217%. The 192-byte reference reaches 75.872% and 71.355% under swaps.

### Unannounced switch

Each 128-trip stream has two 32-trip independent phases following drift. The first decision of each such phase has zero fresh updates. Each row below aggregates 20 models × 40 streams × two switch points. The 20 models observe the same worlds. The 1,600 decisions are dependent.

| Digits | Open on first fresh decision | Changed from restricted order | Paired-order effect vs memory off | Raw deliveries | Deliveries clearing the level |
|---|---:|---:|---:|---:|---:|
| 0–3 | 689 / 1,600 | 43 | −1.094 pp | 807 | 833 |
| 6–9 | 659 / 1,600 | 43 | −1.406 pp | 839 | 877 |

The paired-order effect averages both equally likely hidden orientations of that trip and scores the difference from the memoryless prediction. The unobserved alternate contributes no extra sample. All 102 and 49 departures from the restricted choice across the entire independent phases occurred on the first four decisions in their respective groups. This observation does not tighten the worst-case proof.

Clearing **only the confidence level** at the two boundaries, while retaining the support, yields 29,874 versus 29,822 and 27,738 versus 27,700 deliveries across 51,200 independent-phase decisions per group. That intervention uses an external switch signal. No deployed controller sees it. For genuinely separate streams the documented action is to start a fresh byte at 154. The test leaves the original models and review criteria unchanged.

### Reproduce

Run from the source root with NumPy. The second command needs Playwright and a local Chromium installation. Use `--browser` to provide an installed executable when needed.

```powershell
python -m docs.verification.recovery --check
python -m docs.verification.check_recovery_ui
```

[All per-lag and per-seed results](recovery.json) · [Offline browser checks](recovery-ui.json) · [Original EXG1 experiment](../../research/EXCHANGE_RESULTS.md)

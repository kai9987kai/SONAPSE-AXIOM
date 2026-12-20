# Can a model leave an observation unread without changing its future answers?

This combines the [switching router](SWITCHING_PROTOCOL.md), [order model](ALIGNMENT_PROTOCOL.md) and [optical decision certificate](ACQUISITION_PROTOCOL.md). Earlier results are known. The [configuration](../configs/deferred.json) and analysis below precede this test. No training or model selection on these streams.

## Reason to test

A camera frame can be irrelevant to today's decision and informative for tomorrow's sensor calibration. For example, even an expression whose output is constant can carry strong evidence about whether two channels are aligned. Replacing an unread frame by neutral evidence generally changes the filter. This is a problem for confidence gating even with a valid current-action certificate.

We test a different contract. Allow random access to a bounded archive of earlier frames, while forbidding future access. Demand exactly the same **causal actions** as a specified full filter. The deferred algorithm may ask for a past frame when a later decision needs it. It does not promise the same belief state, calibrated probabilities, permanent deletion of the past, or a latency benefit.

## Foundation

[Fitted history guarantees in Yang et al., Sensors, December 2026](https://www.mdpi.com/1424-8220/26/24/7822) address the increase in conditional classification loss when sharing queries under a budget. [Aronsson, Rahbar and Haghir Chehreghani, IJCAI 2026](https://ijcai.org/proceedings/2026/860) organise active feature acquisition as a sequential decision problem. [Douc et al.](https://arxiv.org/abs/math/0703836) give conditions for forgetting an initial HMM distribution. A contraction in distribution by itself need not preserve a small-margin action. [De Bock and de Cooman](https://arxiv.org/abs/1210.1791) address maximal state sequences under imprecise local models. Here transition and observation equations are fixed. We use the standard [HMM message recursion](https://www.cs.cmu.edu/~15281/coursenotes/hmm_pf/), multi-affine interpolation and a finite convex hull. The proposed combination is a local investigation with no priority or prior-art completeness claim.

## Decision test

Let $T$ be the positive row-stochastic transition on three hazard modes and four order regimes. Its two resets and initial uniform distribution are exactly those in the switching study. Let $s$ include both mode and regime. For frame $t$, $F_t(s,y)$ is the unnormalised order-specific mass on answer $y$ computed from the speech probabilities, operands and four optical distributions. Write $e_t(s)=\sum_y F_t(s,y)$. The unrelated regime integrates out all images. Other regimes average over their group of permutations. Scale the three matched likelihood ratios by $4^4$ as in the order study. The mode has no direct effect on observation likelihoods.

For any $j\le t$ the full causal output is the first argmax of

$$p_{j-1} T\operatorname{diag}(e_j)T \cdots \operatorname{diag}(e_{t-1}) T F_t$$

where $p_{j-1}$ is a normalised posterior and for $j=t$ the expression is simply $p_{t-1} T F_t$. Positive global rescaling of a message does not affect this decision.

Work backwards. Start at the current frame. Test every point mass for the unknown prefix state and every hard assignment for the unread positions of **this one frame**. At time zero use only the specified initial prior. If an answer wins by more than the guard for all those cases, return it. Otherwise reveal the next image from left to right until successful or this frame is complete. A completed frame allows one more multiplication backwards, using just the earlier frame's evidence. Now apply the same test one frame earlier. Reuse previous observations, never read one twice. Use the conventional full causal arithmetic on an unresolved numerical boundary.

For any fixed answer and rival the unnormalised difference is linear in the prefix distribution and separately affine in each unknown optical distribution. Therefore the difference at a soft input is a convex combination of its vertex differences. A strictly positive minimum proves the action invariant, even if the actual prefix is far from uniform. As the suffix is held fixed, **only one frame's unknowns occur in a check**, regardless of the number of gaps earlier in the stream. This gives a linear worst-case number of frame checks per output, hence quadratic across a stream. The condition is sufficient and can be conservative for achievable prefix distributions. Real-arithmetic reasoning and empirical floating-point verification are separate. Apply the 10⁻⁸ guard to each normalised vertex lead and test every released decision against an independent dense forward filter.

## Locked comparisons

Use the same 20 frozen classifiers per alphabet, with 1,024 new spoken programs per alphabet, split into four independent 256-step sequences. Use independent uniform digit and operand draws. Reuse the same underlying programs in four schedules. At each frame use the appropriate new synthetic link from the alignment generator. Always sample the first regime uniformly. Blocks redraw the regime uniformly with probability 0.08. Independent schedules redraw on every frame. Alternating schedules switch between these rules every 64 frames with the starting phase counterbalanced across sequences. Forced schedules draw a different regime every time. Every decoder lacks access to the schedule, boundaries within the stream, true links, classes and outcomes. The start of a fresh sequence is public.

* Full observations with the adaptive filter, the fixed 0.05 filter, the memoryless order model, speech alone and blind pairing. Add an explicitly privileged control given the true regime but no true permutation.
* Deferred observations with the adaptive filter, left-to-right single reads (primary) and a control revealing all four whenever a request is necessary. No implicit flush at episode end. Count both immediate and retroactive reads against the same budget.
* A no-revisit control uses its current predictive prior and the same current-action test. Permanently marginalise remaining images using uniform optical inputs at each step. Count diverging **future** decisions, whether helped or harmed, against the full adaptive reference. Also run a control that computes every current answer densely with the same approximate prior to verify that any discrepancy arises from state evolution.

Primary acquisition gate per alphabet requires zero action differences for both deferred policies and mean total reads under 60% of full reads for single-image deferral, using the upper two-sided 95% Student limit over the 20 seed means averaged over all schedules. The separate adaptation gate requires a positive lower limit for full adaptive accuracy minus the memoryless order model on blocks and a lower limit above −0.5 percentage points on independent links. Both alphabets must pass for either joint claim. Other comparisons are descriptive.

Report means, paired differences, individual seeds, changed-regime accuracy, replay delays, intervals, explicit read time for every frame and slot, peak state accounting and independent mathematical witness checks. Time five interleaved repeats on seed 211, including the real optical decoder on a fixed representative sequence for each alphabet. Report the cost of certification separately from observations, including any regressions. Compare the same start and end boundary. Do not claim sub-5 KB online state or a free archive. No material is sent to an external service during inference.

# When should the router trust its last context?

This follow-up to [stream-v1](../reports/streams-v1.json) uses the same ten restored AXC1 banks and entirely new synthetic sensor trajectories. The original filter improves average accuracy in persistent noise, loses on independent contexts and lags on the very first observation after a switch. We know those results. Fix these questions and thresholds before running the new trajectories.

## Mechanism and references

* [Wilson, Nassar and Gold (2010)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2966286/) infer a change hazard above the ordinary latent process. AXIOM uses a finite set of reset probabilities and a factorised hidden Markov chain. This discretisation avoids an unbounded history over change times.
* [Zhou et al., ICML 2026](https://proceedings.mlr.press/v306/zhou26be.html) distinguish post-change recovery from aggregate performance. Report switch performance separately. Their excess-risk bounds do not apply directly to this synthetic fixture.
* [RDumb++ (2026 preprint)](https://arxiv.org/abs/2601.15544) uses entropy or divergence to initiate resets. Here only context weights change online. This study does not reproduce their benchmark or system.
* [Rabiner (1989)](https://www.ee.columbia.edu/~dpwe/e6820/papers/Rabiner89-hmm.pdf) gives the sum-product forward recurrence. For the three hazard modes and four contexts we can multiply a 3 by 4 state in linear work, without a dense 12 by 12 matrix.

The router tracks a joint posterior on hazard mode and context. First mix each mode with the uniform-mode reset at rate 0.01, preserving the context marginal. Then mix each row with the uniform-context reset at that mode's hazard (0.05, 0.3 or 1). Multiply by the current sensor evidence from the existing bank and normalise. Average answer distributions over the filtered context marginal. At no point does the router receive a regime name, boundary, target operation, future program or answer. Prior mass is uniform, including at stream start. A static mixture uses mode reset rate zero. Compare against each fixed mode. The original raw evidence is a surrogate for class likelihoods, with imperfect calibration.

## Frozen contrasts

Use all ten saved credit-bank seeds and four trajectories per bank, with the controls sharing every observation. Generate 1,024 two-operation tasks per trajectory. Use the original source, shifted and two rotated codebooks, amplitude jitter and additive noise. Vary only the schedule and fresh RNG streams. For blocks, reset to uniform context with probability .08 at each task. For independent inputs, draw a fresh context every step. Alternating streams switch between these two dynamics every 128 tasks, counterbalancing which comes first. For the stress condition draw a different context at every step. The last condition violates the model's assumption that persistence is nonnegative. New draws can repeat the old context in the first three regimes.

At standard deviation 1.5 the two primary contrasts use answer accuracy. On independent data require the adaptive router to lose less than one percentage point against the memoryless control. On blocks require it to gain over the memoryless control and lose less than one percentage point against the .05 filter. Use lower endpoints of paired two-sided 95% Student intervals over ten bank means. Require **all three** inequalities for the combined claim. Report every outcome. The margin is an engineering choice for this local pilot. No model changes follow from the gate.

Secondary measures include first-after-switch accuracy, the first eight trials of each new schedule, held-out answer log loss and context accuracy. Record the mean inferred reset probability, prequential evidence cost, latency, accuracy of the static mixture and .3 control, and the stress and lower-noise results. Include a deliberately privileged comparator that observes the active regime's reset probability. It still has no access to true symbols or answers. The switch condition is evaluated on actual changed context, which can differ from a reset event.

## Accounting and checks

For H modes with uniform probability at the start and share s, a path of length T with m mode changes has weight
`H^-1 (s/H)^m (1-s+s/H)^(T-1-m)`. The marginal likelihood includes this path, so the adaptive router's cumulative negative log evidence cannot exceed the cost of that path plus its negative log prior. This algebraic check holds for positive sensor likelihoods scaled by common per-step factors. It gives no such guarantee on classification error or target log loss. Compare the bound against each included fixed hazard. Check a tiny case by full trajectory enumeration, compare chunked and one-shot inference, compare a compiled kernel with the NumPy reference, and report any mismatches.

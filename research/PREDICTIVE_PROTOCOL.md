# Choosing a calibration question for the downstream task

Frozen after the imperfect transfer recorded by `bit-budget-v1`, before this evaluation. Use the same fixed recognisers but a new stream offset. Reporting this as an independent writer cohort would be incorrect. All twenty models per alphabet appear, each paired with 192 episodes using 16 separate four-step scoring problems per episode. Use truthful replies and 1% uniform visual mixing.

## Hypothesis and method

A greedy question can maximise information about the hidden mapping while giving little useful information about downstream answers. [Bickford Smith et al., AISTATS 2023](https://proceedings.mlr.press/v206/bickfordsmith23a/bickfordsmith23a.pdf) distinguish predictive information from information about parameters. [Tan, Du and Buntine, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/5a7b238ba0f6502e5d6be14424b20ded-Abstract.html) compare proper scoring rules including negative squared error. We use a quadratic predictive utility with exact program averaging under a simple surrogate population.

For a hypothetical future length-four program, draw identities and operands independently and uniformly and assume perfect future recognition. Compile the probability $K_{uv}$ that two mappings $u,v$ give the same answer. The 24 by 24 matrix is a Gram matrix of indicator outputs averaged over programs. By exchangeability of digit names it needs only 24 relative permutations. Starting with identical uniform accumulators, propagate the product of two eight-state machines with shared random digit and operand inputs. Use integer counts. No scoring image, example, operand or answer is visible in this construction.

Let $w$ denote the mapping posterior and $z_y(u)=w_u P(y\mid u)$ for the possible reply $y$. Given $y$, the mean squared norm of the predicted answer distribution is $(z_y^T K z_y)/(\mathbf1^T z_y)^2$. Thus expected reduction in multiclass Brier loss is

$$\sum_{y:P(y)>0}\frac{z_y^T K z_y}{\mathbf1^T z_y}-w^T K w.$$

Use this one-step objective on both questions. Controls use $K=I$ to target the mapping itself or maximise mapping mutual information. They all use the same candidate sets. This surrogate does not account for future recognition errors or nonuniform glyph frequencies. All three objectives are convex functions of the posterior up to a prior-dependent constant. A partition refinement cannot decrease their expected utilities for truthful replies by conditional Jensen. A bitset comparison of all 16 ordered operator pairs reduces 512 and 4,096 possible triples to 107 and 62 maximal distinct partitions, respectively. Recheck in code. Exact ties are resolved by increasing operand index after rounding to 12 decimal places. This tie convention matters for two questions.

## Comparisons

For each objective, test three then three bits, four then three, three then four and four then four. At equal reply cost of seven bits compare allocating the wider question early and late. Repeat the earlier three-bit, always-wide and one-extra-bit compact rules on the same images. Charge the full response width. Record the acquisition overhead separately. The target remains three-bit arithmetic. The new method trades extra search for better decisions, and a short menu could still win on cost.

* Primary predictive check at four then three: require the paired 95% Student interval for predictive minus information Brier loss to lie below zero for **each** alphabet. Lower is better. Use per-seed means, paired across identical trajectories.
* Secondary accuracy check: compare predictive four then three with predictive four then four using a one-point noninferiority margin. Separately check timing of the extra bit, identity versus predictive utility, and the three compact policies. Require both alphabets for a cross-alphabet claim. Keep negative and inconclusive effects.
* Retain answer accuracy, answer Brier loss, mapping accuracy, costs and transcripts. Check the kernel against independently enumerated one- and two-step programs and a dense product-state recurrence. Verify that the reduced catalogue attains the same one-step utility as the full set on nonuniform posterior fixtures. Do not mistake an exact expectation under a hypothetical future population for a guarantee on real images.

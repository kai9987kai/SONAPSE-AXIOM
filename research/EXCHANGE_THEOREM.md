# When forgetting is optional

Kai William Piper · SONAPSE-AXIOM · [study plan](EXCHANGE_PROTOCOL.md) · [integer likelihoods](FIXED_FACES_PROTOCOL.md)

**Question.** On a trip with two unheard instructions, can a controller use a possibly very wrong history while preserving the expected accuracy of a memoryless controller whenever the cameras are independently rewired?

Yes, under an explicit symmetry. Keep the two audible decisions and the *unordered* pair of other decisions from the memoryless rule. Let memory choose their order. For example, if the baseline chooses `2 0 1 3` with the middle two inputs missing, the admissible decisions are `2 0 1 3` and `2 1 0 3`. Either can be better when the past is relevant.

The result below is about zero-one loss for an entire order on an exogenous stream. The learner cannot choose its next observations through its actions. Return times and costs belong to a separate decision problem.

## A maximal class of conditional guarantees

Fix all available information $I$, including the previous state, the packet and any side information. Let $X$ be the true word, $b$ a baseline output, and $G$ a known finite permutation group acting on words. A randomized policy uses randomness conditionally independent of $X$ given $I$. Suppose the conditional law of $X$ is invariant under $G$.

**Claim.** A policy is at least as accurate as $b$ for **every** invariant conditional law if and only if it puts all its mass on the orbit $O=Gb$. In that case the accuracies are equal for each such law.

*Proof.* The probabilities of all words in $O$ are equal. Randomizing among them leaves the hit probability unchanged. Conversely consider the uniform law on $O$. Its baseline hit probability is $1/|O|$. A policy assigning mass $q$ outside $O$ attains $(1-q)/|O|$. In fact the largest possible loss over invariant conditional laws is **exactly** $q/|O|$. For an arbitrary invariant law, the baseline hit probability is at most $1/|O|$, and choices outside the orbit have nonnegative reward. This proves the upper bound and its attainability. The necessity statement is over the entire class of invariant conditional laws. A fixed generative model can permit more actions.

In this application $G$ consists of the identity and the transposition $\tau$ of the two hidden slots. Even without invariance, for any strict choice $a\in O$,

$$|P(X=a\mid I)-P(X=b\mid I)| \leq \mathrm{TV}(P_{X\mid I},\tau P_{X\mid I}).$$

This follows by comparing the two laws on the singleton event $X=b$. The constant one is sharp for probability concentrated on a single non-fixed point. Approximate symmetry is an assumption that must be checked separately.

## Why the independent generator satisfies it

Write $p(i)$ for the camera connected to slot $i$. Condition on the earlier history, board and mask. Swap the two hidden tasks, including their raw examples, and use $p'=p\circ\tau$. Every camera still receives the very same example. The unmasked voice readings remain untouched. Thus the entire observed packet stays unchanged. Independent identically distributed slot draws, exogenous missingness and fresh uniform wiring give both worlds the same probability. Conditional invariance follows. The argument allows noisy sensors, arbitrary frozen classifier weights and nonuniform **mask frequencies**. It requires symmetry of the hidden slots given the mask. Missingness that depends on a particular hidden answer can break it.

No model confidence or sensor calibration appears in the argument. A controller can keep a very stale state and still satisfy it. In the matched exogenous environment, using the past to choose within this orbit cannot improve the expected accuracy under this null. Individual decisions can differ. Under persistent wiring this conditional invariance need not hold given the past.

**Hard-reading special case.** With perfect camera labels, perfect visible speech and consistent data, remove the two visible labels from the four-camera multiset. Every feasible word consists of those visible labels and the remaining unordered pair. Both orientations can be realised by composing a consistent permutation with $\tau$. Any full-support prior preserves a nonzero probability for at least one of those words. The unrestricted and restricted optimum coincide for a tie rule that picks the first maximum. No such identity is assumed for uncertain neural scores.

## Limited exceptions with no change label

Take a fixed incoming singleton assignment $p$. The likelihood $L_p$ is the product of two positive inner products at the visible slot assignments. Let

$$R_p=\#\{u\in S_4:L_u\ge L_p\}.$$

We include equal scores. Condition on the past, mask, speech and four **unordered** image readings. Under a fresh uniform assignment the displayed order is uniform over the 24 permutations, counting repeats. This needs position-independent sensor processing, as in AXF1. Camera-specific distortions can break the condition. Relabelling cameras only permutes the 24 likelihoods and sends $p$ to a uniform index. At most six indices have $R_p\le6$. Hence the rank test passes with conditional probability at most $1/4$. The incoming assignment must be chosen without the current packet. Additional requirements, including persistence of the projected singleton, can only reduce that probability. The exact permutation-test principle is classical. See [Hemerik and Goeman](https://doi.org/10.1007/s11749-017-0571-1).

An exception at trip $t$ requires passes on each of the preceding four trips. The assignment and the next eligibility condition can depend arbitrarily on earlier packets. Iterated conditioning gives

$$P(\text{exception at } t) \leq 4^{-4}=1/256$$

in a fully independent stream. Independence of the pass events is unnecessary. After $k$ consecutive fresh assignments **preceding** the decision, starting from arbitrary state, the bound is $4^{-\min(k,4)}$. On the first trip after a regime change, this gives only the trivial bound one. Beginning from reset there is no exception until the incoming streak reaches four.

The strict rule has zero expected accuracy difference from the baseline on a fresh trip. The exception can cost at most its probability in expected order accuracy. More precisely, if $A$ is the final action, the maximum conditional loss from the first claim gives the bound

$$\mathbb{E}\left[\frac{\mathbf 1\{A\notin Gb\}}{|Gb|}\right]\le P(\text{exception}).$$

This is a per-trip population bound for the specified process. It does not constrain how often a finite test run can contain an exception or the chance of at least one exception in a long lifetime.

## Delivery and counterfactuals

For any true word $x$ and strict action $a$,

$$\mathbf 1\{a=x\}+\mathbf 1\{a=\tau x\}=\mathbf 1\{b=x\}+\mathbf 1\{b=\tau x\}.$$

The two terms are a paired diagnostic. Mirror-only performance can be very poor even though the observations are identical. Neither world is additional independent evidence. If $D(a)$ is the indicator that a route returns by its deadline, conditional expected delivery differs by $P(X=b\mid I)[D(a)-D(b)]$ when both route outcomes are fixed given the conditioning. A change can cost up to half the disagreement probability when the two orientations differ and only one returns. We measure actual delivery separately. A certificate about score maximisation or expected order loss gives no universal delivery guarantee.

## Finite checks

Run `python -m experiments.exchange_checks`. This independent implementation enumerates the 36,864 combinations of mask, hidden assignment and task, the 9,528 distinct feasible hard packets, and 393,216 base-action versus truth comparisons over six masks. It checks all 3,456 mask, singleton and column-permutation combinations.

There are 12 ordered choices of two distinct camera positions. Each appears twice in the 24 likelihoods. Sorting those 12 values leaves 11 possible cuts between tie groups, giving $2^{11}=2,048$ patterns. The checker tests every pattern and all 80 incoming-streak and four-bit pass sequences. The conditioning and general group argument above are mathematical reasoning. The enumeration checks specific finite identities. Neither has been verified by an outside party or proof assistant.

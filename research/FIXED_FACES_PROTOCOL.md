# AXF1 · a deterministic one-byte controller with a verifiable fast path

This is a deployment study, motivated by a [post-hoc numerical audit](../reports/ties-v1/receipt.json). We know the performance of floating point methods on the 40 streams. Freeze a single new [contract](../configs/fixed_faces.json) before inspecting its accuracy or timing. Keep AXW1 and the earlier results unchanged.

## A fixed score for every possible itinerary

Use exactly the 251 [matching supports](FACES_PROTOCOL.md) ordered by size then bit mask. Reset value 250 denotes the full set. After an observation decode only one byte at the next step. Every nontrivial support has size $k\in\{1,2,4,6,12\}$. For hazard $h=2/25$, the predictive probability of permutation $\pi$ is

$$q(\pi) = \frac{1}{300} + \frac{23}{25k} \mathbf{1}[\pi\in S].$$

Each of the five sizes divides 276. Unnormalised integer weights are $w_\pi=1+(276/k)\mathbf{1}[\pi\in S]$ with sum 300. For the full set use 24 ones. Thus the entire family uses a bounded integer ratio. This observation is specific to the chosen 251 states and reset probability.

Retain AXS1 and AXG1 inference with fixed reduction order. Both use binary32 products and sequential binary32 additions without contraction. Voice adds bias last and image adds it first, matching the published C kernels. This portion remains floating point. The following probability rule replaces floating softmax. For gap $g=\max l-l_i$ evaluated in binary64, form $r=2^{30}-\lfloor 2^{14}\min(g,32)+1/2\rfloor$. Then replace $r$ by $\lfloor (r^2+2^{29})/2^{30}\rfloor$ sixteen times. This approximates the exponential by scaling and squaring the Euler limit. It is a declared inference rule. It does not compute the exact exponential. It differs from the range-reduced polynomial of [I-BERT](https://proceedings.mlr.press/v139/kim21d.html) and the integer approximations in [I-ViT](https://arxiv.org/abs/2207.01405). We use no upstream code.

Let $U=\sum_i r_i$. Smooth by one percent and apportion 512 units to the four scores using the exact integer ratios $512(396r_i+U)/(400U)$. Allocate remaining units by largest remainders and smallest class index. Then $U\le2^{32}$ and every apportionment numerator fits in 49 bits. At least one maximum has $r_i=2^{30}$. Each resulting count is positive. Separate arrays carry **two** observed speech rows and four image rows, with no erased samples.

For the two known speech positions V, compute

$$L_\pi = w_\pi\prod_{i\in V}\sum_c a_i(c)b_{\pi(i)}(c),\qquad
H(x) = \sum_\pi w_\pi H_\pi(x),\qquad
H_\pi(x)=\prod_{i\in V}a_i(x_i)\prod_{j=0}^3 b_{\pi(j)}(x_j).$$

Current readout uses the predictive weights, before the update. Choose the smallest base-four itinerary index maximising H. Store the next state by maximising $(2\sum_{\pi\in S'}L_\pi-\sum_\pi L_\pi)/|S'|$ over all 251 sets, breaking ties by identifier. Compare the signed cross products. This minimises exact posterior squared error within the family. The missing factors cancel. With $D=512$, $\sum_\pi L_\pi \le 300D^4$ and each cross product has magnitude at most $24\cdot300D^4$. All word scores are bounded by $300D^6=5,404,319,552,844,595,200<2^{63}$. Products, sums and bounds therefore fit when promoted before multiplication. The subtraction for the projection is signed. These are proofs for the integer decision problem, separate from the empirical sensor accuracy and compiler conformance.

## Strict winner certificate

For each permutation the factors of $H_\pi$ are independent across positions. Find the best class and next best at each position. Choose the leading word of the component with largest weighted maximum, breaking component ties by permutation index. Call it x. Every other word differs from x in at least one place. For a component whose best assignment is x, its largest competing score is obtained by changing just one position to the next best class, and taking the largest of these four products. A tied component has zero gap. For a component whose leader differs from x, its best competing score is its unrestricted maximum. Summing these separate bounds gives

$$\max_{y\ne x} H(y) \le \sum_\pi w_\pi \max_{y\ne x} H_\pi(y).$$

If $H(x)$ strictly exceeds this upper bound, x wins. Otherwise compute the exact mixture. The bound can be loose because different components may attain their maximum on incompatible words. This is an application of the elementary sum-of-maxima inequality. It does not require a calibrated softmax or a correct connection label.

## More efficient exhaustive control

The uniform part of the mixture is invariant under permutations of the word. There are $\binom{7}{3}=35$ distinct four-letter histograms. Tabulate 256 image products in camera order. Sum by histogram, accounting for repeated letters with the factor $\prod_c n_c!$. For each word add only the terms for the active support with multiplier $276/k$ unless the support is full. Multiply the resulting sum by the two observed speech counts. Compare this exact control with a direct 24 × 256 nested loop. Include model decoding and update costs when reporting end-to-end native timing. Compare both to the guarded histogram algorithm and report slowdowns. No speed claim from operation counts alone.

## Tests fixed in advance

1. Check every support and all permutation maps against separately generated Python masks. Exercise extreme and equal counts, symmetry ties, arbitrary erasure pairs, restarts, invalid identifiers, shortened frames and inconsistent but freshly checksummed metadata. Verify the direct per-word oracle against arbitrary-precision Python fixtures and the strict certificate. Distinguish empirical stress from exhaustive finite checks.
2. Replay [the 40 streams](../reports/faces-v1a/receipt.json) on both alphabets, schedules and all 20 trained model seeds. Record each chosen order, next state, strict certificate, alternative upper bound and delivery outcome. Compare the integer result with the archived floating 251-support controller, full Bayesian and one-byte confidence control. Report changes in both directions. Require a lower endpoint above −0.5 percentage points versus the float 251-support model under drift on both alphabets using the same crossed working interval. This only judges preservation of the earlier approximate controller. It does not rescue either earlier missed margin.
3. In Windows C99 compare full native outputs with the independent fixed Python calculation. Run all three approaches in x64 batches. Check packaged seed 211 against both x64 and ARM64 commands on all 20,480 input rows and interrupted streams. Do not remove any divergence. Require identical actions and next identifiers with the declared integer reference before release. Use nine interleaved samples for seed 211 per alphabet and schedule. Include a broad, exactly uniform stress input. Report storage and shared memory separately.
4. AXF1 is a separate magic and pinned version. No AXW1 file can opt in implicitly. The seed is fixed. If benefit, agreement or runtime criteria fail, preserve the outcome and label any experimental artifact accordingly. No claim about other arithmetic, general intelligence or new independent human data.

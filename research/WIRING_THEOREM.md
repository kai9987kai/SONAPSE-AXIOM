# A finite memory bound for tracking a changing wiring

**Result.** In the exact four-channel, two-erasure problem below, a deterministic causal machine that must output the **set of all most likely wirings**, including ties, needs exactly **899,375 distinguishable states**, or **20 bits** of fixed-width persistent memory. The result is a derivation with computer-checked finite premises. It is not a claim of literature priority or a machine-checked general proof.

There are two implementations. [The practical rule](../axiom/connectome/wiring.py) stores 16 ordinal connection strengths in **eight bytes** and never stores a transition table. The alternative packs an enumerative 20-bit identifier into three bytes. Its interpreter regenerates a shared catalogue with 2,939 nodes and 45,382 strict arcs. That large shared cost is excluded from the per-stream bound. Neither number is a total model size.

## Observation and reset model

A hidden permutation $\pi$ of four positions maps instruction $i$ to image $\pi(i)$. Start uniformly. Before each observation, retain the last permutation with probability $1-h_t$ or redraw uniformly with probability $h_t$, with **every** $0<h_t<1$. A redraw may return the same permutation. Four image labels are independent uniform symbols from a four-symbol alphabet. Exactly two instruction positions are revealed and show their true matched values. Their positions are known and selected independently of the permutation, with all six choices possible. A packet consists of the four image values, the two revealed positions and their values.

For each packet draw an edge $i\to j$ when position $i$ is erased or its observed label equals image $j$. The likelihood is the same positive constant for every perfect matching of this graph, and zero outside the set $S$ of these matchings. Only packets with nonempty $S$ occur in this ideal model. The later empirical experiment treats empty sets as missing evidence. It can also receive wrong but consistent labels.

## Why a local plasticity rule works

For $N$ possible wirings and an arbitrary compatible set $S_t$, the filtered posterior after observing the packet satisfies

$$p_t(\pi)\ \propto\ \mathbf 1[\pi\in S_t]\big((1-h_t)p_{t-1}(\pi)+h_t/N\big).$$

Every survivor now outranks every rejected wiring. All rejected wirings tie. Among survivors the previous ordering, including every tie, is preserved by the same strictly increasing affine map followed by common positive normalisation. Thus the posterior ranks permutations by the length of the longest most recent suffix on which they have never been rejected. At initialisation all lengths are zero. The rank requires neither the numerical hazard nor numerical posterior probabilities.

A permutation has survived a suffix exactly when **each of its edges** has survived that suffix. Its length is the minimum of the edge lengths. Every step increments the length on compatible edges and sets the others to zero. Store only the dense ordinal ranks of these lengths. Collapse equal lengths to one rank and use consecutive ranks from zero. The next update preserves their order on surviving edges and puts every contradicted edge strictly below them. The best wiring maximises the minimum edge rank. This reduces a temporal problem to a bottleneck matching problem. With $n^2$ edges one can use $n^2\lceil\log_2(n^2)\rceil$ bits for all ranks, independent of stream length. The same argument holds for a finite family of nonempty edge subsets with a uniform reset and conjunctions of hard constraints. A general readout can test perfect matchings in successively stricter threshold graphs. Here there are only 24 permutations to inspect.

## Counting the reachable orders

Write $\Omega$ for all 24 wirings. A weak order can be stored as the strictly nested nonempty upper sets of its distinct score levels, ending in $\Omega$. Equivalently, start at $\Omega$, intersect with the latest compatible set, then continue intersecting with successively earlier compatible sets. Ignore repetitions and stop before the first empty set. This produces the same chain in reverse order, by the suffix argument.

Let $\mathcal S$ be the collection of distinct valid one-step sets. Form a directed acyclic graph whose root is $\Omega$. Connect $A$ to each distinct $B=A\cap S$ with $S\in\mathcal S$ and $\varnothing\ne B\subsetneq A$. Every history yields a path from the root. Conversely, choose a witnessing packet for each arc on any path, then feed them in reverse chronological traversal order, so the root's first arc is the **last** observation. Those packets can occur with positive probability because every transition has full support. The path is recovered exactly. Paths differing in even one strict upper set specify different weak orders.

Each node allows the path to terminate. Thus $C(A)=1+\sum_{A\to B} C(B)$. The runtime orders child masks numerically, allocates rank 0 to stopping, and uses consecutive intervals of lengths $C(B)$ for the subtrees. Adding the offsets ranks a path, subtracting them unpacks it. To update the code, intersect each stored upper set with the new event, remove empty sets and duplicates, and append $\Omega$ if needed. By the update rule this is a deterministic causal algorithm. Distinct paths to one node count separately.

## Why two of these states cannot merge

Future observations with nonempty intersection $M$ preserve the ordering within $M$. All wirings outside $M$ fail at least one of the new constraints and have shorter surviving suffixes. Therefore a continuation with intersection exactly $\{\pi,\sigma\}$ reveals the ordering of the two members, including equality, through the final best set alone.

Of the 276 unordered pairs, **240 have such a continuation**. For each of the other 36 pairs, the union of the two edge sets also supports a complementary pair $\{\alpha,\beta\}$ with the very same union. All four comparisons from the first pair to the complementary pair are individually observable. If $r$ is the minimum edge score of a matching, then

$$\min(r_\pi,r_\sigma)=\min(r_\alpha,r_\beta),$$

since each side is the minimum edge rank on the same union. The two observable comparisons against $\alpha,\beta$ say whether $r_\pi$ strictly exceeds that common minimum. They say the same for $r_\sigma$. At most one can strictly exceed it. If neither does, the two are tied. This recovers every missing comparison.

Consequently two different reachable weak orders must differ on some observable pair. Appending its witnessing continuation produces different best sets, so the histories cannot occupy the same deterministic state. This is a distinguishable-suffix lower bound. Counting gives

$$2^{19}<899{,}375=C(\Omega)<2^{20}.$$

The constructive encoding meets the bound. It concerns persistent information between observations with no external history available. It counts neither the current input, output bus, fixed program, transient workspace nor the common decoding catalogue. A system returning just one tie-broken action, accepting errors, storing a history elsewhere or modelling soft likelihoods has a different specification.

## Verification and limits

Run `python -m scripts.check_wiring --output reports/wiring-v1 --check`. The [certificate](../reports/wiring-v1/certificate.json) records the complementary pairs, counts and ordered path digest. The check constructs a table for every 16-edge graph by a subset transform. It enumerates all 24,576 raw packets, including 9,528 possible packets giving 311 distinct supports. Intersections in the verifier operate on edge graphs. Counts use incoming paths in decreasing cardinality, independently of the runtime's outgoing recursion. It checks every pair witness, all possible four-way weak comparisons under the common-minimum condition, and every reachable identifier in both directions. Separately, 2,048 simulated updates compare both implementations to an integer Bayesian recursion with changing rational hazards. These numerical examples are sampled. The symbolic monotonicity argument covers every admissible hazard sequence. The script does not execute every one of the roughly 280 million state/event combinations.

At $h_t=1$ the survivor order is erased. At $h_t=0$ the posterior can rule out every new observation. Nonuniform resets, unequal positive likelihoods, missingness that depends on the wiring, delivery delay and losses attached to the final route can all change the best predictor. In particular, most likely wiring and most likely **item sequence** can disagree. Treat the rank rule as a testable approximation with real recognisers.

## Relation to existing work

[Schumitsch et al.](https://robots.stanford.edu/papers/schumitch-data-assoc05.pdf) associate tracks using a numerical information matrix. [Huang et al.](https://jmlr.org/papers/v10/huang09a.html) represent distributions over permutations in the Fourier domain. Our hard update preserves order only. [Panagiotas et al.](https://ssomesh.github.io/docs/papers/esa23.pdf) study bottleneck matching algorithms. Sequence ranking and distinguishable continuations follow established [enumerative coding](https://isl.stanford.edu/~cover/papers/transIT/0073cove.pdf) and [finite-state minimisation](https://web.stanford.edu/class/archive/cs/cs103/cs103.1264/guide_to_myhill_nerode) principles. The finite instance, counting argument, rank implementation and checks are project work.

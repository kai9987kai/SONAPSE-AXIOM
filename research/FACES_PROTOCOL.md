# How much wiring history fits in a byte?

We have observed the [ordinal results](../reports/courier-v1/receipt.json) and the negative [three-byte probability experiment](../reports/posterior-v1/receipt.json). A simpler uniform-set projection was surprisingly competitive on the second draw. Here we specify a new test before generating any new mission, to separate variation in training from variation in the simulated world. This is a follow-up, not an independent replication by a second group.

## Proposed method

A graph of permitted edges in a 4 by 4 bipartite grid induces a set of perfect matchings. The nonempty sets are vertex sets of faces of the Birkhoff polytope. This correspondence is classical, see [Brualdi & Gibson (1977)](https://www.sciencedirect.com/science/article/pii/0097316577900516). Exhaustive enumeration of the 65,536 graphs during design gave 7,443 distinct nonempty supports. This is larger than the catalogue of 2,939 intersections reachable under two clean labelled speech slots. We do not require the evidence to be exact.

Encode a posterior $p$ on permutations after each observation. Store a single set $S$ and decode it to the uniform distribution on $S$. At the next step, mix 8% uniform mass back in **before** reading the next evidence. Use the same likelihood, itinerary score and closed-loop rule as in [the soft study](POSTERIOR_PROTOCOL.md). For a nonempty support of size $k$ the squared error is $\|p\|^2 + (1-2p(S))/k$. The optimal support at a fixed size without graph restrictions contains the top k coordinates. Sorting and multiple symmetry orbits also appear in [Nguyen, Varshney & Goyal](https://arxiv.org/abs/0909.0704). Here we restrict the permitted subsets by matching structure. A low projection error does not imply low sequential regret. [Kim's December 2026 revision](https://arxiv.org/abs/2601.03132v2) treats a restarted finite-history Bayesian filter and closed-loop costs. Its assumptions and bounds do not certify our quantised recurrence.

**One byte.** Restrict to the following 251 supports. All identifiers are sorted by cardinality then by the numerical 24-bit permutation mask in lexicographic permutation order. Unused codes must be rejected.

* 24 individual wirings.
* 72 unordered pairs differing by a transposition and 96 differing by a three-cycle. Each pair is closed because a single alternating cycle is involved. We omit the 72 pairs that differ by a four-cycle.
* 18 four-way ambiguities. Split the rows into two pairs, choose two columns for the pair containing row zero, and use every consistent matching.
* 16 six-way ambiguities. Fix one edge.
* 24 twelve-way ambiguities. Restrict one speech position to two alternative image slots.
* All 24 wirings.

The family is invariant to arbitrary independent renamings of rows and columns. Ties among supports use the specified identifier order and can break that symmetry. Only the cardinality-12 family treats speech and camera asymmetrically. The method is a hand-constructed hypothesis, with no claim of an optimal choice among 256-state machines.

**Two bytes.** Search all 7,443 supports. Store exactly the union of their edges as a 16-bit row-major mask. Decoding returns every matching contained in this graph. It reproduces the support since removing unused edges cannot add a matching. Reject unused graphs and empty matchings in externally restored states.

**Fast sufficient check.** Find the unconstrained optimum first. If it belongs to the requested family it already minimises the constrained objective. Otherwise evaluate all permitted supports. Break ties first in favour of an admissible unconstrained winner. Otherwise take the first support in increasing size and mask order. Use increasing index ties for sorted probabilities, the first maximum over sizes and a 10⁻¹² tolerance for numerically tied gains. Verify the shortcut against full search on synthetic cases. Report fallbacks and the size of generated working tables. Exact optimisation of the one-frame squared error is distinct from optimality on future deliveries.

## Comparisons

* No memory. Uniform wiring at every step.
* One byte storing the single most likely permutation, and a stronger one-byte control storing that permutation and one of 10 confidence levels. The distributions are $r\delta_i+(1-r)U$ with $r\in\{0,0.1,\ldots,1\}$, and a single shared code for zero. Choose the closest in Euclidean distance. This uses 241 identifiers and can abstain when uncertain.
* The proposed one-byte and two-byte families. Retain the previous unrestricted 24-bit uniform set, 20-bit ordinal memory and 24-value FP64 filter. Include the true, privileged itinerary for the motion ceiling. None of the unprivileged controllers observes task labels, alignment, erased samples or its score.
* All filters start uniform at the start of each 128-step stream. State is actually encoded and decoded between steps. The FP64 filter keeps all 24 probabilities. For the ordinal comparison use the exact identifier, already shown equivalent to the eight-byte implementation. Verify restoring compressed states at the midpoint. Use the same seed-211 sensors and 19 further pairs as in the earlier studies, without retraining.

## Independent units

Follow [the courier rules](COURIER_PROTOCOL.md) with [this new seed](../configs/faces.json). Use a separate deterministic random stream for every alphabet and sequence. Generate 40 independent sequences of 128 missions per alphabet. All recognisers see the same missions. The side lengths cycle through 7, 11, 13, 15. The last two are larger than the original evaluation. Test drift at 0.08 and the independent-wiring stress control. Share terrain, masked positions and samples across conditions. Evaluate all 20 × 40 crossed cells. The same UCI test pools are reused. A new synthetic pairing does not create a new human subject.

For paired delivery differences report two conditional Student intervals. First average over streams and use 20 training-seed means. Then average over model pairs and use 40 stream means. Also show a conservative working interval using $t_{19,.975}$ times the square root of the sum of the squared standard errors. Under an additive crossed random-effects model with independent interaction noise this adds the interaction variance twice in expectation. This is a descriptive precaution, not an exact coverage theorem. Use the latter working interval for criteria below. Do not count 102,400 correlated missions per alphabet as independent draws. Report failures, unaggregated crossed cells, differences from the stronger numeric control and outcome changes after switches.

Primary on **drift**, require the lower endpoint for the one-byte family to exceed +5 percentage points over memoryless, zero over the 241-state confidence control and −2 points against full Bayesian filtering on **both** alphabets. Keep each criterion visible. Secondary, require the two-byte graph to clear −0.5 points against the full filter on both alphabets. This stricter assessment follows the earlier three-byte failure. Report exact decision and delivery agreement with the unrestricted uniform set separately. Do not claim exact model equivalence on the basis of this sample. The independent-wiring and larger-map strata are descriptive stress tests. Use medians from five repeated timings on a single fixed drift stream, with perception, shared table generation, planning and disk I/O outside the timing. No component replaces an earlier release.

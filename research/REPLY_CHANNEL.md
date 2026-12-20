# Interaction cost and transport cost have different optima

Use the [exact annotation problem](ANNOTATION_RATE.md). There are n independent uniformly distributed labels among add, XOR, min and max. A question specifies two item indices, possibly identical, and three unsigned w-bit operands. Only the resulting w-bit answer is returned. Arithmetic wraps modulo $2^w$ at each step. The strategy can choose the next operands, items and width from the transcript. This note gives bounds on the number of exact labels determined without guessing. The oracle is truthful and there is no informative side channel.

## Result for raw, fixed-width replies

| Available arithmetic width | Best limiting labels per question at that fixed width | Best limiting labels per raw reply bit at that width |
|---|---:|---:|
| 1 | Exact recovery of every label is impossible | Add and XOR coincide |
| 2 | 1 | 1/2 |
| 3 | 19/13 | 19/39 |
| w ≥ 4 | 7/4 | 7/(4w) |

There are two additional conclusions for strategies allowed to vary the width.

* **No adaptive width strategy can exceed 7/4 labels per interaction on average.** Four-bit questions attain the bound exactly for b questions and at least 2b items.
* For widths at least three, even an adaptive strategy can obtain at most **19/39 labels per raw bit on average**. Three-bit questions attain this asymptotically. When width two is allowed, the ordinary information bound of 1/2 is attainable. These statements bound ratios of expectations. They do not specify the entire optimum under two simultaneous finite constraints.

The distinction matters in practice. If arithmetic answers are the only interface and the transport can use a public prefix code, four-bit arithmetic can attain **both** 7/4 labels per question and 1/2 label per payload bit. If a direct label interface is available, sending two explicit labels per four-bit message is simpler and can do better per interaction. No inference advantage over that interface is claimed.

## A universal bound from a more informative oracle

Imagine an assistant that, along with each terminal reply, reveals additional information. A strategy can ignore the extra messages, so a bound in this easier game also bounds the original one. Fix the learner's random coins. Conditional on the enlarged transcript, keep independent groups. Each group consists of coordinates determined by one uniform latent variable with either four or two possible values. The vector of group coordinates distinguishes its latent values. Items already known can be set aside. Start with one four-valued group per item.

The assistant's rule for a round is public. It ensures that the augmented answer determines the real answer, that this representation of the remaining uncertainty is preserved, and that expected entropy reduction is at most 7/2 bits.

1. If one group or fewer is touched, reveal it completely. If two groups are touched and at least one is binary, reveal both. This costs at most three bits.
2. Consider two four-valued groups. If either queried coordinate is a non-injective function of its latent, pick a colliding pair of latent values in that group. Reveal the other latent. Reveal the first latent as well, except that on this pair announce just the pair. This leaves a uniform binary group with probability 1/2. The queried labels are determined even in that case. The expected entropy reduction is $4-1/2$ bits.
3. Otherwise both queried labels are independently uniform. For each possible inner operator, choose one outer operator that returns the last operand c. This is always possible since either min or max returns c. Break ties consistently. Set aside exactly those four ordered pairs, one per inner label. The assistant reveals the whole pair unless it is in this set, in which case the assistant reports only the set. All four possibilities yield c. With probability 1/4, one uniform four-valued latent now determines both groups and the inner coordinate still distinguishes its four values. The expected reduction is $4-2/4$ bits.

In every case the augmented observations concern only the selected independent groups. This proves the invariant by induction. The argument uses no upper bound on w. If R coordinates are determined by the actual transcript, the enlarged posterior has entropy at most $2(n-R)$. Summing conditional decreases gives $2\mathbb E[R]\le(7/2)\mathbb E[T]$ after T rounds. For an unbounded completion time first truncate and then take the limit as in the three-bit proof. This implies expected completion time at least 4n/7.

**Mixed raw bit cost.** Reuse the potential $H+F/6$ from the [three-bit proof](ANNOTATION_RATE.md). At a width-three question its expected decrease is at most 19/6. At any wider question at least four of the 16 ordered pairs yield c. Thus there are at most 13 outcomes regardless of prior correlations. Erase both touched marks. The decrease in expectation is at most $\log_2(13)+2/6 < 15/4+2/6 < 4(19/18)$. The first strict inequality uses $13^4<2^{15}$. Widths ≥3 therefore decrease the potential at most 19/18 per raw bit in expectation. The same initial and residual bounds prove the 19/39 statement. With smaller widths use the plain entropy potential, whose decrease is at most w. At width two the repeated-index question (1,2,3) returns 2,0,1,3 for the four labels in order.

## Attaining the interaction bound

For $M=2^w$ and w at least four, ask $(4,M-3,M-1)$. The inner operation can give 1, M−7, 4 or M−3. Calling its value t, the four outer operations give $t-1,M-1-t,t,M-1$. The twelve outcomes in the first three columns are all distinct. Their sets are {0,1,2,3,4,6} and {M−8,M−7,M−5,M−4,M−3,M−2}. For M ≥ 16 the sets are disjoint. The other column always returns M−1, revealing that the outer operator was max. Keep the uniform inner item for the next question.

Hence each opportunity with at least two unknowns yields exactly one label with probability 1/4 and two with probability 3/4. Finish a singleton using a diagonal query. The expected completion cost obeys $D_0=0$, $D_1=1$, $D_n=1+(D_{n-1}+3D_{n-2})/4$, giving

$$D_n=4n/7+(12/49)(1-(-3/4)^n).$$

This construction is asymptotically optimal for completion and attains the hard-budget bound when there are at least 2b items.

## AXR1 variable-length transport

[The implementation](../axiom/compiler/replies.py) orders reply symbols first by decreasing cell size and then by increasing integer value. For a dyadic cell of size s out of N assign length $\log_2(N/s)$ and use canonical prefix ordering, starting from zero. Both ends can reconstruct this code from the public arithmetic question and its history. No index, label or code selection is smuggled in a packet length or a timing signal.

* With wide arithmetic the one-label reply is `00`. The twelve two-label replies occupy the four-bit words from `0100` through `1111`. A final singleton uses two bits.
* With three-bit arithmetic use the two-triple policy, including a two-bit code for the carry, four bits for each singleton pair and three bits for each two-pair ambiguity. In the latter case the resolving query with a fresh third item uses three more bits, completing three labels. With only two remaining items, resolve the ambiguity by repeating the distinguishing coordinate. Its two possible responses take one bit. This tail rule has expected cost 15/8 for two items versus 7/4 in the raw-channel policy. The change preserves the limiting interaction rate and the exact payload length.
* At width two repeat the item and use two bits. The one-bit interface is excluded.

Every completed block, **for every actual input distribution**, spends exactly two payload bits per resolved label. This is a pathwise code length, independent of the distribution. The expected question bounds above use the uniform independence assumption. The code saturates the elementary noiseless bound for independent uniform labels with a self-delimiting reply stream and no auxiliary information. This uses classical [source coding](https://www.cs.yale.edu/homes/yry/readings/general/shannon1948.pdf) and [binary prefix coding](https://web.stanford.edu/class/ee398a/handouts/papers/Huffman%20-%20Min%20Redundancy%20Codes%20-%20IRE52.pdf). The proposed contribution is the matching constrained arithmetic protocol and its converse. No claim of historical priority is made.

The version 1 frame is `<4sBBH` in little endian with ASCII AXR1, version 1, width 2..16, and n in 1..4096. The remaining ⌈n/4⌉ bytes hold exactly 2n bits, most significant bit first, padded at the end with zeroes. The eight-byte header, byte padding and any outbound or transport costs are extra. This is a lossless codec, with no error correction. Since all $4^n$ streams fill the entire payload space, altered payload bits can decode to a different valid stream. Verify the packet independently when integrity matters.

## Reproduction

```sh
python -I -S scripts/check_channels.py
python -m experiments.channels --output reports/channels-v1 --check
```

[The standalone check](../scripts/check_channels.py) enumerates projections, repeated-label tables and supported wide constructions. [The implementation check](../experiments/channels.py) independently supplies ordinary arithmetic replies, checks uniqueness, decoding and exact expected costs on all streams through eight items at widths 2..4 and through four items at widths 5..16. It also tests hard budgets 1..4 at widths three and four. These finite checks complement the proof. The timed controls count Python calls to simulate an oracle separately from a direct NumPy pack of already available labels. They cannot measure human annotation time or real network latency.

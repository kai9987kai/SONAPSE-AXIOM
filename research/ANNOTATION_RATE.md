# How many exact labels can a three-bit answer reveal?

**A sharp asymptotic rate for a particular feedback interface.** Take n opaque items with independent, uniform labels in {add modulo 8, XOR, minimum, maximum}. In each round the learner chooses indices i,j (repetitions allowed) and a triple a,b,c in 0..7. A truthful oracle replies with only

$$Y = L_j(L_i(a,b),c).$$

Indices and operands are free to choose after seeing the entire history. Charge only for replies. A label counts as recovered when the transcript determines it with certainty. There are no informative features or priors beyond the stated source law.

* Every strategy recovering all n labels needs **at least 13n/19 replies in expectation**. One deterministic strategy uses at most 13n/19 + 29/76 in expectation.
* Under a hard budget of b replies every strategy recovers **at most 19b/13 labels on average**. With at least 2b items the same strategy recovers exactly

$$R_b = \frac{19b}{13}-\frac{48}{169}\left(1-(-5/8)^b\right)$$

in expectation. This establishes the limiting rate. The additive gaps are upper bounds on finite-size regret. There is no assertion of finite-budget optimality here.

The raw information bound would allow 1.5 labels per reply. The arithmetic interface loses at least 1/26 of a label per reply on average, even allowing arbitrary adaptive reuse. When direct two-bit labels are available they retain the advantage in this accounting. Query count also omits the cost of sending operands, specifying indices, viewing examples and computing the oracle's response.

## A decoder that attains the rate

The only two operand triples needed are P = (3,6,7) and Q = (2,6,7). Rows select the inner operation, columns the outer. A, X, L and H stand for add, XOR, min and max.

```text
P   A X L H       Q   A X L H
A   0 6 1 7       A   7 7 0 7
X   4 2 5 7       X   3 3 4 7
L   2 4 3 7       L   1 5 2 7
H   5 1 6 7       H   5 1 6 7
```

Given at least three unknowns and two remaining replies, ask P(i,j) about the next pair.

| Reply | What is determined | Next action |
|---|---|---|
| 0, 3 | Both labels, either AA or LL respectively | Continue on fresh items |
| 7 | j is H, i is still uniform | Keep i as the first item of the next pair |
| 2, 4 | Two possible pairs | Ask Q(k,i) with a fresh k |
| 1, 5, 6 | Two possible pairs | Ask Q(k,j) with a fresh k |

In each two-pair case the extra reply distinguishes all eight possible completions. For example 2 means XX or LA. Taking a fresh item k and choosing i as the outer operation gives the X and L columns of Q. Together their entries are exactly 0..7. The answer identifies k and selects the original pair. For cases 1 and 6 the same columns are available via j. Case 5 instead uses A and L via j. All resolved labels are final. The only retained item is as uncertain and independent as a new one.

With two items and sufficient budget, ask Q(i,j), then P(j,i) only if necessary. There are four singleton entries in Q and the pair of answers distinguishes all 16 ordered labels. With just one item or one remaining reply, P(i,i) has a distinct answer on each diagonal cell. Leave any remaining unknowns unlabelled.

Let C_n be expected completion cost. The three main events consume respectively (2 items, 1 reply), (1 item, 1 reply), (3 items, 2 replies) with probabilities 1/8, 2/8, 5/8. Therefore

$$C_0=0,\quad C_1=1,\quad C_2=7/4,\quad
C_n=(13+2C_{n-1}+C_{n-2}+5C_{n-3})/8,\quad n\ge3.$$

Subtracting 13n/19 leaves a convex average of the last three residuals, bounded by the largest initial value 29/76. At fixed budget with at least 2b items, the three events give

$$R_0=0,\quad R_1=1,\quad R_b=(19+3R_{b-1}+5R_{b-2})/8,\quad b\ge2.$$

Substitution gives the displayed formula.

## Why no adaptive strategy can beat the limiting rate

Fix any independent learner randomness and condition throughout on the current transcript. A useful accounting device is to **mark** some disjoint groups of item indices. The groups are mutually independent and independent of the entire unmarked remainder. Each marked group is a deterministic function of one uniform four-valued variable, with at least one bijective coordinate. Each coordinate is either constant, bijective, or takes two values in a 3:1 split. Initially mark each singleton. Marking is only part of the proof. The learner may use every unmarked item freely.

Let H be the entropy in bits of the whole conditional label vector, F the number of marks, and

$$\Phi=H+F/6.$$

Initially this is 13n/6. The expected decrease in H in a round is exactly the conditional entropy of the reply since the oracle is deterministic. Erase any mark that was queried unless the rule below replaces it. Untouched groups stay independent of each other and the rest since the reply is determined by the queried coordinates. We show the expected decrease of the potential is at most 19/6 in every round.

1. **Zero or one mark touched.** The reply has at most three bits of entropy and the marking loss costs at most 1/6.
2. **Two marks, a nonbijective coordinate.** The entropy of the two queried labels is at most $2+h_2(1/4)=4-(3/4)\log_2 3 < 17/6$. The last inequality is equivalent to $3^9>2^{14}$. Lose at most two marks.
3. **Two marks, both coordinates bijective.** The two queried labels are independent and uniform. For triple q write $m_y$ for the size of its reply cell y on the 16 ordered pairs and $D=\prod_{m_y>0}m_y^{m_y}$. The answer has entropy $4-\log_2(D)/16$. Exhaustion of all 512 triples gives $D\ge 2^{18}$, hence at most 23/8 bits. For entropy at most 17/6 we may erase both marks immediately. For the 16 triples above that threshold, i.e. $D^3<2^{56}$, every partition has sizes 1,1,2,2,2,2,2,4. In its unique size-four cell the left label takes all four values once. The right label is either constant or a 3:1 function of the left.

   On this last event, of probability 1/4, **replace the two marks by one on their union**. The left label is still uniform. Both earlier latent variables are functions of it because both queried projections were bijective. Every earlier coordinate in the left group still satisfies the rule. Each coordinate in the right group now factors through a constant or 3:1 function, hence is constant or 3:1. The queried left coordinate witnesses bijectivity, and the group is independent of everything else. The expected drop is thus at most
   $$23/8+(2-1/4)/6=19/6.$$

This covers all histories, including repeated indices, arbitrary correlations in the unmarked pool, and choices that change the order of the items. Averaging over independent random coins gives the same bound. For b rounds, pad early termination with zero-cost steps. If U items remain unresolved, then $H\le 2U$ and $F\le U$ pointwise, so $\Phi\le 13U/6$. Consequently $13\mathbb{E}[n-U]\le19b$. For almost surely exact completion at random time T, sum up to $\min(T,b)$, charging only active steps. The potential is bounded by 13n/6 and vanishes at completion. Bounded convergence on the residual potential and monotone convergence on the number of steps give $13n\le19\mathbb{E}[T]$.

## Checkable boundary and limitations

[The standalone checker](../scripts/check_rate.py) implements addition, XOR, min and max directly. It compares integers, enumerates every high-entropy triple, checks the exceptional cells, verifies every decoder branch and checks the first 256 recurrence values. [The second check](../experiments/rate.py) compares all 8,192 circuit outputs with this independent implementation and exhausts the actual learner on every labelled stream through length eight and budgets one through four with 2b items.

```sh
python -I -S scripts/check_rate.py
python -m experiments.rate --output reports/rate-v1 --check
```

These checks certify the finite premises. The all-horizons argument is the mathematical proof above. No external referee or proof assistant has validated it. The result differs from [learning a shared permutation](ONE_EXTRA_BIT.md). It gives no lower bound for recognisers with informative images, noisy feedback, correlated labels, other operators or larger replies. The [writer experiment](ANNOTATION_PROTOCOL.md) uses data with empirical class frequencies and reports measured counts separately. Related work and the pre-experiment scope are recorded in that protocol. This is a candidate original result for this interface, without a claim of priority.

# How many bits does a decision need beyond a perfect forecast?

**A one-decision extension to the [four-slot observability result](../../research/OBSERVABILITY.md).** Kai William Piper (kai9987kai) · SONAPSE-AXIOM Lab

A controller can know the distribution of everything it will see on the next trip and still forget which route to take. Here we give the controller that exact probability law for free, then charge for a message sent **before** the next reading. We ask for the minimum additional information needed to match the best full-belief decision.

| Requested output on exact packets | Worst-case message alphabet | Fixed bits |
|---|---:|---:|
| Any order with maximum posterior mass | 73 | 7 |
| Lexicographically first order with maximum posterior mass | 145 | 8 |
| The set of all orders tied for maximum mass | 145 | 8 |
| Any maximiser when arbitrary positive soft reports are also possible | No finite alphabet suffices in general | Unbounded |

A separate approximation result bounds the excess **probability of ordering error**, averaged over the next packet at each possible prior. For $K$ messages the bound is $3/(64K^2)$. The exponent is tight over the stated channel family. At one message the constant is tight as well.

These are mathematical results for one immediate decision. The exact forecast is a large, real-valued object. It is free only in this thought experiment. No result here compresses an arbitrary recurrent controller to seven bits or improves the measured AXF1 delivery rates. The [251 deployed states](../../research/FACES_PROTOCOL.md) already have distinct one-step laws under the ideal observation model. None needs extra information once that complete law is known.

## Experiment

The hidden assignment $\pi$ maps speech positions to camera positions. Four independent uniform digits are permuted into an exact camera vector $c$. A uniform mask reveals two positions of the requested word $x_i=c_{\pi(i)}$. In the hard experiment the two visible readings are exact. Both the encoder and decoder know the full law of the packet, including the mask. The encoder also knows the predictive assignment weights. The decoder gets the message and then the packet. Its loss is zero for the entire correct word and one otherwise. There is no map, feedback or control of future observations in this problem.

The channel class used for the soft results still has exact cameras. A reported pair can depend on the two visible digits through any known stochastic kernel, possibly with a continuous output. A tagged exact report occurs with positive probability independent of the digits and wiring for each mask. All modes are known. This guarantees the observable pair sums used below. The proofs also work if the law of the hypothetical exact report is supplied separately. Restricting the prior to a small reachable family can change every cost.

The distinction between an optimal response and state identification has precedents. [Meng, Austin and Achim, November 2026 preprint](https://arxiv.org/abs/2611.20970) study when conditional action preferences can be preserved for partially observed decisions. [Koulgi et al.](https://scl.ece.ucsb.edu/sites/default/files/publications/d03_3_0.pdf) explain the role of confusable source values in exact coding with side information. [Doshi et al.](https://devavrat.mit.edu/wp-content/uploads/2017/10/Functional-compression-through-graph-coloring.pdf) study compression for a specified function. Here the side information includes the exact law at both ends and a subsequent packet at the receiver. We count one-shot message alphabets with a proof specific to this assignment problem.

## 1. Exact messages for hard reports

Write $s_\pi=+1$ for even permutations and $-1$ for odd. With distinct camera digits, a packet identifies two possible assignments related by swapping the unobserved rows. There are $24\binom42/2=72$ such edges. The forecast tells us the sum of the two probabilities on each edge. Since transpositions connect all permutations, we can choose $q_0=0$ at the identity and propagate $q_j=\text{edge sum}-q_i$. All consistent beliefs have the form

$$p_i=q_i+s_i t,\qquad t=p_0.$$

The representative q can have negative entries. Feasible t values make all actual probabilities nonnegative. The two visible digits in each tagged exact report recover the same pair sums. Any additional report depending only on the two visible digits has an invariant likelihood by pairing the unobserved rows.

If a camera digit repeats, interchange the two equal cameras. Each compatible word's likelihood then has equal contributions of opposite parity, so every word mass is independent of t. Otherwise a packet leaves two distinct words. Write its edge as $(e,o)$, even first. The even word wins strictly when $2t>q_o-q_e$. The prepared table contains the sorted **distinct** cuts $q_o-q_e$. Duplicated cuts never increase its size.

* **Any maximiser.** Send the number of cuts less than or equal to $2t$. The decoder takes the even word for those edges and the odd word for the rest. This costs at most 73 messages.
* **All maximisers or lexical ties.** Send the sum of the counts strictly below and weakly below $2t$. Even messages locate an interval and odd messages identify equality with a cut. This costs at most 145 messages. Select the lexicographically first maximum by comparing actual words. They depend on the camera array.

### Why fewer messages fail

Number the assignments 0 to 23 in lexicographic order. Use positive integer weights

$$w_i=4(2^{25}+2^i)+s_i u,$$

and normalise by their constant sum. Vary u near zero. The forecast does not change. All 72 crossings $u=2(2^o-2^e)$ are distinct. The sign and the highest power of two dividing a difference determine the smaller exponent and its position, and then the larger exponent is fixed. Every crossing is strictly interior, even with a probability floor of 1/300 per assignment. There is a strict witness on each of the 73 open intervals. Two such witnesses require opposite unique answers on at least one packet of positive probability. They cannot share a message, including if the decoder can randomise.

At each crossing, keeping all tied answers requires an additional message. For a prescribed lexical answer, hold the visible pair fixed and exchange the two hidden camera **digits** in the input. The same two assignments compete, but the lexical preference between them reverses. Thus at equality the complete policy agrees with neither adjacent strict policy. Each equality also differs from every other equality on one of these edges. This supplies the additional 72 messages. Arbitrary tie handling and prescribed lexical tie handling are genuinely different contracts.

The mechanism generalises to $n\ge3$ positions, n distinct possible digit values, every mask hiding exactly two positions and all camera arrays possible. Replace 72 by $E=n!\binom n2/2$. The exact worst-case counts are $E+1$ and $2E+1$. Choose a sufficiently large common positive offset in the power-of-two witness. The verification below enumerates the four-position case only.

## 2. A finite, reachable counterexample in three packets

This subsection uses a new **joint binary report on a visible pair**. It is a coarsening of exact visible readings, different from independent neural predictions. For any strictly positive local pair channel, starting uniformly and using the same fixed uniform reset rate, two packets cannot produce distinct beliefs with identical forecasts. Here is why.

After the first packet the weights are a function of the first two visible positions only. A uniform reset preserves that form. After the second, the posterior before reset is proportional to a product of two functions, each depending on at most two positions. Its log is a sum of such terms and a constant. Summing against s gives zero since interchanging the two unused rows cancels each term. Along a positive segment $p+t s$ the signed log sum has derivative $\sum_i1/(p_i+t s_i)>0$, so it can vanish only once. A known uniform reset with positive persistence is invertible and sends sign differences to scaled sign differences. Exact zeros in a final local likelihood force zero mass on both parities, which also precludes any nonzero sign change within the simplex.

Now let $r=23/25$ be persistence and $a=b=1/2$. Condition on identity cameras (0,1,2,3) on each of three trips. For visible pair $(x,y)$ define U to be +1 when $x<y$ and −1 otherwise. For visible pair $(z,w)$ of unequal digits define V to be the sign of the permutation consisting of the other two digits sorted, followed by z,w. Define V as +1 on equality. These are known functions of a single visible pair. With the first mask covering rows 0,1 and the second covering 2,3, U and V are balanced, independent under the uniform prior and $UV=s$.

A mode with feature $f\in\{U,V\}$ and strength d outputs a sign y with probability $(1+yd f)/2$. Give each of the following modes and the exact mode positive independent selection probability. Consider the two histories indexed by $\epsilon=\pm1$.

| Trip | Mask | Feature | Strength | Report |
|---|---|---|---:|---|
| 1 | 0,1 | U | $a$ | $\epsilon$ |
| 2 | 2,3 | V | $b$ | $+1$ |
| 3 | 0,1 | U | $r^2a$ | $-\epsilon$ |

Between observations, normalised weights proportional to $1+A U+B V+C s$ become proportional to $1+r(A U+B V+C s)$. Multiply by each report likelihood and apply the reset also after trip three. The resulting predictive priors are

$$p^\epsilon_\pi=\frac{1+\beta V_\pi+\epsilon\gamma s_\pi}{24},\quad
\beta=\frac{rb(r-r^4a^2)}{1-r^4a^2},\quad
\gamma=\frac{r^3ab(1-r)}{1-r^4a^2}=\frac{24334}{1282659}.$$

Both histories have equal positive probability and identical next-packet laws. With distinct camera digits and rows 2,3 exactly visible on the next trip, the two surviving assignments have the same V and opposite signs. The preferred orders reverse for all 12 visible pairs. Retaining the history gains $\gamma/2$, about **0.949 percentage points**, conditional on this pair of histories and this next observation regime. That number is not an unconditional field accuracy. This proves a three-packet minimum for existence in this enlarged channel class, independently of the continuous four-packet rank argument.

## 3. Soft decisions and a tight approximation rate

We now allow unrestricted predictive beliefs. Fix a one-step law and the known observation mechanism. For a message alphabet of size K, the encoder sends a deterministic index before observing the packet. The decoder may randomise its response. The risk is the expected loss of exact-order accuracy relative to the full-belief Bayes policy at that prior, maximised over the beliefs sharing the forecast. Each code can depend on the given law and the channel. Neither the law, the stored policies, their construction nor their execution is charged to K.

### A finite alphabet cannot suffice for all soft readings

Start with unnormalised weights 2 on assignments $i=0123$ and $j=0213$, and 1 elsewhere. Add $t s$ with $0\le t\le1/4$, then divide by the constant total 26. All these beliefs have identical forecasts. For any strictly positive t in this interval, even their hard-packet decisions agree, apart from the choice among permanent ties.

Use a camera array 0123, mask 0,1 and two likelihood vectors

$$x=(1,1/8,1/8,1/8),\qquad y=(1/8,2-\tau,2+\tau,1/8),\qquad 0\le\tau\le1/4.$$

The only competitors for first place are i and j. Their unnormalised score difference is

$$(2+t)(2-\tau)-(2-t)(2+\tau)=4(t-\tau).$$

Thus two different t values require opposite unique decisions on an entire interval of $\tau$. A concrete channel selects a tagged exact mode with probability 1/2. In the other mode the first slot returns a flag with probabilities x, and the second independently returns $\tau$ with density y relative to ordinary length on $[0,1/4]$. Use a fallback report for the remaining mass at each slot. Each component of the integrated density is below one. The lower-bound event has positive probability.

This also explains a distinction within the [earlier continuous model](../../research/OBSERVABILITY.md#4-ordinary-positive-evidence-can-restore-ambiguity). The reachable neighbourhood from its rank witness contains a generic interior point with all 24 weights different. On a small segment through it in direction s, the leading assignments for visible image pairs (0,1) and (0,2) stay fixed. The ratio of their leading masses varies strictly since the masses differ and have slopes ±1. Put nearly all first-slot weight on 0, and vary the positive second-slot weights on 1 and 2 to cross that ratio. Suppress the other entries sufficiently to keep the two leaders above all other candidates. The strict preferences persist in open sets of the two simplex observations. No finite message set can reproduce every immediate optimal action on this reachable segment. The numerical lower bound below uses the explicit channel above.

### Lower bound for approximate answers

For a fixed K, consider $K+1$ equally spaced t values from 0 to 1/4. Two must share one message. Their distance d is at least $1/(4K)$. For $\tau$ between them the required decisions conflict. Even a randomised policy pays, **summed across these two priors**, at least the smaller of their two loss gaps. Its integral is the area of two triangles of base $d/2$ and slope $4/26$, or $d^2/26$. Using a third order cannot reduce the gap.

Multiply by the probability $1/(2\cdot256\cdot6)$ of the soft mode, identity camera and chosen mask. The flag and real-valued report likelihoods already appear in the score difference. At least one prior loses at least half the resulting sum. Thus for this single specified channel the worst-case excess error satisfies

$$R_K\ge \frac{1}{2{,}555{,}904 K^2}.$$

This small constant serves to prove a rate. It is not an observed error on a dataset.

### Upper bound for all channels in this class

Let L be the length of the feasible t interval for **normalised** probabilities. It is the sum of the minimum even probability and the minimum odd probability, at most $1/12$. The singleton case costs nothing. Otherwise rescale the interval to $x\in[0,1]$. A fixed response policy has expected accuracy affine in x. With repeated camera digits all policy accuracies are constant by the equal-image swap, and a common Bayes response suffices.

Condition on distinct camera digits, an event of probability $24/256=3/32$ independent of the wiring. Let $F(x)$ denote optimal conditional accuracy. It is the upper envelope of affine policy accuracies. Each slope is $L\sum_i s_i a_i$ for conditional success probabilities $0\le a_i\le1$ given assignment i. There are 12 of each parity, so every slope belongs to $[-1,1]$. At a kink the extreme slopes are realised by taking the smallest or largest slope among tied optimal actions pointwise. With finite actions, one-sided differentiation passes through the expectation by domination using the sum of the 24 packet laws as a reference measure. Randomising between the two policies realises intermediate slopes. Use only the inward derivative at each endpoint.

For each position x and available optimal slope g, use the coordinate

$$z=x+(g+1)/2.$$

The graph of slopes is monotone. Including the vertical intervals at jumps makes its image under z a full interval in $[0,2]$. Equivalently, for a desired z minimise $F(x)+x^2+(1-2z)x$ over $[0,1]$. Its interior optimality condition is $g=2z-1-2x$. Clamp out-of-range z to the endpoint of the available interval.

Take K support policies at $z_j=(2j+1)/K$ for $j=0,\ldots,K-1$, clamping where necessary. At the true x choose an available g, then send the nearest such index. The distance in z is at most $1/K$. If the representative is $(x_j,g_j)$, convexity gives

$$0\le F(x)-[F(x_j)+g_j(x-x_j)]
\le |x-x_j||g-g_j|
\le\frac{(|x-x_j|+|g-g_j|/2)^2}{2}
=\frac{|z-z_j|^2}{2}\le\frac1{2K^2}.$$

The equality uses monotonicity of the slopes. Multiplying by the probability of four distinct camera digits gives

$$\boxed{R_K\le \frac{3}{64K^2}}.$$

The construction permits randomisation on ties at the representative. A deterministic implementation can spend up to twice as many messages to specify the better of the two extreme optimal policies. The upper constant at $K=1$ is attained in the hard example of uniform even and uniform odd beliefs. The best common policy loses 3/64 on average over that pair, hence at least that much on one member. With $b$ fixed bits the upper bound is $3/(64\cdot4^b)$. Doubling the message count quarters this bound. Individual codes need not improve monotonically.

Quadratic approximation of a convex function by support lines has a long history. [Rote, Computing 1992](https://page.mi.fu-berlin.de/rote/Papers/pdf/The%2Bconvergence%2Brate%2Bof%2Bthe%2BSandwich%2Balgorithm%2Bfor%2Bapproximating%2Bconvex%2Bfunctions.pdf) proves quadratic convergence for several adaptive sampling rules. The application here uses a direct parameterisation of optimal policies and an explicit sensor family for the lower bound. We claim no priority for convex approximation or predictive-state compression.

## 4. Independent computations

Open [the self-contained explorer](decision-lab.html) from disk after downloading the source. Select **Exact tie**, then **Swap unseen digits**. The transmitted indices stay fixed and the lexical preference reverses. The tool recomputes the 72 edge sums and both decisions in integer arithmetic. Its [browser check](check_action_ui.py) exercises both input orders across all 145 priors and 72 pairs, tests a local JSON export and checks 16 viewport widths. [Recorded browser run](action-ui-result.json)

![Comparing two optimal orders with identical scores in the offline explorer](../images/decision-lab.png)

From the source root run the two commands below. They require only Python 3.10+ and its standard library. No model or dataset is loaded.

```powershell
python docs/verification/action_codes.py --check
python docs/verification/action_value.py --check
```

[Exact code and rank replay](action_codes.py) · [Recorded results](action-code-result.json) · [Continuous-interval examples](action_value.py) · [Approximation checks](action-value-result.json)

* The exact checker builds every feasible packet directly. It checks **145 priors × 9,528 packets = 1,381,560 cases**. For each it computes word probabilities independently by summing compatible assignment weights. It verifies a maximiser, the lexical answer and every distinct-camera tie. There are 73, 145 and 145 distinct full answer maps under the three conventions. A total of 864 answers change when the parity tie rule switches to the lexical rule. The sample supplies lower-bound witnesses. The all-prior upper bound uses the proof.
* A rational Bayes update verifies the three-packet example. A separate calculation enumerates every reset pattern over the four-packet continuous witness, doubles one likelihood entry at a time and subtracts the original result. Because each unnormalised coordinate is affine in each entry separately, this difference equals its exact log-weight derivative. Ordinary rational elimination reproduces the recorded signed determinant, tied probability and dimensions 6, 12, 18 and 23. Both implementations belong to this project.
* In a soft likelihood test 63 rational priors with the same hard codes require 63 distinct maps on 62 selected readings. This finite demonstration complements the continuous proof.
* The approximation checker builds the full conditional accuracy curve for four hard examples, with 3, 74, 9 and 41 vertices including endpoints. It tests 11 budgets from one through 73 messages. Between consecutive changes of the selected support line, the gap is convex and maximised at an endpoint, so rational intersections bound the gap on the **whole interval**. It also verifies the soft example's integrated likelihoods and triangular-area calculation. This is an analytic comparison, with no new learned-policy evaluation.

The side-information assumption is essential. Providing the exact forecast for free removes nearly all the uncertainty in the assignment prior and may be prohibitively expensive. The bounds do not address recurrent updates, acquiring the forecast from data, rounding the forecast, changing the number of missing sensors or learning the observation law.

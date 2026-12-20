# A checkable limit on learned routing decisions

[Study plan](LEARN_EXCHANGE_PROTOCOL.md) · [Exchange identity](EXCHANGE_THEOREM.md) · [Gate training](../experiments/learn_exchange.py) · [Independent arithmetic](../experiments/exg_bounds.py)

Consider the exact [EX1 stream](EXCHANGE_PROTOCOL.md). A controller estimates a hidden camera assignment and can sometimes change an audible decision when earlier assignments appear reliable. The issue is how to **learn when to allow this**, subject to a bound on the cost of stale history after a fresh reset. We use a monotone finite comparison chain. The neural scores can be poorly calibrated. We do require the camera-permutation symmetry and exchangeable hidden contents identified in the preceding study.

## The event process

At the start of a trip, level $i$ belongs to $\{0,1,2,3,4\}$. At levels below 4, choose inside the memoryless word's two-orientation orbit. At level 4, allow the unrestricted estimate. The decision to allow an exception precedes use of the current evidence to update the level.

If the prior is a singleton assignment $p$, let $R$ be its inclusive rank among 24 unweighted assignment likelihoods. Two erased speech rows imply $R$ is even. Put $r=R/2$. If the prior is not a singleton or the posterior does not project to the same singleton, set the event to failure. Encode failure as byte zero in the implementation and regard it as worse than rank 12 for the proof. Under fresh uniform wiring, conditionally on the past and current unordered packet, $P(r\le k,\text{ no failure})\le k/12$. This follows from the [permutation test](EXCHANGE_THEOREM.md#limited-exceptions-with-no-change-label). Failure is allowed to depend on the current evidence.

At level $i$, thresholds $u_i\le v_i$ advance to $i+1$ on the top $u_i$ ranks, hold at $i$ up to $v_i$, and otherwise reset to zero. Set $v_0=u_0$ and $u_4=0$. All $v_i$ are nondecreasing in $i$. For any fixed rank, the transition is nondecreasing in the previous level. In particular, if a lower level advances, the next higher level must at least hold. For any fixed level the transition is nonincreasing in rank, including a reset on failure.

## Domination from reset

Replace the rank on every step with a fresh uniform variable in $1,\ldots,12$, and omit failures. Denote the resulting level kernel by $K$. For any increasing function of the next level, conditional expectation in the actual process is bounded above by its expectation using $K$ from the same level. This statement only uses the rank inequality. The actual process need not be Markov in the level alone.

Starting at level 0, the actual process is stochastically dominated by a stationary version of $K$ at **every fixed time**. To see this, assume domination at time $t$ and apply the one-step inequality to an increasing function $f$. Then use the induction hypothesis on $Kf$, also increasing by monotonicity. Stationarity returns the same bound at time $t+1$. Domination holds initially because zero is the smallest state.

Write $d_j=12-v_j+u_j$ for $j=1,\ldots,4$. Except for holding, the only entry into level $j>0$ comes from $j-1$. Thus stationary balance reads

$$\pi_j d_j = \pi_{j-1}u_{j-1},\qquad w_j=\prod_{k=0}^{j-1}u_k\prod_{k=j+1}^{4}d_k,\qquad \pi_j=\frac{w_j}{\sum_{k=0}^4 w_k}.$$

The empty product is one. Positive advances and a positive probability of reset from every state make this stationary law unique. The bound on using the unrestricted action is $\pi_4$. We test $256w_4\le \sum_j w_j$ with exact integers. Each weight is at most $12^4$. Even multiplying by 256 fits unsigned 32-bit arithmetic. Applying the exchange argument gives a worst-case **expected order-accuracy loss of at most 1/256**, relative to the uniform baseline in this null model. It may be smaller, since permission to deviate does not imply a different action.

This is a bound on one decision at a specified time, and hence also on the expectation of the mean loss over any fixed horizon. It does not bound the probability that the controller ever makes a mistake. Conditioning on a time selected because it had an exception would invalidate the argument. After a change to independent wiring from arbitrary prior state, an upper bound after $k$ fresh updates is $(K^k)_{4,4}$. Starting from state 4 this is generally much larger than $\pi_4$ in the first few steps. The training receipt retains these transient bounds for every fitted program. The same risk guarantee does not cover a deadline, other sensor kernels or correlated changes.

## Four bytes suffice to encode the rule

Each instruction stores $u_i$ in the high nibble and $v_{i+1}$ in the low nibble. There are four instructions. The deployment seed selected `23 23 27 27` in hexadecimal.

| Incoming level | Advance on ranks | Hold on ranks | Otherwise |
|---:|---|---|---|
| 0 | 1–2 | none | 0 |
| 1 | 1–2 | 3 | 0 |
| 2 | 1–2 | 3 | 0 |
| 3 | 1–2 | 3–7 | 0 |
| 4 | none | 1–7 | 0 |

Ranks here run from 1 to 12. Loss of the singleton always resets the level. This program has $\pi_4=16/5201$ (about 0.308%). A single subsequent independent update from a previously trusted state has upper bound $7/12$. Reset is consequential.

The transient level uses no second byte. The 155 base codes and four extra levels times 24 possible singletons occupy 251 codes. The fixed-rank design is the particular gate `33 33 33 33`. The cost of storing 155 supports instead of 251 remains part of the comparison.

## Why exhaustive fitting is possible here

The level affects only the current readout. It cannot change the support projection, the observation stream or the future labels. For each training seed, store the sequence of eligible ranks, strict and unrestricted words and true orders. If the strict return is $C$ then a candidate's return is

$$ C+\sum_t \mathbf 1\{i_t=4\}\left[\mathbf 1\{a^{\rm free}_t=X_t\}-\mathbf 1\{a^{\rm strict}_t=X_t\}\right]. $$

This is exact on the supplied traces. Enumerating 2,373 rules over 10,240 labelled examples per seed takes 24,299,520 transitions per seed per search. The inference program carries no labels or traces. The search does not solve reinforcement learning in a world where actions affect future observations. Its cap survives fitting because every allowed program satisfies the inequality for a new stream with a fresh reset. Selecting a program using the stream being tested would violate the conditioning argument.

## Independent checks

The Python checker enumerates thresholds independently, verifies every transition's monotonicity, checks stationary balance by matrix multiplication, and recovers the same stationary distribution by summing flux across the four cuts starting from the top state. The native validator uses direct integer products. Tests compare the original and learned representations on the embedded fixed program. The group argument and the induction are written proofs. Code checks finite identities within the proposed family.

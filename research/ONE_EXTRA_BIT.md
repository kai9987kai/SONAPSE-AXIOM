# One extra bit in the first answer

**A finite result for word arithmetic with unknown symbol meanings**

SONAPSE-AXIOM · Kai William Piper · computational proof with a separate analytic check

A learner reads two symbols and gets to choose three numbers. It only sees the last answer of a two-step calculation. How much does a wider arithmetic channel help it identify the symbols?

In the experiment below, **a fourth bit is useful only on the first question, and only if the first two symbols differ**. Used then, it achieves the optimal probability of recovering the whole assignment at every positive question budget. Keeping all later questions three-bit is sufficient. If the first question is restricted to three bits, even unrestricted widths on every later question cannot close the gap.

This result applies to a particular finite vocabulary, a perfectly observed uniform stream, truthful replies and one specific objective. It does not imply the same policy is best for noisy images, arbitrary operators, other priors, or the accuracy of a downstream answer. It makes no priority claim.

## Setup

Use the ordered operators $A,X,L,H$, meaning addition modulo $2^w$, bitwise XOR, minimum and maximum. A uniformly random bijection $\pi$ assigns the four symbols their meanings once per episode. At each time an ordered pair $(i,j)$ arrives, independently and uniformly sampled with replacement from the four symbols. The learner sees the identities before selecting unsigned $w$-bit operands $(a,b,c)$. It receives exactly

$$Y=\pi(j)(\pi(i)(a,b),c).$$

No operand is a target label. The learner does not select the symbols, receive an intermediate value or inspect future pairs. It guesses the **entire bijection** after $h$ answers. There are $24\cdot16^h$ equally likely assignment–pair-stream combinations. Count mistakes $D_h$ among these combinations for a best possible strategy. A randomised choice cannot improve over the best deterministic choice because it is a mixture.

## Result

| Number of replies | Three-bit mistakes | Unrestricted-width mistakes | Three-bit recovery | Wider recovery |
|---:|---:|---:|---:|---:|
| 0 | 23 | 23 | 4.167% | 4.167% |
| 1 | 272 | 248 | 29.167% | 35.417% |
| 2 | 1,292 | 1,268 | 78.971% | 79.362% |
| 3 | 5,060 | 5,036 | 94.853% | 94.877% |
| 4 | 20,084 | 20,060 | 98.723% | 98.725% |

For all $h\ge3$,

$$D_h^{(3)}=78\cdot4^h+48h-76,\qquad D_h^{(\ge4)}=78\cdot4^h+48h-100.$$

For every $h\ge1$, the accuracy gap is **exactly** $24/(24\cdot16^h)=16^{-h}$. It drops from 6.25 percentage points at one reply to 0.391 points at two. A mixed channel uses at most $3h+1$ reply bits and on average $3h+0.75$ under this prior. If operands also cross a wire at fixed width, count all three transmitted words as well. These are raw word widths, with no claim of optimal entropy coding.

### A policy that attains the bound

Track the surviving assignments $S$ with a 24-bit mask. For each candidate question group these assignments by reply. Maximise the number of nonempty groups. Among ties, minimise

$$\sum_{\text{groups }G}\sum_{\{u,v\}\subset G}\big|\{d:u(d)=v(d)\}\big|^2.$$

Each summand counts the number of next ordered pairs on which those two assignments agree completely. Break any remaining ties by list order. Keep only the group consistent with the answer. At the end any survivor is a maximum-posterior guess.

* **Three bits** use $(6,7,2),(2,2,3),(3,4,1),(3,6,2)$.
* **Four or more bits** use $(2,6,7),(5,6,4),(3,10,2)$. All intermediate and final values are at most 15 since XOR, minimum and maximum are bounded above by ordinary nonnegative addition, and each triple sums to 15.
* **One extra bit** use $(5,6,4)$ at four bits on the first question if the symbols differ. Otherwise, including on every later question, use the three-bit policy.

The ranking depends on the current assignment set and observed pair. It never needs the remaining budget. The 24-bit mask stores inference state only. Program code, constants, temporary buffers and any recogniser require additional space.

### Why the first question matters

For distinct symbols, the 12 possible ordered pairs of different operators have two possible completions each. On the first question the narrow policy uses $(6,7,2)$. The following lists use two letters for the two operations in execution order.

| Three-bit reply | Operator pairs | Four-bit replies using $(5,6,4)$ |
|---:|---|---|
| 0 | LA | 9 |
| 1 | XL, HA | 3, 10 |
| 2 | AL, XH, HL | 4, 4, 4 |
| 3 | XA | 7 |
| 4 | LX | 1 |
| 5 | AH, HX | 11, 2 |
| 6 | LH | 5 |
| 7 | AX | 15 |

The wider question separates the two doublets. A triple stays tied. The proof below establishes why later improvements cannot substitute for those early splits. For identical symbols all four meanings can already be separated at three bits.

## Lower bound independent of any particular policy

Here a lower bound on mistakes gives an upper bound on success. Work with unordered sets of candidate assignments, each equally likely given a truthful history.

### Even a wide question has a compulsory collision

For each first result $r$ of $A$ and $X$, one of $\min(r,c)$ and $\max(r,c)$ equals $c$. At least one of $\max(\min(a,b),c)$ and $\min(\max(a,b),c)$ also equals $c$. Thus for unequal symbols a question necessarily merges at least three distinct operator pairs. Grant the learner an ideal answer revealing the precise pair except for one such compulsory triple. The eight relaxed choices are

$$\{AL,AH\}\times\{XL,XH\}\times\{LH,HL\}.$$

For equal symbols, grant the exact operator. Each real response is a coarsening of one of these ideal responses, since the learner with more detail can merge groups. This holds at any width, including when the width is chosen adaptively. The proof does not extrapolate from a finite list of tested widths.

### A projection bound on future questions

Grant the learner the actual operator labels on every future symbol. For $m=1,2$ let $U_m(S)$ sum, over all size-$m$ subsets of digit identities, the number $|S|$ minus the number of distinct restrictions of the maps in $S$ to that subset. If the subsequent $2k$ symbols cover at least three identities, a bijection is determined. Each singleton subset occurs as the exact support of one possible stream. Each two-element subset occurs as the exact support of $4^k-2$ streams. Consequently for $k\ge1$ the error count must be at least

$$B_k(S)=U_1(S)+(4^k-2)U_2(S).$$

For zero further replies the bound is $|S|-1$. For one further reply we can tighten the bound by counting, for each possible pair, $|S|$ minus the largest attainable number of nonempty answer groups among the eight relaxations.

### If the first symbols agree

Grant the precise meaning of the repeated symbol $g$. Each resulting set of six maps has $U_1=14$ and $U_2=9$, giving $F_k=9\cdot4^k-4$ for the remaining $k=h-1$ questions, including $F_0=5$.

If the revealed operator is $A$ or $X$, add **at least $6k$** mistakes. Consider future streams consisting of $(g,g)$ everywhere except one position containing two distinct other symbols. There are $6k$ such streams. On that one exceptional pair the previously revealed operator is absent. At least two of the three compulsory collisions remain possible, so at least two assignments stay tied. The other questions all use only $g$ and cannot help. The free-label bound gave zero errors on those streams, so there is no double counting. There are four possible first repeated pairs, each with two $A/X$ branches and two $L/H$ branches. Their total contribution is at least $16F_k+48k$.

### If the first symbols differ

It suffices to take the digit pair $(0,1)$ by renaming. For each possible first response partition sum the lower bounds over its groups. The [standalone checker](../scripts/check_width.py) evaluates all 512 narrow questions and all eight unrestricted relaxations with ordinary integer arithmetic. For $k\ge2$ each projection bound is an affine function of $4^k$. Checking the claimed lower bound at $4^k=16$ and comparing slopes suffices for the entire tail.

| First question | $k=0$ | $k=1$ | $k\ge2$ |
|---|---:|---:|---:|
| Restricted to three bits | 16 | 61 | $14\cdot4^k+3$ |
| Unrestricted | 14 | 59 | $14\cdot4^k+1$ |

These bounds already allow **every subsequent reply** the benefit of the relaxed channel or outright label revelation. Call the applicable entry $G_k$. There are 12 distinct ordered first pairs. Adding the two cases gives $16F_k+48k+12G_k$, which simplifies to the announced error counts. A narrow first question costs exactly two more unavoidable errors per distinct first pair once we exhibit matching policies.

## Attainment, minimum menu and checks

For a fixed policy, list all reachable masks. Give each mask a row of a matrix $T$ counting the multiplicity of each successor over the 16 observed pairs and their nonempty response groups. The initial error vector is $v_0(S)=|S|-1$ and $v_{h+1}=Tv_h$. The independent program checks the vector identity

$$v_6-6v_5+9v_4-4v_3=0$$

at every reachable state. Multiplying by $T$ proves it at every subsequent depth. Its characteristic polynomial $(x-4)(x-1)^2$ also annihilates the claimed error formula. Checking the first six root values now establishes equality for all budgets. The [certificate](../reports/width-v1/certificate.json) gives the full transition counts after grouping states with the same first four error counts and checking that every member has identical successor-class counts.

| Policy | Reachable masks | Verified classes | Mask–pair decisions |
|---|---:|---:|---:|
| Three-bit | 257 | 11 | 4,112 |
| Always wide | 209 | 9 | 3,344 |
| One extra bit | 209 | 9 | 3,344 |

A second implementation computes optimal Bellman recurrences, including alternative actions. It checks 2,891 states for the [three-bit problem](../reports/probe-theorem/certificate.json) after dropping strictly coarser choices and 1,181 states in the [unrestricted relaxation](../reports/width-v1/certificate.json). The derivation fits coefficients from depths 3–5 **and verifies the entire recurrence**. A candidate difference $a4^k+bk+c$ with $a>0$ has increasing first difference $3a4^k+b$, so an integer minimum is checked at its first nonnegative difference. The linear and negative-leading cases are handled separately.

**Minimum fixed menus.** At three bits, a single horizon-independent policy needs at least four distinct available triples. Optimality at horizons 1–3 forces a common first action for each pair type, then optimal actions on each resulting second-step branch for both remaining horizons. The [independent checker](../scripts/check_theorem.py) exhausts 261,632 candidate covers containing an eligible first distinct-pair action. No three-element menu satisfies all requirements. At four bits or wider, every two-element menu is dominated by some pair from the eight relaxed choices. All 28 such pairs fail already at horizon three, even with horizon-aware decisions. The best misses by 84 histories. A one-element menu is a subset of a two-element menu. The exhibited three-element wide menu attains the optimum.

**Scope of verification.** The [C99 kernel](../native/c99/questions.c) matched all widths, selected triples and successor masks of the executable Python policies for all 10,800 reachable mask–pair decisions across the three profiles. The arithmetic argument covers unbounded word widths. The actual compiler checked widths 4–16 for the three wide witnesses. Both independent programs were written in the same project. This is a computer-assisted proof for a specified finite process, without a proof assistant or external reproduction.

## Reproduce

```powershell
python -I -S scripts/check_width.py
python -I -S scripts/check_theorem.py
python -m experiments.width --output reports/width-v1 --check
python -m experiments.width --output build/new-width --cc C:/msys64/ucrt64/bin/gcc.exe
```

The first two commands need only Python's standard library. The third recomputes the mathematical results and checks the archived native digest. The fourth builds a fresh native library and exercises every reachable decision. Use a new directory for each build.

This construction draws on [active programming by example](https://aclanthology.org/2023.emnlp-main.312/) and [hypothesis separation under sequential testing](https://proceedings.neurips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf). Those ideas motivate the question design. The compulsory-collision argument, the menus, and the integer counts here are specific to this assignment process. See [the transfer protocol](BIT_BUDGET_PROTOCOL.md) for an empirical test outside the proof assumptions.

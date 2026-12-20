# Inferring a repeated hidden state from six moves

Kai William Piper · SONAPSE-AXIOM · [protocol and prior work](LOOP_PROTOCOL.md)

**What an observer can certify.** Six uninterrupted movements back and forth along one edge are enough to certify that this particular agent will never finish its current leg unaided, provided its wall memory stayed fixed during those choices. The monitor never sees the obstacle clock. It needs only the movement direction, a signal for breaks in the movement sequence and a flag for newly learned walls.

This is a project-authored proof about the [specified courier simulator](../environments/courier.py). Safe operation of a physical robot is a different problem.

## Recurrence of a partially observed clock

Fix a reachable target, observed static map and deterministic tie order on a grid. Between wall observations the planner treats unknown cells as open. It either collects at its target or seeks a first step on a shortest path, temporarily excluding one cell if an obstacle is sensed in an adjacent cell. An obstacle prevents *entry* for that tick. The clock and its trajectory are independent of the agent. Time since start and time remaining do not affect action selection. A leg ends at the requested station or depot.

Let $D(x)$ be distance to the target on the known map with the moving obstacle omitted. This distance is finite because the observed walls are a subset of the true walls, and the task is reachable. Consider a movement $x\to y$ with $D(y)\ge D(x)$. There must be a **unique** descending neighbour of $x$ on the known map, and the obstacle occupies it.

To see this, any descending neighbour $z$ starts a shortest path from $x$. Such a path cannot visit a different neighbour of $x$ later. Jumping directly from $x$ to that neighbour would shorten it. Thus blocking any one adjacent cell other than $z$ leaves this descending route available. The planner would then make distance progress. There is at least one descending neighbour. Only one can be blocked. This proves both uniqueness and the obstacle's location, even without sensing the obstacle directly in the monitor.

Now suppose the same closed walk of $d$ movement steps occurs **three times consecutively** with an unchanged target and known map. A closed walk has at least one nondecreasing step by telescoping its distance changes. At the corresponding offset in all three repetitions the obstacle must occupy the same uniquely identified neighbour. Those ticks are $t,t+d,t+2d$.

The gate runs along a segment of $L\ge2$ cells and back again without pausing. It has period $p=2(L-1)$. Every cell occurs in at most two phases per period. Hence two of the three ticks are congruent modulo $p$. It follows that $p$ divides $d$ or $2d$. In both cases $p$ divides $2d$.

Two walks apart, the agent is at the same location with the same wall memory, target, cargo and obstacle phase. The terrain and remaining ordered pickups are fixed. The outgoing observation and transition are deterministic. Inductively the same two walks will repeat forever if the deadline is removed. They have no collection or delivery. Hidden wall configurations outside that walk cannot break the recurrence.

The monitor uses $d=2$. Its evidence consists of six moves, each one after the first reversing its predecessor. The clock must have period 2 or 4. Any newly discovered wall clears prior evidence **before** the current movement is counted. The first movement therefore uses the same updated wall set as the other five. A wait or collection clears the partial count.

More generally, with at most $m$ visits to a cell per period, $m+1$ matching traversals force repetition of a phase at the common offset. The argument uses one moving blocker and a fixed deterministic response. A different path policy, times of day, memory decay, an obstacle that can remain stationary for unbounded time, or multiple blockers can defeat the inference.

## Consequences of intervention

Two agents use the same observations and original policy up to and including the sixth movement. If the original would finish by *any* deadline, the certificate cannot have fired. The entire successful trace, including when pickups occur, is identical. If the monitor fires, no later change can turn a previously successful mission into a failure. A missed deadline may remain a miss. This is a statement about simulator ticks and exogenous inputs. Extra computation can affect a real-time implementation.

After a trigger, take a shortest step on the static known map and wait if that step is currently occupied by the gate. A wait leaves the map and chosen step unchanged, because all four neighbours were just sensed. The gate moves every tick, so this step is free next tick. An executed step always enters a cell certified free of walls by adjacent sensing. Conditional on a fixed target and unchanged map each executed step reduces $D$ by one. There are finitely many additions to wall memory and finitely many target changes. Consequently this fallback eventually finishes on every reachable board with an unlimited deadline. The six-move trigger need not detect every possible failure.

For a concrete loose time bound let $V$ be the number of grid cells, $W$ the number of undiscovered walls, and $k$ the number of remaining pickups plus the final depot leg. Between successive changes in the map or target there are at most $V-1$ distance-decreasing moves. A wait can be charged to its immediately succeeding move. Hence at most $2(V-1)(W+k)+k-1$ ticks suffice **after** switching. This bound says little about the much shorter experimental deadlines.

Scoring an order requires exact recognition and completion on time. For each fixed prediction, the completion indicator can only increase, so the same dominance applies to deliveries. An incorrect order remains incorrect. This transfer across recognisers needs observations on later trips to be exogenous to all previous paths. In a different environment a saved trip could change the next observation or reward.

## How much state is required?

Over the observation alphabet of movement directions and reset signals, recognise the event that **some** uninterrupted alternating run of length six has occurred. The start state, four possible last directions at lengths 1 to 5 and an absorbing detected state give 22 states. Every state is reachable. From a state of length $r$ a suffix of $6-r$ alternating moves starting with the reverse of its last move triggers detection. That suffix cannot trigger from a shorter state. From another state of equal length but a different final direction, the same first suffix movement starts a new length-one run, too short to trigger. The absorbing state is distinguished by the empty continuation. Thus all 22 states are distinguishable. Any deterministic finite-state machine for this exact event on arbitrary input strings needs at least five bits. This minimality concerns the event language, rather than every possible navigation algorithm or only physically reachable strings.

The recurrent variable fits in one byte. It does not replace the current position, wall bitset, cargo, ordered word, program, BFS temporaries or neural connection memory. Bit count and implementation memory have different meanings. A table and a threshold circuit are other ways to implement the same update.

# Counting obstructions without seeing a clock

Kai William Piper · SONAPSE-AXIOM · [Registered study](CONTACT_PROTOCOL.md) · [Python](../axiom/memory/contacts.py) · [C99](../native/c99/contact.c)

An agent can certify recurrence of a hidden physical state **without storing a clock or the path**. Under the assumptions below one byte suffices to guarantee eventual completion on every supported reachable map without changing any already successful trajectory. Recognising the first triplicate of *any* contact label in an unrestricted observation stream is a different and more expensive task. On the largest board it takes exactly 96 bits. Neither claim establishes how often a mission will meet a tight deadline.

## From what the agent sees to what must recur

Assume the original local [Courier](../environments/courier.py). The known walls grow monotonically. A station visit, a pickup and a change of target follow its deterministic rules. Unknown cells are treated as free. Movement depends on the current location, remembered map, target and the current adjacent gate. Neither elapsed time nor a private changing state enters the original action selection. The gate traverses a single vertical, contiguous, obstacle-free segment of at least two cells, then reverses. It has no dwell ticks. Its initial phase and column can be unknown. It blocks entry, while allowing the agent to wait in place. A reachable ordered path exists with the gate omitted.

Define an epoch by a fixed remembered map and unchanged pickup index. A pickup clears contact history even when the next target repeats. Learning a new wall clears it before the next decision. Let $f(p)$ denote the first step of the shortest route from position $p$ on the static remembered map with the gate omitted. The tie order is fixed. A contact occurs exactly when $f(p)$ is occupied by the gate. The agent knows this because the step is adjacent. If a different adjacent cell is blocked, $f(p)$ is still the original choice. A shortest path through $f(p)$ cannot visit another neighbour of $p$ later, since a direct step to that neighbour would shorten the route. Removing a different neighbour cannot promote a previously nonpreferred step. This permits one search away from contacts and two at unresolved contacts.

At a contact write the agent's position as $(x,y)$, the fixed column of the observed gate as $g$, and the grid side as $n$. Give the monitor only the token

$$j=3y+(x-g)+1,\qquad 0\le j < 3n.$$

For a fixed column, equal tokens entail identical agent positions, even though the monitor never stores $g$. Within an epoch equal positions also have the same preferred cell. On every occurrence of that token the gate occupies that one cell. Its trajectory visits each cell in at most **two distinct phases** per period. Three occurrences force equal hidden phase on at least two occasions. These two decisions therefore have the same position, gate phase, static environment, accumulated map, target and cargo. Both have already observed their neighbours. A finite deadline apart, the original deterministic policy must repeat the segment between them indefinitely. There is no pickup, delivery or map change on that segment.

A monitor can safely intervene **before the action of the third occurrence**. The repeated-state argument reasons about continuing the unchanged policy from the current observation. It does not require actually executing that action. The three contacts need not be consecutive, evenly spaced or separated by identical movements.

## Which guarantees fit in a byte?

Write $s=3n\le60$. Consider these independent monitors, all reset at the same epoch boundaries. A trigger persists until the end of the mission.

* **First.** Remember the first token and whether it has occurred once or twice. Switch at its third occurrence. A transient first contact may never recur.
* **Streak.** Replace the saved token on a mismatch. Switch on three successive equal contact tokens. Intervening ticks without a contact have no effect. Alternating distinct tokens can be missed.
* **Count.** Switch at contact $2s+1$. Some token must then have occurred at least three times. Its identity is immaterial.
* **Hybrid.** Use the first rule until the first mismatch. At a mismatch, the previous run length is exactly the number of earlier contacts in this epoch. Credit these and the current token, and use the count rule from there until reset. Switching modes never loses a contact. Codes 1 through $2s$ store token and multiplicity. Codes $2s+2$ through $4s$ store $2s$ plus the cumulative count. Zero is empty and 255 signals intervention. The largest ordinary code is 240.
* **Bank.** Keep all ternary counts and switch on the first third occurrence. The bank is the earliest detector of that exact event. Additional reasoning about the map could justify earlier intervention.

Every switch implies that the original policy would never finish unaided. Thus for **every initial phase and every deadline** a successful original trajectory is unchanged, action for action. This preserves successes of the original controller. Two alternative detectors can save different subsets of original failures. A monitor can trigger too late to save a deadline. All guarantees concern simulated ticks, with computation outside the step budget.

**Eventual completion.** Suppose there were a nonterminating unswitched execution. It has only finitely many map discoveries and pickups. In the final epoch every noncontact movement strictly reduces the integer static distance to the target. If contacts stopped, that distance would reach zero, contradicting the choice of epoch. Infinitely many contacts force count, hybrid and bank to trigger. After a switch, always waiting for a blocked preferred step ensures progress. A wait leaves the static plan unchanged and the gate moves away on the next tick. Every executed move decreases the distance until a discovery or pickup. There are only finitely many such interruptions, so eventual completion follows.

For a coarse explicit bound, set $V=n^2$, $W$ equal to the number of real walls and let $k=5$ count four pickups and the final return. Before switching, each epoch has at most $2s$ unresolved contacts and at most $2s+1$ intervening runs of at most $V-1$ descending steps. At most $W+k$ epochs and four pickups suffice. In the switched suffix, at most $2(V-1)$ movement and wait ticks per epoch suffice. A loose upper bound on total ticks is

$$(W+k)\left[(2s+1)(V-1)+2s+2(V-1)\right]+4.$$

The switching contact itself is the first tick of the switched suffix. This bound deliberately overcounts epochs in both parts. It is not a practical short-deadline guarantee. First and streak have no analogous proof by this counting argument.

## The cost of detecting every triplicate immediately

Take an arbitrary stream from $s$ named symbols. The question is whether **any symbol has occurred at least three times** since the last reset, with a persistent yes answer after the first such event. Before that event, all $3^s$ vectors of counts in $\{0,1,2\}^s$ are reachable by presenting each symbol its prescribed number of times. Any two distinct vectors differ in some coordinate. Append just enough copies of that symbol to make the larger count three. The resulting answers differ. A triggered state is distinguishable from every nontriggered state by an empty continuation. Thus a deterministic streaming monitor of this exact language requires $3^s+1$ states, and the count vector plus a latch attains the bound.

On the 20 × 20 grid the nominal alphabet has 60 tokens, so $2^{95}<3^{60}+1\le2^{96}$. Packing five trits per byte uses values 0 through 242, with 255 in the first byte and zeros elsewhere as the latch. Twelve bytes attain the lower bound for the largest alphabet. Padding can cost additional bits on smaller boards. For comparison, the first-token rule has $2s+2$ distinguishable states including empty and triggered, only 122 at the largest size. Its two multiplicities can be separated by adding one matching symbol, and different tokens by adding the one or two copies needed to trigger one state. From empty these short suffixes cannot trigger.

These lower bounds refer to arbitrary symbol streams with a specific detection requirement. A real map may make many such streams impossible. Neither the complexity of all possible navigation policies nor the optimal controller for a given map distribution follows from this result. The simulator assumptions would fail for multiple obstacles, hidden motion-dependent state, noisy contact signals, a changing gate column or arbitrary pauses.

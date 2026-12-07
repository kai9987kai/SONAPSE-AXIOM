# Architecture and contracts

A trial has observed sensor vectors of shape `[steps,16]` and exactly `steps+1` three-bit unsigned operands. The sensor decoder proposes four logits for each observed step. The graph adds a bounded recurrent correction. Online calibration and associative retrieval contribute additional scores when explicitly enabled and supplied support examples. A deterministic argmax selects a module. A11 may add a fixed prototype vote when the top-two logit margin is below 0.65. The software variants execute the same selected operators directly.

The compiler lowers a registered finite program to a DAG of AND, OR and NOT. It emits Boolean graphs, fixed threshold units, smooth sigmoid approximations and signed INT8 coefficients. Ripple-carry addition wraps modulo the declared width. XOR, min/max, count, comparison, reverse, sorting networks, all-of constraints, binary DFA unrolls and graph/grid reachability share the graph builder. Native C offers specialized three-bit integer operations and a packed decoder. Finite audit coverage for compositions is explicitly bounded. Unit tests exercise other primitives on controlled domains.

The connectome is a sparse edge list over registered module populations with signed weights, leaky rates and a recurrent residual. The hard caps bound incoming absolute weight, nodes and edges. Growth, pruning, graft removal and restoration are explicit. Graph edits leave compiled circuit weights intact. The pilot models module competition and coarse time constants, with no calibrated synapses, dendritic biophysics or externally initialised synaptic map.

The controller uses a small eligibility matrix with decay, reward clipping and slow consolidation. The Oja update is available as an isolated local-rule research primitive. The active online assay uses the labeled support split and keeps the global decoder immutable. Memory includes a bounded episode deque, merged semantic prototypes, working traces, and an in-memory procedural cache. A bounded SQLite store can persist support exemplars. World-state measurements use a trial-local obstacle map under partial observation. For current experiments, topology and procedural artifacts are regenerated from code.

The grid agent decodes an observed resource signal and replans via shortest path given its current partial wall map and visible hazard. It collects the requested resource, responds to a delayed instruction switch, and returns home. The benchmark reads the full state for scoring and safety of world generation. The policy uses the observed local wall map and disclosed resource coordinates.

## Formats

| Format | Contract |
|---|---|
| AXM1 v1 | Little-endian header `4sBBBB` for magic, version, hidden count, bit width and scale mode. Two dense layers in 16→h→4 order. Each layer stores row or matrix FP32 scales, FP32 biases and low-bit-first two's complement weights. Symmetric scale codes exclude the most-negative value. |
| AXB1 v1 | Little-endian header `4sBBB` for magic, version, built-in baseline type and hidden width. Followed by row-major FP32 tensors in registered module state order. |
| PICO v1 | Upstream loader and published artifacts are replayed intact through the PICO reproduction adapter. |

The auditor checks digests, package sizes, tensor ranges, registered modules, trace costs and finite circuit equivalence. Integrity verification binds bytes to a supplied manifest. Authenticating manifest authorship requires an independently trusted digest or signature. A trace validates the captured execution record. Verification scope does not extend to all possible behavior of general neural models.

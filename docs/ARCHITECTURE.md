# Architecture and contracts

## From EXG1 to AXN1

The optional [native simulator](NATIVE_MOTION.md) accepts EXG1 outputs in packet order or one assigned word per map. It uses the first field as an itinerary. Maps enter a separate simulator input. They never enter the sensor network. The local controller observes adjacent walls and a moving gate. Its map grows after observations. The [movement monitor](../research/LOOP_PROOF.md) reads actions and resets, while [contact monitors](../research/CONTACT_PROOF.md) read repeated obstructions of a preferred step. The switch to waiting lasts until the end of the mission. Ground-truth orders enter only the scorer.

Sensor state persists within one stream. Motion state resets on every board. The [paired replay](../scripts/route_stream.py) begins both wiring schedules at sensor state 154 and reconstructs each subsequent state from the preceding output. A returned itinerary and an exact request match are separate indicators. The offline views consume the predicted orders and check the paths using a third implementation. No model state is updated by an HTML viewer.

## Sensor and memory paths

These paths are additional specialists. They use the original project's CPU execution and audit interfaces. The exact graph pilot, its weights, and its command-line modes are still available.

1. **Observe.** The optical model consumes 64 integers scaled internally. The speech model consumes 104 pooled coefficients and uses training-only feature statistics. A separate kernel reads eight coordinate pairs. The classifiers are frozen during the paired sensor tests. [Inputs](../DATASET_CARD.md)
2. **Compose.** An arithmetic instruction can represent uncertainty over operators. A repeated variable has one shared identity. The [binding experiment](../research/BINDING_PROTOCOL.md) sums over compatible identities. AXJ1 also handles absent or uncertain links through the declared [mixture](SENSORS.md). Execution can skip evaluating images when a bound settles the winner.
3. **Retain.** The courier sees a mask with two known speech positions and four camera items. AXW1 ranks connections using their recency. AXF1 decodes an index into a set of matchings, mixes it with the reset law, scores words and compresses the next posterior back to one index. The states use different priors and encodings. Choose a contract before starting a stream. [AXW1](COURIER.md) · [AXF1](FACES.md)
4. **Act.** The simulator commits to an order before movement. A software planner updates a partial map while visiting stations and returning to the start. The controller receives neither the true order nor a success label. Map bytes and wiring bytes serve different purposes. [Environment](../research/COURIER_PROTOCOL.md)
5. **Inspect.** The workbench exposes the selected word, memory and route. For AXF1 the search either proves a strict bound or checks all words. The bound certifies only a score comparison. We separately verify the sensor bytes, predictions, state updates, outcomes and runtime parity. [Scope](../research/RESULTS.md)

### Interoperability

AXG1, AXS1 and AXK1 are standalone assets with contracts and manifests. AXJ1, AXW1 and AXF1 combine sensor sections with version-specific headers and a digest. AXR1 transports replies. The original AXM1 and PICO parsers retain their prior meaning. Consumers should validate the exact format, version, input shape, ranges and digest before processing. No implicit conversion of algorithm state, checkpoint averaging or format substitution is supported.

## Original instruction pipeline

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

---
license: cc-by-4.0
tags:
- sonapse-axiom
- cpu
- quantized
- multimodal
- finite-state
---

# AXIOM-GATE-6789

Kai William Piper (kai9987kai) · SONAPSE-AXIOM · seed 211 · experimental EXG1 controller for digits 6–9

Predict a four-stop itinerary from two audible speech positions and four digit images in unknown order. This model keeps one byte of state across trips. A small learned rule decides when the agent may use earlier observations to change the full answer. By default, history can only resolve a tie between two possible orders.

The complete inference assets are **4,996 bytes**. Keep both files together.

| File | Bytes | SHA-256 |
|---|---:|---|
| `model.axf` | 4,976 | `46b18116815dda989638d5823678fdac90bcd049fe9bd1fed37838b32054d5ac` |
| `rank.exg` | 20 | `871e32fe5aecd1ea9e00005333bd3d1f842bed8b83391b36b2b156f2e35fff50` |

Generated runtime tables, scratch buffers, software, feature extraction and the simulated environment are separate. The model accepts two precomputed rows of 104 pooled MFCCs and four 8 × 8 images of optical block counts. See the [input contract, C99 commands and trace examples](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/GATE.md).

## Run

From the [source tree](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning) with NumPy, run the following example. This uses the first test packet and the fixed deployment seed, with reset state 154.

```python
from pathlib import Path
import numpy as np
from axiom.gate import trial
from axiom.router import ranked

folder = Path("exports/AXIOM-GATE-6789")
assert ranked.inspect(folder)["files"]["rank.exg"]["sha256"] == "871e32fe5aecd1ea9e00005333bd3d1f842bed8b83391b36b2b156f2e35fff50"
model = ranked.load(folder)
row = trial("6789", "drift", 1)["rows"][0]
x = row["input"].split()
result = model.predict(int(x[0]), np.array(x[1:209], "f4").reshape(2, 104),
                       np.array(x[209:], int).reshape(4, 64), state=154)
assert result["word"] == row["orders"]["constrained"]
print([digit + 6 for digit in result["stations"]], result["state"])
```

Supply the returned state on the next packet. Start every new independent stream at 154. The EXG1 state uses a different codebook from original AXF1. Do not interchange saved states.

## Training and validation

The 104→24→4 speech and 64→16→4 optical networks are unchanged from AXIOM-FACES-6789. They were trained with AdamW from simulated outcome labels, then quantised per row to INT8 with FP32 statistics and biases. The event controller was fitted separately on order labels from both alphabets using 10,240 training decisions for this seed. Exhaustive search over 2,373 eligible thresholds selected `23 23 27 27`. The labels, hidden wiring and boards are unavailable at inference. Deployment seed 211 was fixed before evaluating the new streams.

Each row reports **this checkpoint** on 20,480 test trips in 160 streams. The missions share real digit examples with simulated pairing, erasure, changing wiring and route deadlines. Delivery requires both a correct order and a timely return.

| Condition | Correct orders | EXG1 deliveries | AXF1 delivery | Memory off |
|---|---:|---:|---:|---:|
| 8% uniform redraw | 17,448 | 17,243 (84.19%) | 85.28% | 56.27% |
| Independent uniform redraw | 11,652 | 11,508 (56.19%) | 54.48% | 56.27% |

Across all 20 paired model fits, delivery averaged 81.69% under drift and 54.48% under independent redraw. Against the fixed rank gate the drift gain was 0.442 percentage points. Compared with the original AXF1 the change was −1.379 points under drift and +1.596 points with independent redraw. The equal-search-budget unconstrained control and the 192-byte filter both delivered more often under drift. Results apply to this simulation. The two test orientations share observations. The study reuses human examples and cannot establish generalisation to arbitrary speech or real driving.

From reset, under fresh independent uniform camera permutations, the probability of allowing arbitrary changes at any fixed trip is at most 16/5201. With exchangeable hidden tasks this bounds the possible reduction in expected order accuracy. It gives no deadline or lifetime guarantee. An already trusted state at a switch requires a different bound. See the [proof](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/EXG_BOUND.md), [all controls and uncertainty](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/EXCHANGE_RESULTS.md) and [individual results](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/exg-test-v1/receipt.json).

## Attribution

M. Bedda and N. Hammami (2008), [Spoken Arabic Digit](https://doi.org/10.24432/C52C9Q), and E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Models and adapted examples use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Transformations include digit selection, speech pooling and deduplication, synthetic pairing, erasure, permutation, training, quantisation and program selection. Code under MIT. No endorsement is implied.

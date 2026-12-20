---
license: cc-by-4.0
tags:
- sonapse-axiom
- quantized
- cpu
- multimodal
---

# AXIOM-COURIER-0123

Kai William Piper (kai9987kai) · SONAPSE-AXIOM · experimental four-station decoder · seed 211

This **4,976-byte** specialist sees four handwritten digits in an unknown order and hears two spoken digits in known positions. It predicts the station sequence, using the previous three-byte state to track how images and speech correspond. Its digit alphabet is 0, 1, 2, 3 in station order. It takes pooled UCI features and 8 × 8 block counts. Raw audio and photos require separate processing. Inputs are paired synthetically.

## Run

Use the [source checkout](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning) and NumPy. This example reads the first drift mission using only the two available speech readings.

```python
from pathlib import Path
import numpy as np
from axiom.quantisation.courier import decode, inspect
from axiom.connectome.wiring import PERMUTATIONS
from datasets.utterances import corpus
from datasets.handwriting import population

path = Path("exports/AXIOM-COURIER-0123/model.axw")
assert inspect(path)["sha256"] == "30ea4a3fe9c4435440db1387ff050ea5231038a215570eb9544666784d8e8f5d"
model = decode(path.read_bytes())
speech = corpus(0, False)[0]
images = population([0, 1, 2, 3], train=False)[0]
with np.load("reports/courier-v1/0123.npz", allow_pickle=False) as f:
    active = ~f["missing"][0]
    mask = int(active @ (1 << np.arange(4)))
    camera_order = np.argsort(PERMUTATIONS[f["links"][1, 0]])
    result = model.predict(mask, speech[f["voice_ids"][0, active]],
                           images[f["visual_ids"][0, camera_order]])
    print(result["stations"], result["code"].hex())
```

The test fixture uses a permutation to assemble camera observations. The decoder never receives that permutation. Pass `result["code"]` as the fourth argument for the next mission in this stream. Do not share it between unrelated streams. The [stream specification and Windows examples](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/COURIER.md) cover the C99 command as well.

## Training and evaluation

The two AdamW classifiers each trained for 100 steps on CPU. Speech uses 64 variance-selected simulated four-bit responses and a 104→24→4 network. Vision uses 512 paired final arithmetic responses and a 64→16→4 network. The 3,728 learned scalars and 208 speech statistics are stored with row-wise INT8 weight codes and FP32 scales, statistics and biases. The AXW1 file includes a 32-byte contract, AXS1 (3,656 bytes), AXG1 (1,256 bytes) and 32-byte digest. The ordinal memory rule and word summation have no fitted weights. Separate assets include the executable, its generated structures, map, working memory and test records.

On 512 held-out simulated drift missions, this model predicted **418** exact itineraries. The local planner delivered **400** correctly before the deadline. Over 20 training seeds with these same missions, delivery averaged 79.01% versus 52.41% for the memoryless comparison and 82.15% for a 192-byte numeric Bayesian filter. Immediately after a change the ordinal model averaged 47.05%. When the correspondence was redrawn every time, ordinal delivery fell to 50.67%. Human speakers and writers are held out, but test samples recur. The pairing, erasures, changes, world layouts and deadlines are simulated. Three-byte storage applies only to the persistent wiring. The hard-observation result does not certify empirical accuracy, probability calibration or safety. The planner is separate.

[Study protocol](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/COURIER_PROTOCOL.md) · [All outcomes](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/courier-v1/receipt.json) · [Windows parity](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/courier-native-v1/receipt.json)

## Attribution and licence

M. Bedda and N. Hammami, [Spoken Arabic Digit (2008)](https://doi.org/10.24432/C52C9Q), and E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits (1998)](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Both sources and this model use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include digit selection, deduplication, speech pooling, simulated pairing, occlusion, permutation, training and quantisation. The runtime uses the MIT licence. No endorsement is implied.

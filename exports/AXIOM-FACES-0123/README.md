---
license: cc-by-4.0
tags:
- sonapse-axiom
- cpu
- quantized
- multimodal
---

# AXIOM-FACES-0123

Kai William Piper (kai9987kai) · SONAPSE-AXIOM · experimental digit-sequence decoder · seed 211

This **4,976-byte** AXF1 model predicts a sequence from digits 0, 1, 2, 3. Each mission supplies two spoken digits at known positions and four handwritten digits in unknown order. A single byte between missions stores one of 251 groups of plausible sensor wirings. A group is a set of matchings in a graph. The decoder accepts pooled MFCCs and optical block counts. The sequences, pairings, changing connections and deliveries are simulated.

## Use

From a [source checkout](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning) with NumPy, run the following to replay the first drift mission.

```python
from pathlib import Path
import numpy as np
from axiom.quantisation.fixed import decode, inspect
from axiom.connectome.wiring import PERMUTATIONS
from datasets.utterances import corpus
from datasets.handwriting import population

path = Path("exports/AXIOM-FACES-0123/model.axf")
assert inspect(path)["sha256"] == "59a043d0ddd7460672be04f75974f0a6bf2e558b528acf193133e81b79dba48e"
model = decode(path.read_bytes())
speech = corpus(0, False)[0]
images = population([0, 1, 2, 3], train=False)[0]
with np.load("reports/faces-v1a/0123.npz", allow_pickle=False) as f:
    available = ~f["missing"][0]
    mask = int(available @ (1 << np.arange(4)))
    order = np.argsort(PERMUTATIONS[f["links"][1, 0]])
    packet = model.predict(mask, speech[f["voice_ids"][0, available]],
                           images[f["visual_ids"][0, order]])
    print(packet["stations"], packet["state"], packet["strict"])
```

The environment assembles the camera order. The decoder sees only the two feature rows, the mask and the four images. Pass `packet["state"]` as the fourth argument on the next trip. Restart with 250 for a new stream. [Windows commands and file format](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/FACES.md)

## Learning, validation and limits

The model reuses the released AXS1 and AXG1 sensor parameters byte for byte. AdamW trained both networks for 100 CPU steps. The 104→24→4 speech network uses 64 simulated four-bit answers chosen with feature variance. The 64→16→4 image network uses 512 simulated paired arithmetic answers. The two networks store 3,728 learned scalars and 208 speech statistics with per-row INT8 weights, binary32 scales, biases and statistics. Fixed-order binary32 sensor reductions lead to 512-unit count vectors. The decision and the one-byte projection then use exact integers. The 32-byte header, 3,656-byte and 1,256-byte sections and 32-byte digest are all required. The native executable, generated tables, current buffers, planner and map are accounted separately.

On 5,120 gradually rewiring missions, this checkpoint chose **4523** correct orders and the local planner completed **4406** correct deliveries. Its certificate identified **4453** strict winners, including **267** wrong orders. A certificate compares alternative model scores. It cannot establish that the image or speech evidence is correct.

Across 20 training seeds on the same missions, delivery averaged **86.41%**, compared with 82.51% for one-byte top-wiring confidence and 87.44% for the 192-byte Bayesian filter. Under fresh random wiring every mission, AXF1 fell to 55.23%. The trial reuses held-out human examples and previously inspected simulations. It does not establish performance on recorded multisensor journeys, arbitrary speech, arbitrary handwriting or real vehicles.

[Scoring rule](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/FIXED_FACES_PROTOCOL.md) · [Individual cases and comparisons](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/fixed-faces-v1/receipt.json) · [C99 verification](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/fixed-native-v1/receipt.json)

## Attribution and licence

Mouldi Bedda and Nacereddine Hammami (2008), [Spoken Arabic Digit](https://doi.org/10.24432/C52C9Q), and E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Models and adapted examples in this bundle use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include digit selection, speech pooling and deduplication, simulated pairing, training, quantisation, erasure and permutation. The code uses the MIT licence. The dataset creators have not endorsed the project.

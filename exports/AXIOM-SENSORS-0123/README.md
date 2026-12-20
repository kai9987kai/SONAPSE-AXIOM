---
license: cc-by-4.0
tags:
- sonapse-axiom
- quantized
- cpu
- multimodal
---

# AXIOM-SENSORS-0123

Kai William Piper (kai9987kai) · SONAPSE-AXIOM · research specialist · seed 211

This **4,992-byte** model takes four spoken digits in the form of pooled UCI coefficients, up to four optical digit images and nine integers. It predicts the result of an eight-step calculation. The four digits 0, 1, 2, 3 represent addition modulo eight, bitwise XOR, minimum and maximum respectively. The first four operations repeat in the same order. The optional images may be aligned, rotated, shuffled or unrelated. The model weights those possibilities equally before seeing the evidence.

The quickest route tests whether a single interpretation of the speech has a strict majority for every possible image reading. A positive decision above the numerical guard lets the program skip the images entirely. Otherwise the runtime requests all four images and sums over 256 assignments. The shortcut preserves the model's answer under the specified arithmetic. An incorrect prediction can also pass the check.

## Use

From a [source checkout](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning) with NumPy, run this example on the first archived program. Set `path` to a local copy of the model if necessary.

```python
from pathlib import Path
import numpy as np
from axiom.quantisation.joint import decode, inspect
from datasets.utterances import corpus
from datasets.handwriting import population

path = Path("exports/AXIOM-SENSORS-0123/model.axj")
assert inspect(path)["sha256"] == "c2e427ec94cc89b1bf567ac9fd9a7d3475490eb6ff2b8e7ae11057e6a2eb29a1"
model = decode(path.read_bytes())
voice, _, _ = corpus(0, False)
images, _, _ = population([0, 1, 2, 3], train=False)
with np.load("reports/alignment-v1/0123.npz", allow_pickle=False) as data:
    print(model.predict(data["x"][0], voice[data["voice_ids"][0]],
                        lambda: images[data["permutation"][0]]))
```

The C99 command `axiom-joint model.axj` reads speech before requesting optical data. See [input formats and examples](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/SENSORS.md). AXJ1 is independent of AXM1 and PICO. The 48-byte header, embedded AXS1 (3,656 bytes, 104→24→4), AXG1 (1,256 bytes, 64→16→4) and 32-byte content digest are the entire model. The file includes 3,728 learned scalars with INT8 weight codes, FP32 scales and biases, and 208 normalisation statistics. Executable, documentation and sample inputs are separate.

## Training and evaluation

Two CPU networks trained separately for 100 AdamW steps. The speech learner recovered training symbols from 64 four-bit simulated replies selected with a variance criterion. The optical learner used 512 paired final answers and maximised the mass of compatible operator assignments. Both were quantised by row. The order model and stopping rule have no fitted parameters.

On the fixed evaluation set, the released pair answered **8036/8,192 (98.10%)** correctly. Of 2,048 per condition, 2032 were correct with aligned images, 2022 with rotations, 2013 with shuffles and 1969 with unrelated images. The spoken programs repeat across conditions. The quick test needed no images for 1257 of those 2,048 distinct program rows. Both Windows executables reproduced every saved decision.

Across all 20 model seeds, average accuracy was 97.47% against speech alone at 95.24%. The separate 256-program acquisition study skipped all images on 61.13% of trials. Gains depend on the mixture of conditions. Unrelated images can hurt. Test speakers and writers are held out, but samples recur across generated programs. The cross-modal links are simulated. There is no paired human recording, live microphone decoder, camera pipeline, open-set detection, guarantee of calibration or general arithmetic reasoning.

[Training and evaluation protocols](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning/research) · [Native parity](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/joint-native-v1/receipt.json) · [Precision trade-offs](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/joint-v1a/receipt.json)

## Attribution and licence

* M. Bedda and N. Hammami, [Spoken Arabic Digit (2008)](https://doi.org/10.24432/C52C9Q), UCI Machine Learning Repository.
* E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits (1998)](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository.

Both sources and this model are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered classes and duplicates, pooled speech frames into eight temporal bins, constructed arithmetic examples, trained classifiers and quantised weights. The runtime code uses the MIT licence. No endorsement is implied.

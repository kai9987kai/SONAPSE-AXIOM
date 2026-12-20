---
license: cc-by-4.0
tags:
- image-classification
- sonapse-axiom
- cpu
- quantized
---

# AXIOM-GLYPH-6789

A four-class optical operator recogniser for 8 by 8 UCI block counts, by Kai William Piper (kai9987kai). Each image depicts a handwritten 6, 7, 8 or 9. A separate application contract assigns these classes to add modulo eight, XOR, minimum and maximum in order. The raw AXG1 format holds operator weights and has no digit identifier. Always check the accompanying manifest and contract before combining it with AXIOM-VOICE-6789.

## Training and evidence

Seed 211, 512 terminal replies, credit sampling. The CPU learner received 1,024 different training images in pairs. It learned from the probability mass on operator pairs compatible with each answer, using 100 AdamW updates (learning rate 0.02, decay 0.01). The [outcomes protocol](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/OUTCOME_PROTOCOL.md) records the supervised controls. The released INT8 model identified **693 of 714** held-out images correctly (97.06%). The same writers and images recur in later simulated programs, so trials do not represent new independent people. Closed set only. A digit outside the alphabet, a blank image or a photograph can produce a confident error.

```python
from pathlib import Path
from axiom.runtime.sensors import inspect_optical
from axiom.quantisation.glyph import decode
from datasets.handwriting import population

folder = Path("exports/AXIOM-GLYPH-6789")
assert inspect_optical(folder)["contract"]["digits"] == [6, 7, 8, 9]
model = decode((folder / "glyph.axg").read_bytes())
x, y, _ = population([6, 7, 8, 9], train=False)
print((model.probabilities(x).argmax(1) == y).sum(), len(y))
```

The affine layers are 64 → 16 → 4 with a hidden ReLU and 1,108 learned values. The decoder divides integer counts in [0,16] by 16. The model occupies 1,256 bytes with row scales, biases and header. Required assets including configuration and manifest total **1,848 bytes**. Runtime, card and external observations are separate. This specialist is incompatible with AXM1 and PICO loaders.

E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits (1998)](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected four classes, removed duplicate training bitmaps, simulated arithmetic answers and trained and quantised a network. This package carries CC BY 4.0. The project code is MIT licensed. No endorsement is implied.

---
license: cc-by-4.0
tags:
- sonapse-axiom
- quantized
- cpu
- speech-features
---

# AXIOM-VOICE-6789

Experimental INT8 neural specialist for isolated **6, 7, 8, 9** in the UCI Spoken Arabic Digit feature convention. It always chooses one of these four classes. It does not implement waveform processing, speaker recognition, transcription or a general voice assistant.

## Reuse

Supply eight equal-duration temporal means of the 13 source MFCCs, ordered by time then coefficient. The model includes the feature means and standard deviations. The following example uses a project checkout and NumPy.

```python
from pathlib import Path
from axiom.quantisation.speech import inspect, decode
from datasets.utterances import corpus

path = Path("exports/AXIOM-VOICE-6789")
print(inspect(path))
model = decode((path / "voice.axs").read_bytes())
x, _, _ = corpus(model.first, False)
print(model.first + model.probabilities(x[:3]).argmax(1))
```

AXS1 uses a 104→24→4 ReLU network with 2,620 learned scalar parameters and 208 stored normalisation values. The 3,656-byte binary contains 2,592 INT8 weights, 28 float32 row scales and biases each, 832 normalisation bytes and an eight-byte header. Required model assets total **4,299 bytes** including the contract and integrity manifest. Executable, documentation and optional evaluation data are separate.

## Evidence

The [speech protocol](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/SPEECH_PROTOCOL.md) chose this example in advance. A variance criterion ordered an unlabelled training pool of 384. A terminal-answer simulator supplied 64 four-bit replies. The network learned the exactly decoded symbols for 100 AdamW steps. Seed 211 classified **857/866 (98.96%)** distinct test utterances correctly. Over all 20 shuffles the packed classifier averaged approximately 98.19%, versus 99.15% for the conventional kernel control with the same acquisition policy. These measurements use the fixed UCI speaker split. They do not imply performance on new microphones, languages, populations or continuous speech. Scores may be miscalibrated.

M. Bedda and N. Hammami, [Spoken Arabic Digit (2008)](https://doi.org/10.24432/C52C9Q), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We averaged coefficient sequences in time, removed exact duplicates within splits, selected subjects' utterances by digit alphabet, fitted normalisation statistics and trained and quantised weights. The package carries CC BY 4.0. Project code uses the MIT licence. No endorsement is implied.

# AXIOM Faces · a one-byte memory for four-stop delivery

Each camera sees four handwritten digits. Speech reports only two of the four positions. Earlier missions can help the agent infer which image fills each slot. The AXF1 decoder keeps a single byte identifying a group of plausible wirings. “Faces” refers to sets of perfect matchings in a graph. The models process digit features.

## Run the Windows bundle

Verify the [published archive checksum](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/exports/faces-release.json) before executing anything. Extract the archive to a new directory. It includes two model files, C99 sources, two unsigned standalone commands, example inputs, expected outputs, a native verification receipt and a Python standard-library checker. Only the checker requires Python.

```powershell
python verify.py
python verify.py --execute x64
Get-Content samples/0123.txt | .\bin\axiom-faces.exe .\models\AXIOM-FACES-0123\model.axf
Get-Content samples/6789.txt | .\bin\axiom-faces-arm64.exe .\models\AXIOM-FACES-6789\model.axf 250
.\bin\axiom-faces.exe tables
```

Use `--execute arm64` for the native Windows ARM64 build. A compatible Windows ARM64 host can exercise both with `--execute both`. The table diagnostic prints the generated geometry and score workspace sizes, the 251 masks with their members, the 24 permutations with their 256 word indices, and the 256 histogram multiplicities. The manifest detects differences relative to a trusted distribution. It does not authenticate its own origin.

A reference source build for a POSIX host with OpenSSL development files is

```sh
cc -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Werror src/fixed_cli.c src/fixed.c src/voice.c src/glyph.c -lm -lcrypto -o axiom-faces
./axiom-faces models/AXIOM-FACES-0123/model.axf < samples/0123.txt
```

Use MinGW and `-lbcrypt` on Windows. The measured builds cover Windows x64 and ARM64. Use binary32 arithmetic with default rounding, separate products and sums and no fast math. The host checks the file length, digest, contract and sections. Direct C callers must supply valid buffers of the declared sizes and verify the digest before the first step.

## Wire protocol

The optional second argument is the initial decimal state in 0–250. Start with **250** or omit it for a new stream. Each line is one mission of 465 space-separated numbers. First supply a mask with two of four bits set (3, 5, 6, 9, 10 or 12). Bit zero indicates whether the first stop is audible. Follow with two 104-value rows of pooled speech in increasing position order. Each has eight time bins by 13 MFCCs in time-major order with finite values within [−32, 32]. End with four camera images in observed order, each a row-major 8 × 8 grid of integer block counts in [0, 16]. This command accepts prepared features, with no access to the underlying pairing. A malformed packet, model or reserved state exits with status 2. The earlier AXW1 model and its three-byte state are separate contracts.

One line of output contains six exact decimal integers.

| Position | Field | Meaning |
|---|---|---|
| 1 | word | Winning itinerary 0–255, most significant base-four digit first. Add the alphabet offset to each digit. |
| 2 | state | One byte to resume on the next packet. Use an independent state for every stream and model. |
| 3 | strict | 1 if the proposed order beats a proved upper bound on every competing order, otherwise 0 and the command performs exhaustive search. |
| 4 | candidate | Proposal from the strongest weighted component. May differ from field 1. |
| 5 | candidate_mass | Exact mixture score for the proposal. |
| 6 | upper | Sum of the per-component strongest alternative scores. |

A strict result certifies the model's maximisation step. A misread digit can still send the agent to a wrong station. The script resets every 128 missions in the research experiment. The command waits for an explicit restart. Fields 5 and 6 can exceed the exact integer range of a JavaScript Number. Preserve them as decimal strings or big integers. Do not use score magnitudes as calibrated probabilities.

## Python and workbench

In the [repository](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning) run `python -m axiom audit exports/AXIOM-FACES-0123`. With that source on the Python path, run the following inside the extracted bundle.

```python
from pathlib import Path
import numpy as np
from axiom.quantisation.fixed import decode, RESET
agent = decode(Path("models/AXIOM-FACES-0123/model.axf").read_bytes())
state = RESET
for line in Path("samples/0123.txt").read_text().splitlines():
    row = line.split()
    y = agent.predict(int(row[0]), np.array(row[1:209], "f4").reshape(2, 104),
                      np.array(row[209:], int).reshape(4, 64), state)
    state = y["state"]
    print(y["stations"], state, y["strict"])
```

From the checkout use `python -m axiom serve --port 8788` and visit [Courier](http://127.0.0.1:8788/courier). Choose **AXF1 integer** and **40 streams**. In the route proof panel try the two examples. Trip 25 under drift scores a strict winner with a wrong digit sequence. Trip 5,120 under complete redraw has competing orders tied for first. The inspector sums all 24 × 256 terms independently. Blocking a connection changes the current scores and bound while preserving the unmodified state update.

## Model layout and resource costs

| Byte offset | Length | Contract |
|---|---:|---|
| 0 | 4 | ASCII AXF1 |
| 4 | 4 | Version 1, profile 1, alphabet start (0 or 6), four slots |
| 8 | 4 | Little-endian uint16 section sizes 3656, 1256 |
| 12 | 8 | Four digit labels, then four station indices 0–3 |
| 20 | 12 | Speech and camera INT8 widths, two visible rows, smoothing 1/100, hazard 2/25, count exponent 9, Q30, 16 squarings, gap clip 32, 251 states |
| 32 | 3,656 | AXS1 speech classifier |
| 3,688 | 1,256 | AXG1 optical classifier |
| 4,944 | 32 | SHA-256 of the preceding 4,944 bytes |

The required **4,976 bytes** include the entire specialist model. Runtime costs are separate. Each command holds the model, generated tables (8,880 B), score workspace (2,760 B), current features, local variables, stack frames, C runtime and operating system buffers. These figures are partial allocations, not peak RAM. Commands are 30,720 B x64 and 27,648 B ARM64. The 23,040 B x64 measurement library lives in the source tree. A separate Python simulator owns map storage, collision checks and planning.

## Interpretation

The [scoring contract and proof](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/FIXED_FACES_PROTOCOL.md) define a new probability approximation. The INT8 networks use floating-point reductions. After the count conversion, bounded integer arithmetic determines all subsequent decisions. [Every fixed result](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/fixed-faces-v1/receipt.json) is paired with the [earlier floating experiment](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/faces-v1a/receipt.json). On gradual drift both groups passed the predeclared half-percentage-point preservation margin. Relative to full Bayesian memory there is still a delivery gap. On independent rewiring, dropping history helped. The [native evidence](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/fixed-native-v1/receipt.json) includes all controls, inconclusive certificates, malformed inputs and raw timing samples.

Mouldi Bedda and Nacereddine Hammami (2008), [Spoken Arabic Digit](https://doi.org/10.24432/C52C9Q), and E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Models and adapted examples in this bundle use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include digit selection, speech pooling and deduplication, simulated pairing, training, quantisation, erasure and permutation. The code uses the MIT licence. The dataset creators have not endorsed the project.

# AXIOM Courier

Two people can ask for the same sequence using different sensors. The courier heard only two of four digits. It also saw four handwritten digits, but the order of the images can change. Can earlier missions help it choose which station to visit next?

The two models in this release accept digits 0–3 and 6–9 respectively. Each reads two pooled speech samples and four optical samples. It ranks 24 possible connections between sensors, then chooses a four-stop order. Only three bytes per stream carry the ranking to the next mission. The controller does not receive the true connections, erased speech, pickup labels, delivery score or a warning when the connections change.

The inputs are **simulated pairings** of two independent UCI test sets. The included commands do not capture audio or images. They infer a route. The project's separate Python simulator follows it using a partial map, wall memory, a moving gate and a finite deadline.

## Try a stream on Windows

Verify the published SHA-256 of the ZIP before using its contents. Extract the ZIP to a new folder and open PowerShell there. On an ARM64 machine add `-arm64` before `.exe` or use the ARM64 verification option. The commands work offline. Only the optional integrity and example checker uses Python.

```powershell
python verify.py
python verify.py --execute x64
Get-Content samples/0123.txt | .\bin\axiom-courier.exe .\models\AXIOM-COURIER-0123\model.axw
Get-Content samples/6789.txt | .\bin\axiom-courier.exe .\models\AXIOM-COURIER-6789\model.axw edges
.\bin\axiom-courier.exe identifiers
```

The checker compares every file against the manifest. A digest detects changes relative to a trusted copy. It cannot establish who created a file. Native programs are unsigned. Read the sources or build locally if desired. From the extracted directory on an OpenSSL-equipped POSIX host, a reference build is

```sh
cc -O2 -std=c99 -ffp-contract=off -Wall -Wextra -Werror src/courier_cli.c src/wiring.c src/voice.c src/glyph.c -lm -lcrypto -o axiom-courier
./axiom-courier models/AXIOM-COURIER-0123/model.axw < samples/0123.txt
```

On Windows use MinGW with `-lbcrypt` instead of `-lcrypto`. In the repository the same sources live in `native/c99`. The released builds and parity evidence cover Windows x64 and ARM64. The binary format is little-endian and requires IEEE binary32.

## Stream interface

Pass a model file and optionally either the decimal state identifier or the word `edges`. Starting a new process without an identifier resets the stream. Keep one process or state per independent sensor pair. The experiment resets every 128 missions. There is no implicit sequence reset inside the command.

Each line has 465 whitespace-separated decimal fields. The first is a four-bit mask with two set bits, one for each **available** speech position. Bit zero denotes position one. In increasing position order supply two rows of 104 finite coefficients in [−32,32], each flattened in time-major order after eight-bin pooling over 13 channels. Then supply four 8 × 8 row-major optical digit images in observed order, with integer block counts from 0 to 16. One valid record produces one output line. A malformed record, invalid state or invalid model terminates with status 2. Do not feed blank lines.

| Output field | Interpretation |
|---|---|
| 1 | Itinerary as a base-four word in [0,255], most significant station first. For example 27 visits stations 0, 1, 2 and 3. |
| 2 | New state in [0,899374]. Save this decimal number for the next process. In `edges` diagnostic mode this is the hex string of the eight direct strength bytes instead. |
| 3 | Best connection set as a 24-bit mask. Bit zero corresponds to the identity. Permutations in lexicographic order map speech slot to camera slot. |
| 4 | Hard compatibility mask for this observation. An inconsistent reading contributes the full mask. |
| 5 | Inconsistency flag. A one means the classified symbols admit no matching. The old ordering survives, and the soft readings still enter the itinerary decision. |
| 6–9 | Four speech class indices, with −1 at erased slots. |
| 10–13 | Four camera class indices. |

To recover digits, add the alphabet's first digit to each nonnegative index. Conversion from the base-four word to station indices in Python is `[(word >> s) & 3 for s in (6, 4, 2, 0)]`. Only field 2 in the default mode is a restart identifier. A three-byte file stores that identifier with `value.to_bytes(3, "little")`. It has no checksum or replay protection. Resets must be deliberate. Do not use a state from another stream, model or method.

## Python and dashboard

From the source checkout use `python -m axiom audit exports/AXIOM-COURIER-0123` or run `python -m axiom serve --port 8801` and open [the courier view](http://127.0.0.1:8801/courier). With NumPy and the sample rows in the ZIP, the decoder can also run outside the simulator.

```python
from pathlib import Path
import numpy as np
from axiom.quantisation.courier import decode
model = decode(Path("models/AXIOM-COURIER-0123/model.axw").read_bytes())
state = bytes(3)
for row in Path("samples/0123.txt").read_text().splitlines():
    tokens = row.split()
    speech = np.array(tokens[1:209], dtype="f4").reshape(2, 104)
    camera = np.array(tokens[209:], dtype=int).reshape(4, 64)
    record = model.predict(int(tokens[0]), speech, camera, state)
    state = record["code"]
    print(record["stations"], int.from_bytes(state, "little"))
```

## AXW1 binary contract

| Offset | Bytes | Meaning |
|---|---:|---|
| 0 | 4 | ASCII AXW1 |
| 4 | 4 | Version 1, ordinal profile 1, first digit (0 or 6), four positions |
| 8 | 4 | Two little-endian uint16 lengths, 3,656 and 1,256 |
| 12 | 8 | Four digit identities and corresponding station indices 0–3 |
| 20 | 7 | Speech bins 8, coefficients 13, weight bits 8, image width 8, height 8, pixel maximum 16, weight bits 8 |
| 27 | 5 | Two speech erasures, smoothing numerator 1 and denominator 100, ten rounding decimals, 20 state bits |
| 32 | 3,656 | Unmodified AXS1 voice network and statistics |
| 3,688 | 1,256 | Unmodified INT8 AXG1 optical network |
| 4,944 | 32 | SHA-256 of the preceding 4,944 bytes |

The complete file is 4,976 bytes. AXW1 does not change AXJ1, AXM1 or PICO. The visual section alone cannot identify its digit alphabet. The packer checks it against a separate audited training manifest before binding the sections. Compare released file hashes when importing. A consistent file header alone does not attest that weights have the claimed semantics.

## Algorithm and limits

The two classifiers run in binary32. Scores use double precision, 1% uniform smoothing and the first maximum after rounding normalised route probabilities to ten decimals. For each compatible edge record how long it survived since the last contradiction, ordered by rank. For a wiring take its weakest edge. Keep every wiring tied for the highest such minimum. Sum over these wirings for each possible itinerary, giving them equal weight. This reuse of current evidence in both the hard selection and the soft route score is a heuristic. The [proof for ideal hard observations](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/WIRING_THEOREM.md) does not prove correctness with classification noise. Even exact agreement across runtimes can preserve wrong actions.

The enumerative code spends time regenerating children. The Windows implementations generate a 1,388-byte shared structure, use one 2,496-byte menu and two 32-byte chains during updates, and keep the raw model, input, logits, temporary scores and runtime stack separately. A direct edge diagnostic uses eight persistent bytes. The enumeration checker uses extra scratch space and streams a digest over 899,375 records. The Python reference instead caches the finite intersection graph. No peak RAM or native speed claim follows from the state size.

Study details include [the protocol](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/COURIER_PROTOCOL.md), [C99 checks](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/reports/courier-native-v1/receipt.json) and [experiments with soft probability memories](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/POSTERIOR_PROTOCOL.md). The numeric Bayesian filter performed better than ordinal memory under simulated drift. Memory can hurt after sudden changes. These results concern four symbols, a fixed recognition pool and simulated changes. This is not a safety-critical controller.

## Credits

Kai William Piper (kai9987kai), SONAPSE-AXIOM. MIT runtime code. Models and transformed sample data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). M. Bedda and N. Hammami, [Spoken Arabic Digit (2008)](https://doi.org/10.24432/C52C9Q), and E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits (1998)](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Changes include class selection, deduplication, speech pooling, synthetic pairing, occlusion, permutation, training and row quantisation. The first eight drift missions per alphabet illustrate the interface and include failures if present. No endorsement is implied.

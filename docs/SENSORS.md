# Operating AXIOM's sensor models

The smallest way to run the paired specialist is one **4,992-byte AXJ1 file** and one executable. The inputs are features of four spoken digits and optionally four handwritten digits. You can swap individual recognisers in the separate `axiom-sensors` research program. These tools run locally and do not record audio or video. They process an ASCII stream, use no network and return 0 on normal completion, 2 on invalid data or file error. Do not accept partial results from a failed process. The Windows executables are unsigned. Verify hashes against a trusted copy of the release manifest.

## Try it on Windows

Unzip the lab distribution, open PowerShell in the extracted folder, and use the `-arm64` suffix before `.exe` for the native ARM build. The following commands run a sample transcript with both stopping routes, a full probability distribution and one isolated digit.

```powershell
Get-Content samples/joint-0123.txt | .\bin\axiom-joint.exe models/AXIOM-SENSORS-0123/model.axj
Get-Content samples/orbit-0123.txt | .\bin\axiom-sensors.exe orbit models/AXIOM-VOICE-0123/voice.axs models/AXIOM-GLYPH/glyph.axg
Get-Content samples/voice-0123.txt | .\bin\axiom-sensors.exe voice models/AXIOM-VOICE-0123/voice.axs
```

For 6789 replace `0123` with `6789` and `AXIOM-GLYPH` with `AXIOM-GLYPH-6789`. Inputs in the archive reproduce existing UCI evaluation examples. Inspect the [lab commands](NATIVE_LAB.md) for the pen classifier, binary-image adapters, reply simulator and streaming filter.

## Conditional interface

Call `axiom-joint model.axj [five|refined|full]`. The default is `five`. Use a new line after each record. The protocol is interactive.

1. Supply nine unsigned operands in 0…7 followed by four speech vectors, 425 space-separated numbers total on one line.
2. If the response is `? 4`, send four optical images in their observed order on a single line, 256 unsigned integers total. Read the next response. Do not send images for an early decision.
3. Read `= answer route margin`. The answer is 0…7. Route 0 used all images, 1 passed the five-term majority test, and 2 passed the tighter test over 256 discrete vertices. The margin is an unnormalised word-majority bound from the last check. A nonpositive lower bound is inconclusive. It is not a calibrated estimate of accuracy. The guard is 10⁻⁸. `full` always requests pixels even if the quick test would pass.
4. Repeat from the first line, or close standard input. A prepared transcript for `five` may have the wrong number of lines for another mode. Use a live client or regenerate the requests.

For a Python client in the project checkout, the same default protocol uses a callback. The optional optical loader is invoked only when the evidence requires it. Each model card supplies a complete example with data.

```python
from pathlib import Path
from axiom.quantisation import joint

def run(operands, speech, load_images):
    raw = Path("exports/AXIOM-SENSORS-0123/model.axj").read_bytes()
    return joint.decode(raw).predict(operands, speech, load_images)
```

## Input contract

* A voice vector contains 104 finite decimal values in [−32,32]. Treat every UCI frame as a constant on its time interval, average by overlap with eight equally spaced time bins, and flatten the 13 MFCCs in each bin, oldest first. The model handles normalisation. A microphone waveform or arbitrary coefficients from a different extractor are incompatible.
* An image contains 64 unsigned block counts, 0…16 in row-major order. Each count is the number of ink pixels in a 4×4 area of a 32×32 image. The model divides by 16. No resampling of photographs is built in.
* Map the ascending four digits to addition modulo eight, XOR, minimum and maximum. Starting from the first operand, apply the four operations twice in sequence to the remaining eight operands. Ties use the first maximum. The order model shares one operation assignment across repeated uses. It gives equal prior probability to an aligned view, a uniformly sampled cyclic shift, a uniformly sampled permutation, and unrelated optical input. The distributions overlap. Even a perfectly aligned view could have resulted from a random permutation. The model uses a 1% uniform component in each recogniser.
* Decimal tokens have at most 31 characters. Keep every line short and terminate it with a newline. Standard programs use one invocation per stream. None of these commands carries task memory across lines.

## Separate recogniser interface

Call `axiom-sensors voice MODEL.axs` with one voice vector per line to get the digit and four softmax values. Call `axiom-sensors orbit MODEL.axs MODEL.axg` or `axiom-sensors bind MODEL.axs MODEL.axg` with one line containing eight layout entries (0…3), nine operands, four speech vectors and four images, in that order. Use `0 1 2 3 0 1 2 3` as the layout to match the paired package. The line must fit in 32,767 bytes.

* `orbit` reports the answer, four updated probabilities of the order conditions and eight answer probabilities.
* `bind` assumes aligned views. It reports the answer, route (0 full, 1 word majority, 2 close-tie reference), and the winning and runner-up masses or conservative bounds on those masses for the majority shortcut. Small numerical differences across runtimes are possible.
* AXG1 by itself stores operation indices. The caller must check the alphabet against the accompanying contract. Use `axiom.runtime.sensors.pair` for this check or use AXJ1 where the contract is in the file.

## AXJ1 byte layout

Integers are little-endian. The SHA-256 trailer covers all preceding bytes. It detects corruption. It does not identify the publisher. Check the complete file digest separately. Unknown versions, unexpected sizes or unsupported combinations fail closed.

| Byte offset | Value |
|---|---|
| 0…3 | ASCII AXJ1 |
| 4…7 | Version 1, order algorithm 1, default quick route 1, first digit 0 or 6 |
| 8…11 | Two uint16 lengths, AXS1 then AXG1 |
| 12…19 | Four digit IDs then four operator IDs |
| 20…27 | Eight layout indices |
| 28…35 | Four prior weights, smoothing numerator and denominator, operand width 3 and bin count 8 |
| 36…43 | 13 coefficients, 24 voice hidden units, 8×8 grid, maximum count 16, 16 image hidden units and two weight precisions |
| 44…47 | Four speech and image rows, guard coefficient 1 and exponent 8 |
| 48…3703 | AXS1, 3,656 bytes including 208 FP32 statistics |
| 3704 onwards | AXG1, 168 + 136 × bits bytes |
| Last 32 | SHA-256 of header and sections |

Both networks have affine / ReLU / affine layers. Each layer stores FP32 scales by output row, FP32 biases then packed signed weight codes. Speech is always INT8. Optical widths 2 and 4 are experimental, with 4,176 and 4,448 total bytes. Only INT8 + INT8 is released. The recognisers each include their own format header. No training examples or lookup tables fitted from the test data are in the executable. AXM1 and PICO retain their own contracts.

## Building and checking

Use the following from the checkout root with a C99 compiler. For the archive, substitute `src` for `native/c99`. Windows uses `-lbcrypt` instead of `-lcrypto`. The Unix command needs OpenSSL development headers. The local validation platform was Windows on ARM, running x64 via Windows compatibility and ARM64 natively.

```sh
cc -std=c99 -O2 -ffp-contract=off native/c99/joint_cli.c native/c99/glyph.c native/c99/voice.c native/c99/orbits.c -lm -lcrypto -o axiom-joint
cc -std=c99 -O2 -ffp-contract=off native/c99/sensors_cli.c native/c99/glyph.c native/c99/voice.c native/c99/orbits.c native/c99/parallel.c -lm -o axiom-sensors
python -m experiments.joint_native --cc gcc --output build/new-joint
python -m experiments.sensors_native --cc gcc --output build/new-sensors
```

`joint_cli.c` includes `skip.c`. Compile that translation unit only once. Published x64 / ARM64 sizes are 29,696 / 27,648 bytes for the conditional command and 33,280 / 38,400 bytes for the research command. One model plus the conditional command takes 34,688 or 32,640 bytes before operating system libraries and any examples. Replaying known inputs tests numerical agreement, with no proof for arbitrary new inputs or hardware.

See the repository's `reports/joint-native-v1/receipt.json` and `reports/sensors-native-v1/receipt.json` for build flags, digests, malformed input checks and per-condition results. `research/OPTICAL_SKIP_PROTOCOL.md` derives the stopping condition and `research/ACQUISITION_PROTOCOL.md` describes a distinct, finer-grained Python image planner.

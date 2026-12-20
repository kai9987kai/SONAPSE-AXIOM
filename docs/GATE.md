# AXIOM Gate · when to use the previous trip

A courier needs a four-digit itinerary. It hears two known positions and sees four handwritten digits from cameras in an unknown order. Sometimes the wiring persists across trips. A 4,976-byte AXF1 pair of quantised neural networks and a 20-byte EXG1 control file solve this bounded assignment problem with **one byte carried between packets**. Each model handles either 0–3 or 6–9. They require preprocessed inputs. The simulated courier and its path planner are separate.

[Source](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning) · [Experiment and controls](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/EXCHANGE_RESULTS.md) · [Risk calculation](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/EXG_BOUND.md)

## Replay on Windows

Check the [ZIP digest](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/exports/gate-release.json) before unpacking into an empty directory. From that directory, choose your processor. The first two commands require Python. Both unsigned native executables work offline without Python.

```powershell
python verify.py
python verify.py --execute x64
.\bin\axiom-gate.exe .\models\AXIOM-GATE-0123\model.axf .\models\AXIOM-GATE-0123\rank.exg audit
Get-Content samples/0123.txt | .\bin\axiom-gate.exe .\models\AXIOM-GATE-0123\model.axf .\models\AXIOM-GATE-0123\rank.exg
Get-Content samples/6789.txt | .\bin\axiom-gate-arm64.exe .\models\AXIOM-GATE-6789\model.axf .\models\AXIOM-GATE-6789\rank.exg
```

For ARM64 use `python verify.py --execute arm64`. A Windows ARM64 machine with x64 emulation can run `--execute both`. The verifier checks all files, both model bindings and each sample output, then exercises restart and periodic reset when execution is requested. `samples/expected.json` contains the 32 expected predictions per alphabet. Both sample streams come from the start of held-out drift stream 1. The manifest needs a trusted external digest to establish identity.

## Reproduce a dashboard decision

Use Python 3.12 and the environment in the [reproduction guide](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/REPRODUCTION_GUIDE.md). From the source checkout, run

```powershell
python -m axiom.gate audit exports/AXIOM-GATE-0123
python -m axiom.gate serve --port 8804
```

Open [Memory lab](http://127.0.0.1:8804/gate). The original workbench, Calibration, Sensors and Courier routes still work. Each request reads one of 160 streams and recomputes seed 211's digit scores, six predictions, ranks and controller bytes. It compares those outputs to the frozen archive. Historical rates are means over 20 fits. The simulated route returns are recorded. The lab selects the first open gate with two distinct baseline answers, falling back to the first opening or trip 1. This uses no outcome labels. The level graph and byte panel always describe the learned rule, even when comparing another rule.

On the default stream, trip 18, compare the prediction with memory off. Then switch to Mirror. The same neural readings and the same byte now support the wrong hidden itinerary. The paired example illustrates the ambiguity that limits claims about the model.

Use **Mirror** to exchange the two unheard destinations and the corresponding camera connections. The packet stays the same. The delivery label or deadline can change. The two orientations have equal conditional weight under independent uniform rewiring. Under drift the mirror is a stress test. Use **Save trace** for an independently replayable packet. To run the example below save the file as `trip.json` in the checkout.

```powershell
$t = Get-Content -Raw trip.json | ConvertFrom-Json
$t.packet.input | python -m axiom.gate predict "exports/AXIOM-GATE-$($t.key)" --state $t.packet.byte.incoming
```

Field 1 should equal `packet.orders.constrained` even if a different comparison was selected. Field 2 should equal `packet.byte.post`. For a new stream use **154**. CLI replay uses the same mask and numeric row as C99. The JSON packet digest covers 208 little-endian binary32 values, 256 unsigned image bytes and four missing-position flags in that order. Soft integer itinerary scores are decimal strings to retain precision.

## Input and output contract

The native invocation is `axiom-gate model.axf rank.exg [state] [reset-period]`. An independent stream for each model needs its own state in 0–250. Omitting the state starts at 154. If supplied, the positive period 1–65,536 resets to 154 after that many rows repeatedly. The final state printed for a block is the state before this reset. Use `154 128` for concatenated benchmark streams. Without a period the command streams indefinitely until EOF. Never pass an AXF1 or AXW1 state as EXG1, or resume a different gate from the same byte. All pre-existing formats and defaults remain separate.

Each nonempty ASCII line has exactly 465 whitespace-separated numbers.

1. A mask with exactly two of the four low bits set, one of 3, 5, 6, 9, 10 or 12. Bit 0 denotes speech at the first stop.
2. Two 104-element speech vectors, in increasing audible position order. Each contains eight pooled time bins of 13 MFCCs. Use finite values in [−32, 32].
3. Four 8 × 8 camera images in the observed order, each 64 row-major integer pixel block counts in [0, 16].

No true matching, labels, delivery rewards or environment metadata enter the decoder. A rejected model or malformed record returns a nonzero exit status. A valid line yields eight decimal integers.

| Column | Interpretation |
|---|---|
| 1 | Chosen order in 0–255. Read four base-four digits most significant first, keeping leading zeros. Add 6 to each digit for 6789. |
| 2 | Next state, the only value needed to resume between packets. |
| 3 | Memoryless order with a uniform prior. |
| 4 | The same answer with the two unheard stops exchanged. |
| 5 | Which of columns 3 and 4 best fits the incoming prior. Ties retain column 3. |
| 6 | Incoming level from 0 to 4. |
| 7 | Inclusive likelihood rank among 24 permutations. Zero means no singleton to test. Divide nonzero even ranks by 2 for the level rule. |
| 8 | Permission to use any order, exactly when column 6 is 4. Permission may leave the decision unchanged. |

## Model and state bytes

`model.axf` uses the unchanged [AXF1 layout](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/FACES.md) with its own digest. The first four bytes of `rank.exg` are ASCII EXG1. The next four are `23 23 27 27` in hexadecimal, learned by constrained empirical search. Their high nibbles give promotion thresholds for levels 0–3. Their low nibbles give retention thresholds for levels 1–4. The final 12 bytes are the first 12 bytes of SHA-256 over the eight-byte prefix followed by the complete AXF1 file. This binds a program to particular sensor bytes for integrity. It does not establish authorship.

Codes 0–154 represent 155 sets of plausible assignments at level 0. The remaining codes 155–250 mean `131 + 24 × level + singleton` for levels 1–4, singleton in 0–23. Losing the singleton or changing it resets the level. Otherwise ranks 1–2 promote by one level up to 4. Rank 3 holds at levels 1 and 2, and ranks 3–7 hold at levels 3 and 4. Every other case returns to level 0. Updating follows prediction. No extra confidence register or history is required between packets.

From reset under an independent uniform camera permutation on each trip, the probability of permission on a **particular trip** is at most 16/5201. With exchangeability of the unheard tasks, this also bounds worst-case expected order-accuracy loss against memory off. This does **not** guarantee a delivery, correctness of a recognised digit, or safety after switching environments with a retained state. Starting open, the bound after just one fresh observation is as high as 7/12. Reset when starting a new independent stream. The recogniser scores should not be interpreted as calibrated probabilities.

## Build and resource boundary

The portable code uses C99. The following source build assumes a POSIX compiler and OpenSSL development headers. Windows MinGW uses `-lbcrypt` in place of `-lcrypto`.

```sh
cc -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Werror src/exg_cli.c src/exg.c src/exchange.c src/fixed.c src/voice.c src/glyph.c -lm -lcrypto -o axiom-gate
./axiom-gate models/AXIOM-GATE-0123/model.axf models/AXIOM-GATE-0123/rank.exg < samples/0123.txt
```

Tested builds are Windows x64 and ARM64. Keep binary32 rounding and separate multiplication and addition. Direct C callers must validate both file digests and sizes and supply valid buffers before calling `exg_step`. Running `audit` instead of supplying a state prints format, instructions, risk numerator, denominator, generated table bytes and scratch structure bytes. Here the latter two are 10,956 and 2,760 bytes. The 4,996-byte asset count excludes executables, one persistent byte, generated tables, temporary buffers, stack, process overhead, feature extraction and the external planning simulation. The operational memory footprint is larger.

## Attribution

Kai William Piper (kai9987kai), SONAPSE-AXIOM. Code under MIT. Models and adapted examples under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). M. Bedda and N. Hammami (2008), [Spoken Arabic Digit](https://doi.org/10.24432/C52C9Q), and E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Changes include digit selection, pooling, deduplication, synthetic matching, occlusion, training, quantisation and constrained program selection. No endorsement is implied.

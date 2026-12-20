# AXIOM lab on a CPU

This small C99 program reads local files and standard input. It needs no Python, network connection, dynamically loaded model code or project checkout at inference. The supplied executables target Windows x64 and ARM64. They use the Windows runtime and are unsigned. To build from the repository root on another system with a C99 compiler, run

```sh
cc -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Werror native/c99/lab_cli.c native/c99/geometry.c native/c99/pen.c native/c99/annotation.c native/c99/glyph.c native/c99/questions.c native/c99/switch.c -lm -o axiom-lab
```

The standalone archive places the same sources directly under `src`. Substitute that prefix and use the matching Windows binary name for each example below. See [the test receipt](../reports/lab-native-v1/receipt.json) for the actual sizes, compiler flags and model digests. For new builds run `python -m experiments.lab_native --output build/my-native --cc gcc` into a fresh folder. On a compatible Windows ARM host add `--arm64` with Zig available as `python -m ziglang`. To test only trusted archived executables on Windows ARM use `python -m experiments.lab_native --output reports/lab-native-v1 --check`.

## Six text commands

Each command stays open for multiple records on standard input. Supply ASCII numbers separated by spaces. End with EOF. Exit 0 means normal completion and 2 means invalid input or file error. The process can emit earlier valid rows before an error. For scripts, check the exit code before consuming any results. The parser has bounded token sizes. Use a trusted manifest to verify file identities independently of the runtime's format checks.

| Command after the executable | Input record | Output |
|---|---|---|
| `ask` | Profile (0 three-bit, 1 wide, 2 one extra), nonzero integer mask ≤16777215 and two visible digit indices 0..3 | Width and three chosen operands, then 16 integer masks indexed by answer. Zero marks an impossible answer. |
| `annotate` | Number of opaque items 1..4096 and reply limit 0..4096, then one 0..7 answer after each question | Each `? i j a b c` asks for the final value of operation j applied to the result of i on a,b and operand c. The final `=` line lists labels, with -1 for unknown. |
| `pen path/pen.axk` | 16 integers, x then y for each of eight ordered points, 0..100 | Predicted digit and four uncalibrated kernel scores in increasing digit order |
| `classify path/glyph.axg path/view.axt` | One 1,024-character token of zeroes and ones, row-major 32×32 binary ink | Top class index and four softmax values |
| `filter` | Four strictly positive likelihoods normalised to sum to one | Four posterior context masses, three reset-rate masses and the log predictive probability of the supplied normalised evidence |
| `basis` | No input | Diagnostic dump of all 126×1024×64 linear map coefficients, one ASCII A..Q per value 0..16 |

Begin `ask` at mask 16777215. Bit i is the i-th lexicographic permutation of add, XOR, min and max. Each accepted result selects the next mask. This ideal policy assumes known glyph identities and truthful replies. The [calibration proof](../research/ONE_EXTRA_BIT.md) applies in that setting. For recognition uncertainty use the Python posterior model.

`annotate` is a separate problem. Each item has its own operation with the same 0..3 indexing. With three items, for example, send `3 2`. Answer the first question with 2, the next with 3, and the decoder returns `= 1 1 1`. The Python implementation also includes other acquisition policies. Only the registered adaptive three-bit decoder is in the C99 command.

`filter` starts with uniform mass over 12 joint states. Each row updates the previous state. Restart the process to start an independent trajectory. The mode-switch share is 0.01 and reset rates are 0.05, 0.30 and 1. The caller supplies likelihoods. The command excludes sensor preprocessing, context estimation and action selection.

## Binary contracts

* AXK1 has an eight-byte little-endian header (ASCII magic, version byte 1, first digit 0 or 6, uint16 support count n from 1 to 256). It stores 16n unsigned coordinate bytes, four float32 scales then 4n signed INT8 coefficients in support-major order. Codes −128 are reserved. Multiply each column by its scale. Each support contributes exp(−squared distance/20000) times its four coefficients. First maximum wins. Output scores use double precision. Each classifier package includes its own support and attribution.
* AXT1 contains the magic, version 1 and one code 0..125. The code indexes the Cartesian product in `axiom/learning/geometry.py`. Width is the slowest index, followed by height, slant and horizontal offset. The inverse warp uses exact integer coordinates and counts 4×4 blocks. Code 121 preserves the square grid, 49 is the fixed centred 20×32 view.
* AXG1 remains compatible with the pre-existing `glyph.c` reader. The standalone `glyph` executable also performs hard and marginalised program inference on 8×8 counts. AXM1, AXC1 and PICO are separate formats.

## Limits of the parity result

The reachable `ask` state graphs were exhausted. For the adapter, all basis vectors determine the entire linear transform because each output sums a fixed subset with repetitions and never exceeds 16. Floating point scorer agreement is measured on specified finite inputs. The annotated streams include all full completions through six items and all 160 empirical support trials. The checks are not certification of arbitrary models, compilers or hardware. Timing measurements for separate earlier kernels do not measure this text protocol. Runtime memory, executable size, example files, compressed download size and model asset size are different quantities.

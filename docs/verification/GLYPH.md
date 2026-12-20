# AXIOM-GLYPH · small Windows commands

Kai William Piper (kai9987kai) · SONAPSE-AXIOM · independent deployment supplement

This archive adds smaller C99 commands for the two released handwriting specialists. Their weights, class order and inference rules are unchanged. The full lab release remains available. Both packages expect 64 processed block counts per digit. They cannot read photographs or general text.

| Windows command | Original | This build | Reduction |
|---|---:|---:|---:|
| x64 | 146,242 B | 22,016 B | 84.95% |
| ARM64 | 190,976 B | 18,432 B | 90.35% |

The model assets including contract and manifest require 1,852 B for 0–3 and 1,848 B for 6–9. One x64 command plus the 0–3 assets totals 23,868 B. Native ARM64 plus those assets totals 20,284 B. These file sizes exclude operating system libraries, runtime memory, examples, documentation and the verifier. The smaller build strips symbols. The compiler flags and revised source order are recorded in `rebuild.json`. Neither lower latency nor lower peak RAM follows from file size alone.

## Run

Check the [download digest](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/verification/compact-glyph.json) first. Review the included C sources and use only a trusted distribution. The Windows executables are unsigned. Extract to a new directory. The verifier uses only the Python standard library. The native commands run without Python.

```powershell
python verify.py
python verify.py --execute x64
Get-Content samples/glyph-0123.txt | .\bin\glyph.exe .\models\AXIOM-GLYPH\glyph.axg
Get-Content samples/glyph-6789.txt | .\bin\glyph.exe .\models\AXIOM-GLYPH-6789\glyph.axg --hard
```

For Windows ARM64 use `--execute arm64` and `bin\glyph-arm64.exe`. The verifier tests the marginal mode against eight archived answers per architecture. The flag `--hard` selects the greedy decision. Each input line begins with the number n of operations (1 through 8), then n+1 operands (0 through 7), followed by n observations of 64 row-major integer counts (0 through 16). Output contains eight scores, one for each possible answer from 0 to 7. The first maximum is chosen. The four classes correspond in order to addition modulo 8, XOR, minimum and maximum. The command-line tool must be given the appropriate model file.

## Validation scope

The [project check](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/verification/compact_glyph.py) uses 1,024 programs of each length 2, 4 and 8 per alphabet, seed 810017. Across two architectures, two alphabets and two modes it made **24,576 action comparisons** covering 6,144 distinct input rows by design. The same inputs are used across engines. The smaller commands matched the original native score streams byte for byte and had zero argmax differences from NumPy. Maximum absolute score discrepancy from NumPy was below 0.00000066. See `parity.json`. This measures agreement on a frozen suite, separate from classification accuracy. Model cards report 705/720 and 693/714 correct on their closed-set image cohorts.

The [source checkout](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning) contains the training banks and full verifier. In that checkout use `python -m docs.verification.compact_glyph --check` on Windows ARM64 with x64 support. To rebuild from the full lab ZIP, use `python -m docs.verification.compact_glyph --build build/new-glyph --cc C:/msys64/ucrt64/bin/gcc.exe` with the recorded GCC and ziglang versions.

## Attribution

The code and AXIOM-GLYPH (0–3) model use the included MIT licence. The AXIOM-GLYPH-6789 model and the sample input features use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. We selected two four-digit alphabets, combined images with synthetic arithmetic instructions, trained two classifiers from simulated feedback and quantised the resulting weights. The original authors and UCI have not endorsed the project.

# SONAPSE-AXIOM lab for Windows

Eight compact specialists, four CPU programs, C99 sources and small labelled example transcripts. Kai William Piper (kai9987kai) · research release 0.2.0.

Start with [the sensor instructions](docs/SENSORS.md) or [the calibration and handwriting tools](docs/NATIVE_LAB.md). Use a trusted copy of the external release digest to check the ZIP file before running binaries. From the extracted folder the following command runs the 0–3 model on the bundled speech and handwriting examples.

```powershell
Get-Content samples/joint-0123.txt | .\bin\axiom-joint.exe models/AXIOM-SENSORS-0123/model.axj
```

Lines beginning with `?` request optical data. Output lines beginning with `=` give the predicted answer, route and decision bound. The sample transcript supplies exactly the requested images. In the separate `glyph` tool, input a length (1…8), length + 1 operands and that many 64-count images. It prints the eight answer probabilities. The `--hard` flag after the model path selects the individual maximum of each operation. The `bin` directory contains unsigned Windows x64 and ARM64 builds. The `-arm64.exe` files run natively on compatible Windows ARM machines.

The optional `python verify.py` checks each member against `manifest.json`. Add `--run x64`, `--run arm64` or `--run both` on compatible machines to exercise the samples. Use Python 3.10 or newer with its standard library. No Python dependency is needed to use the executables themselves. `samples/expected.json` contains model decisions, which can be wrong. See each model's card for evaluation and limitations.

For the dashboard, full Python package, training, provenance, papers, negative findings and replay scripts use the [research repository](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/codex/outcome-learning). The native release covers bounded inference. The temporal read study and adaptive planner are separate Python experiments.

## Licences

The software and AXIOM-GLYPH 0–3 model use the included MIT licence. The other model folders and the example data carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Consult the cards for exact transformations and intended use. Source observations are from the UCI Machine Learning Repository.

* M. Bedda and N. Hammami, [Spoken Arabic Digit (2008)](https://doi.org/10.24432/C52C9Q). Pooled into eight relative time bins.
* E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits (1998)](https://doi.org/10.24432/C50P49). Selected block-count images, reordered in synthetic arithmetic tasks.
* E. Alpaydin and F. Alimoglu, [Pen-Based Recognition of Handwritten Digits (1996)](https://doi.org/10.24432/C5MG6K). Selected coordinates used as samples and kernel supports.

The models use subsets of the original classes. No endorsement is implied.

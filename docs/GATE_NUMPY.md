# Portable NumPy inference for EXG1

Download the single [NumPy ZIP](https://github.com/kai9987kai/SONAPSE-AXIOM/raw/codex/outcome-learning/exports/SONAPSE-AXIOM-gate-numpy.zip) and check it against the [published digest](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/exports/gate-numpy.json). Use a trusted Python 3.10+ installation with NumPy. Run the ZIP directly, without extracting. It contains readable Python source, two compact models, attribution, example inputs and expected outputs. It needs no checkout, data directory, browser, network or training packages.

```powershell
python SONAPSE-AXIOM-gate-numpy.zip verify
python SONAPSE-AXIOM-gate-numpy.zip demo 0123
python SONAPSE-AXIOM-gate-numpy.zip demo 6789
python SONAPSE-AXIOM-gate-numpy.zip sample 0123 | python SONAPSE-AXIOM-gate-numpy.zip predict 0123 --json
```

The verification command checks archive contents relative to the internal manifest and replays eight archived decisions across both models. Verify the outer checksum **before** execution. A self-check cannot establish trust in untrusted code. The demonstration predicts before showing the target and route feasibility. Each alphabet uses trips 1, 2, 17 and 18 from its first held-out drift stream with the recorded incoming state. The `sample` command prints the first two consecutive input rows. The `predict` command has no access to truth or outcomes and reads one packet per line from standard input.

For your own features use `predict 6789` or `predict 0123`. Each line contains one erasure-mask complement, two 104-value speech rows and four 64-integer images. The mask says which positions have speech. See the [full packet and output format](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/docs/GATE.md#input-and-output-contract). Use `--state N` to restore the incoming byte or start at 154. Optional `--period 128` resets after each block. Plain output uses the same eight fields as the Windows executables. The optional JSON view adds the predicted digits and intermediate scores. Preserve the integer score strings for exact comparisons.

The ZIP contains 11 unmodified project modules, four package namespaces and three codec subsets. The builder selects exact function definitions from source, omitting unrelated imports and exporters. The neural and state calculations remain unchanged. Use the full source checkout for the workbench, research, training and other interfaces. The ZIP size excludes the Python interpreter and NumPy. Each alphabet needs 4,996 bytes of model assets, a one-byte state and additional working memory.

Code by Kai William Piper (kai9987kai) under MIT. Model and adapted sample data are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). M. Bedda and N. Hammami (2008), [Spoken Arabic Digit](https://doi.org/10.24432/C52C9Q) and E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Adaptations include pooling, digit selection, deduplication, synthetic pairing, erasure, training, quantisation and constrained control learning. See the bundled cards for evidence and limits.

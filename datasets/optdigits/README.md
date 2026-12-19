# Optical Recognition of Handwritten Digits

E. Alpaydin and C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository. These two original data files are redistributed unchanged under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project's MIT license applies to the AXIOM code. The authors and UCI do not endorse this experiment.

| Original file | Rows | SHA-256 |
|---|---:|---|
| [optdigits.tra](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra) | 3823 | e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd |
| [optdigits.tes](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes) | 1797 | 6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8 |

The [dataset documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) reports disjoint groups of 30 training writers and 13 test writers. Each row has 64 block counts in [0,16] followed by a class in [0,9]. Writer identifiers are absent from these processed files. AXIOM checks the hashes, shape, ranges and cross-file image overlap. Experiments filter specified classes, scale counts by 1/16 and build synthetic instruction sequences in memory. No preprocessing is fitted to the test file.

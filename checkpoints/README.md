# Checkpoint index

## Follow-up studies

* [Optical recognition](../reports/outcomes-v1/) contains 20 seed directories. Each stores the learned and centroid tensors for all alphabet, allocation and budget conditions. The planned INT8 export uses seed 211, 512 queries and the credit condition. [Independent replay](../reports/outcomes-replay.json)
* [Speech bank](../reports/speech-v1/) stores neural and kernel results, including the four-bit variance-selected classifier at 64 replies. The neural export is AXS1. [Data preparation](../datasets/speech/README.md)
* [Pen input](../reports/annotation-v1/) uses kernel ridge regression. The AXK1 packages carry their support coordinates, coefficients and contract. They do not require a training corpus at inference time.
* [Released model directories](../exports/) include the standalone optical, pen and speech packages, joint arithmetic AXJ1 and stateful AXW1. The latter two wrap the exact same INT8 sensor sections. Their task contracts differ.

The study archives support inspection and replay. The follow-up models do not include an AdamW state for arbitrary mid-step continuation. [Reproduction and recovery](../REPRODUCTION_GUIDE.md)

## Original pilot

The benchmark keeps checkpoint, dataset and receipt provenance together. See [pilot seed checkpoints](../reports/pilot/) for the teacher, distilled and direct PyTorch models, NumPy decoder, packed export and baseline bundles. [Full campaign outputs](../reports/full/) follow the same layout. The standalone release artifact is in [exports](../exports/AXIOM-NANO/).

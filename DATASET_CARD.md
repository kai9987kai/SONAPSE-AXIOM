# Dataset card

## AXIOM noisy instructions v1

Synthetic three-bit unsigned operands and four operation labels map to a fixed 16-channel sensor codebook. The generator perturbs scale, offset and additive noise, then rounds observations to a 1/256 grid. The shifted sensor also permutes and mixes channels. Answer labels are computed with the ordinary modular interpreter. The corpus supports exact scoring and releases as reproducible fixtures under the project MIT license.

Train, validation and in-domain evaluation have shared opcode families with disjoint hashed structural keys. Training uses single operations and same-operation pairs. The compositional split uses distinct mixed pairs. The longer split has four steps. Sensor-shift evaluation uses mixed pairs while adaptation sees separately seeded labeled single-step support. Generator streams, corpus counts and exact digests are in the receipt. Samples are deduplicated by structural key and observation bytes. Distinct noisy examples can share training task structures.

A3 and A4 know the generating codebook. Learned variants receive symbol labels during supervised perception training. End-to-end learned baselines receive final answers. A5 controls for using shared perception supervision with a learned answer head. This is a meaningful inductive-bias comparison in a constructed setting, with label granularity explicitly accounted for.

## SUPERMIX WordNet diagnostic

The external audit uses the pinned, spelling-matched `lexical-hard` shards from [supermix-dataproject](https://github.com/kai9987kai/supermix-dataproject/tree/950ad8ee3dc1b824007f10dd25bfd606d364cbe1/data/lexical-hard). It verifies all three shard hashes, the WordNet 3.0 license file, row IDs and split declarations. Train, validation and test share zero group IDs. Overlapping lexical items can still occur across different groups. Spelling similarity, character overlap and train answer frequency use uniform tie credit. The official similarity and Jaccard scores are reproduced. A separate learned spelling control trains on the verified training shard. The lexical data is outside AXIOM-NANO's training.

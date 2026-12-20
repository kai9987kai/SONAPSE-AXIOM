# Dataset card

## Simulated motion

The [deployment replay](research/ROUTE_RESULTS.md) takes EXG1 seed 211 with its 40,960 simulated missions, applies both recorded wiring schedules and retains wrong requests in the action traces. The 32,768 random-phase assignments run in a separate mode. These records overlap the earlier experiments. The three [paired recordings](exports/route-streams.json) were selected for inspection using the observed outcomes. They must not be used as an independent test set.

The [first set](research/LOOP_PROTOCOL.md) has 32,768 assigned itineraries plus a separate transfer evaluation reusing 40,960 EXG1 missions. The [second set](research/CONTACT_PROTOCOL.md) has 32,768 new assignments with random initial phase. Both use 32 balanced blocks, sides 5 to 20 and four stops per order. No side and seed pair overlaps between the two assigned-order sets. The second study was motivated by errors in the first. Neither set supplies new human data. All maps are generated locally. [First index](reports/loop-v1/receipt.json) · [Second index](reports/contact-v1/receipt.json)

## EX1 and EXG1 reuse of UCI data

The [EXG1 training record](reports/learn-exchange-v1/receipt.json) identifies pooled speech and image features by SHA-256. Training uses 2,614 speech and 1,534 image rows for 0–3, and 2,590 and 1,526 rows for 6–9. The [test record](reports/exg-test-v1/receipt.json) records 869 and 720 rows for 0–3, 866 and 714 for 6–9. Source attribution, preprocessing and licensing follow the sensor sections below. EXG1 adds synthetic pairing, erasure, permutation, simulated orders, constrained program fitting and alternative hidden labels. The old and new test suites reuse these human examples. Fresh generator seeds isolate the new missions, with no claim of previously unseen human cohorts.

The [EX1 plan](research/EXCHANGE_PROTOCOL.md) fixes 40 streams and four change schedules. The [EXG1 plan](research/LEARN_EXCHANGE_PROTOCOL.md) uses 40 training streams per seed per alphabet and 160 separate test streams per alphabet, 128 decisions each. The test draws are shared by all 20 sensor seeds and schedules. The mirror exchanges two unobserved positions without adding new examples. The [switch analysis](docs/verification/RECOVERY.md) is a reanalysis of EX1. No data from it were used to refit the rule.

## Sensor data in version 0.2

Each source below is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The linked inventories give attribution, transformations, original files and their hashes. The [research index](reports/research-index.json) also covers the archived forms. Data creators and UCI have not endorsed this work.

| Source | Preserved split and use | Limitation |
|---|---|---|
| Alpaydin and Kaynak, [Optical Recognition of Handwritten Digits](datasets/optdigits/README.md) | 3,823 training and 1,797 test rows. Use 64 block counts per example. Remove duplicate training images, filter classes and normalise counts. [Terminal-answer study](research/OUTCOME_PROTOCOL.md) | The source documents different writer groups. The supplied arrays lack writer IDs. |
| Semeion and Tattile, [Semeion Handwritten Digit](datasets/transfer/README.md) | 1,593 binary 16×16 images. Double the rows and columns for the raster adapter. [Transfer](research/EXTERNAL_PROTOCOL.md) | No writer-level split guarantee. |
| Alpaydin and Alimoglu, [Pen-Based Recognition of Handwritten Digits](datasets/transfer/README.md) | The first transfer study drew lines between eight coordinates. For the later [annotation study](research/ANNOTATION_PROTOCOL.md) use the original 14 test writers for support and the original 30 training writers for scoring, with 5,994 examples across the selected classes. | The reversed split avoids scoring on the earlier design cohort. These are outside the standard leaderboard protocol. The kernel exports include actual support coordinates. |
| Bedda and Hammami, [Spoken Arabic Digit](datasets/speech/README.md) | 6,600 train and 2,200 test utterances in disjoint groups of 66 and 22 speakers according to the source. Average 13 MFCCs over eight time bins. Remove 82 and 25 duplicate pooled rows respectively. [Preprocessing record](datasets/speech/provenance.json) | No raw audio or speaker IDs. No continuous speech or identity task. |

The task groups 0–3 and 6–9 are separate four-class problems. Speech features, optical blocks and pen traces do not come from linked individuals. The simulator samples them by digit and generates links, erasures, answers, changes of wiring, maps and missions. Feature selection and question policies use training pools. The observer receives only the inputs declared in each [protocol](research/RESULTS.md). Labels are available to the synthetic oracle and scorer.

Shared human examples recur in multiple tests. New seeds create different combinations, without adding new speakers or writers. Protocols distinguish the first evaluation from analyses using previously studied examples or streams. Reported intervals cannot capture variation under resampling the human populations. Keep generator, train/test and row index hashes together for replay. Never expose source row numbers as label features.

## AXIOM noisy instructions v1

Synthetic three-bit unsigned operands and four operation labels map to a fixed 16-channel sensor codebook. The generator perturbs scale, offset and additive noise, then rounds observations to a 1/256 grid. The shifted sensor also permutes and mixes channels. Answer labels are computed with the ordinary modular interpreter. The corpus supports exact scoring and releases as reproducible fixtures under the project MIT license.

Train, validation and in-domain evaluation have shared opcode families with disjoint hashed structural keys. Training uses single operations and same-operation pairs. The compositional split uses distinct mixed pairs. The longer split has four steps. Sensor-shift evaluation uses mixed pairs while adaptation sees separately seeded labeled single-step support. Generator streams, corpus counts and exact digests are in the receipt. Samples are deduplicated by structural key and observation bytes. Distinct noisy examples can share training task structures.

A3 and A4 know the generating codebook. Learned variants receive symbol labels during supervised perception training. End-to-end learned baselines receive final answers. A5 controls for using shared perception supervision with a learned answer head. This is a meaningful inductive-bias comparison in a constructed setting, with label granularity explicitly accounted for.

## SUPERMIX WordNet diagnostic

The external audit uses the pinned, spelling-matched `lexical-hard` shards from [supermix-dataproject](https://github.com/kai9987kai/supermix-dataproject/tree/950ad8ee3dc1b824007f10dd25bfd606d364cbe1/data/lexical-hard). It verifies all three shard hashes, the WordNet 3.0 license file, row IDs and split declarations. Train, validation and test share zero group IDs. Overlapping lexical items can still occur across different groups. Spelling similarity, character overlap and train answer frequency use uniform tie credit. The official similarity and Jaccard scores are reproduced. A separate learned spelling control trains on the verified training shard. The lexical data is outside AXIOM-NANO's training.

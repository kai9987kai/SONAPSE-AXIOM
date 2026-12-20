# Exact annotation by terminal feedback

The prior [external experiment](EXTERNAL_PROTOCOL.md) suggested that a conventional classifier fitted to a new sensor can beat the transferred visual network. The coordinate trajectories in the original PenDigits training file were untouched. Use those 30 writers as the **evaluation** set for this new study. Draw support only from the original test file's 14 writers, whose images informed the earlier calibration experiment. This deliberately reversed protocol is ineligible for comparison with leaderboard scores. Keep the source assignment fixed. Report overlap checks and all seeds.

## Questions

Consider opaque items, each assigned one operator from add modulo eight, XOR, min and max. A single query may reuse any two indices (including the same one twice) with any unsigned three-bit operand triple. The oracle returns only the three-bit final result. Theoretical conditions are independent uniform unknown labels, no informative side information, truthful replies and exact recovery. For a fixed reply budget count only labels determined without ambiguity. For exact recovery measure the expected number of queries. The proposed method alternates two triples (3,6,7) and (2,6,7) as needed. The next question may depend on previous answers. Prove or refute the conjectured limiting rate of 19/13 labels per reply. The theorem does not assume an image classifier.

For data, freeze the same twenty RNG seeds as the visual campaign and shuffle an unstratified pool of each alphabet's 14-writer support in each seed. The same order is shared across methods and budgets. The adaptive algorithm sees only item indices and answers. A source label simulator is used solely for the replies, scoring and direct-label controls. Do not use test accuracy or label frequency to pick questions. Check all recovered labels after acquisition. Keep unresolved items out of the fitted support. The rate under these empirical labels need not match a uniform-source result.

## Frozen comparisons

For budgets 16, 32, 64 and 128, score the two four-class alphabets separately. Use the original 16 integer coordinates scaled by 1/100. Fit multioutput Gaussian kernel ridge regression by solving (K + 0.1 I)W = Y with K(x,y) = exp(−0.5 ||x−y||²). The acquisition method is the intended experimental variable. Use the following controls on the same shuffles.

* Repeat an item twice in one suitable question to reveal one exact label per reply. Also ask a distinguishing pair of questions on two fresh items at a time. Compare a fixed pair order with variable spending, skipping a second reply when a unique pair is already known.
* Use all 2b items with fractional labels under the (3,4,1) answer mask, using b three-bit answers. Include an uninformative query floor.
* Where an ordinary two-bit label interface exists it can reveal floor(3b/2) labels at matched reply bits. Include the larger direct-label ceiling with 2b exact labels (four bits per pair). Report byte counts without assuming that b actions, 3b reply bits and 2b records are interchangeable.
* Use the same adaptive labels with Euclidean nearest neighbour and nearest centroid. Record the size and effect of per-output INT8 quantisation of the fitted kernel coefficients.

**Primary** at 64 answers compare adaptive accuracy with one known label per reply. Require a positive lower endpoint on the paired 95% Student interval over support shuffles for each alphabet. Report other contrasts independently of that result. These intervals condition on the common evaluation writers and cannot quantify the variability from drawing new writer cohorts. Fix seed 211 at 64 replies as the deployment example for each alphabet. The deployment is a conventional kernel machine with a learned coefficient matrix and explicit support points. Count every support coordinate. No previous AXG1 or AXM1 package will be overwritten.

## Provenance

E. Alpaydin and F. Alimoglu, [Pen-Based Recognition of Handwritten Digits (1996)](https://doi.org/10.24432/C5MG6K), [UCI archive and CC BY 4.0 licence](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits). The original processed file `pendigits.tra` has 7,494 rows, 502,098 bytes and SHA-256 `e2b9eb9f0d0467e2b64a4816a3420edf2b8043447576f4b84337aba44a9f97d3`. It is gzip-wrapped here without content changes. See the [dataset inventory](../datasets/transfer/README.md) for the other file and archive digest.

Related work includes [Yona et al., UAI 2022](https://proceedings.mlr.press/v180/yona22a.html) on a different comparison interface, [Takemura et al., KR 2026](https://proceedings.kr.org/2026/106/kr2026-0106-takemura-et-al.pdf) on ambiguous neurosymbolic assignments, and [Saunders, Gammerman and Vovk, ICML 1998](https://eprints.soton.ac.uk/258942/1/Dualrr_ICML98.pdf) on dual ridge regression. The arithmetic feedback protocol and its rate must be checked separately.

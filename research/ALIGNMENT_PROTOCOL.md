# Uncertain correspondence between observations

The [binding experiment](BINDING_PROTOCOL.md) found high accuracy with correct pairing and near-halving of answer accuracy with a wrong link. This separate experiment tests whether a small probabilistic model can use handwriting without knowing if its order is reliable. It uses fresh program draws from the same held-out speakers and writers. No network is retrained. The [configuration](../configs/alignment.json) and this protocol precede evaluation on these draws.

## Inputs and controls

Use the same 20 model pairs, softmax smoothing, two alphabets and crossed variable layout. Construct 2,048 new programs per alphabet with four independent uniform labels, nine independent uniform three-bit operands and observations drawn by class from the held-out pools. Share the speech observations and underlying tasks in four paired regimes. Optical examples are in order, rotated by a uniform element of the cyclic group, permuted by a uniform element of the symmetric group, or from four unrelated independent uniform classes. Include the identity among the possible rotations and permutations. No estimated policy receives the true regime, true permutation, class or row number. A diagnostic oracle receives the alignment for related rows and discards the other sensor when unrelated.

Compare speech only (hard and marginal), assuming the supplied order (hard and marginal), falling back to speech if top classes disagree, assuming unknown rotation only, assuming unknown arbitrary permutation only, and a uniform prior mixture of the four regimes. Compare a further ablation that takes the mixture posterior but multiplies its four position marginals. Report mean accuracy, Brier score and clipped log loss including each individual seed. Keep the oracle distinct.

## Orbit calculation

There are 256 possible words u of length four. Let $A(u)$ and $V(u)$ be the products of the four separate speech and image posteriors. Under equal independent label priors and a conditional independence model, the integrated likelihood ratio for an unknown uniform permutation from G versus unrelated images is

$$B_G(u) = 256\frac{1}{|G|}\sum_{g\in G} V(gu)
= \frac{256}{|O_G(u)|}\sum_{v\in O_G(u)}V(v).$$

For a fixed u every orbit element has an equal number of preimages, by composing with the stabiliser. Consequently the calculation needs just **70 rotation classes** (Burnside count $(256+16+4+4)/4$) or **35 histogram classes** (weak compositions of 4 into 4 parts). Partitioning preserves all dependence between symbol positions. Check the partitions and sums against explicit transformations for both groups. For the unrelated component the likelihood ratio is one. Normalise $A(u)\sum_h\pi_h B_h(u)$ jointly, then sum over every u producing each answer. The model is a conditional approximation with neural posterior inputs. No real-world calibration guarantee follows. In particular, the exact linkage of two equal labels need not be identifiable.

The extra evidence enters through unlabeled observations. The source prior, synthetic link frequencies and smoothing are explicit assumptions. This is a small special case of inference under symmetry, related to [Niepert and Van den Broeck, AAAI 2014](https://starai.cs.ucla.edu/papers/NiepertAAAI14.pdf) on partial exchangeability and sufficient statistics. [Zhou and Gu, ICML 2026](https://proceedings.mlr.press/v306/zhou26l.html) address missing and unaligned views using optimal transport and flow matching for clustering. The present setting instead has an explicit discrete correspondence model, known group actions and a supervised evaluation target.

## Endpoint

Average the four regimes within each paired seed. Require the mixture to beat both hard and marginal speech alone and both hard and marginal uncorrected paired fusion on answer accuracy in **each alphabet**, with positive lower endpoints of two-sided paired Student 95% intervals. Preserve per-regime losses even if average improvement is positive. Report matched mean differences by seed, nominal intervals and failures. A result on this matched synthetic prior cannot establish robustness to new link frequencies, real recordings or a different corruption process. Include the actual computing cost of the orbit reduction and the explicit mean of permutations.

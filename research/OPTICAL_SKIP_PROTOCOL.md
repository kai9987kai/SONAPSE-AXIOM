# A constant-size sufficient condition for skipping all optical inference

This is an engineering follow-up on [conditional acquisition](ACQUISITION_PROTOCOL.md). Use exactly the same cases, once the run completes. No additional sensor training, tuning of stopping thresholds or substitution of favourable regimes. The question is whether the following cheaper **sufficient** test can save CPU time when optical recognition is this small. Retain the full model whenever the proof fails.

## Derivation

Take the most likely four-symbol speech word $w$ under the independent speech product $A$ and let $p=A(w)$. Let $K(u,v)$ denote the probability of a discrete camera vertex v conditional on underlying word u with 1% symmetric smoothing. Write $a=397/400$ for a matching position and $b=1/400$ for a mismatch. Each word u with Hamming distance d from v has $K(u,v)=a^{4-d}b^d$. Define

$$g(v)=2pK(w,v)-T(v),\qquad T(v)=\sum_u A(u)K(u,v)=\prod_{j=1}^4(.99 A_j(v_j)+.0025).$$

For the matched four-way link prior, the unnormalised evidence for w minus all other words is

$$M(v)=2p-1+256(g(v)+(P_{\rm cyclic}g)(v)+(P_{\rm symmetric}g)(v)).$$

If it is positive for all vertices then the full order model has a strict majority on w at every possible image completion, by interpolation. Hence **any deterministic downstream function** of the four symbols has a strict majority on its result for w. This suffices for this arithmetic task even though some weaker conditions can also resolve its answer.

Every group mean is bounded below by $\min g$. To minimise g at fixed d, maximise T. Keep the best speech value at each matching position. Use the largest alternative at each changed position. Sort the four ratios of smoothed runner-up to smoothed leader in descending order. The product of the d largest gives the greatest possible relative T at exactly d mismatches. This reduces the lower-bound calculation to five candidates, including the unchanged word. Skip all four images when

$$2p-1+768\min_{0\leq d\leq4}\left(2p\,a^{4-d} b^d-T(w)\prod_{i=1}^d r_{(i)}\right)>10^{-8}.$$

This bound uses the same minimum on each group. A tighter alternative evaluates M on all 256 vertices by sharing two orbit sums. Neither bound needs the 256 downstream program evaluations. The inequalities are in real arithmetic. Use the same numerical guard throughout, a separate integer reference for finite examples, explicit decision replay and a conventional fallback in the deployed CPU experiments.

For a word of length n over k operations with smoothing $\epsilon\in(0,1)$ and an arbitrary mixture of permutations of coordinates independent of labels, the same argument gives $a=1-\epsilon+\epsilon/k$, $b=\epsilon/k$. Let the unrelated-image prior be $\rho$. A sufficient lower bound on the signed margin becomes $\rho(2p-1)+(1-\rho)k^n\min g$. The number of scalar candidates after selecting the row leaders and runners-up is n+1. Sorting takes $O(n\log n)$ on top of the $O(nk)$ input scan. This claim concerns a word majority for a specified prior. It is conservative and the condition may become rare at larger n. No general classification or asymptotic speedup is inferred.

## Timing and controls

Use a compiled C99 routine with three variants. The first evaluates all four AXG1 images and the conventional orbit sum. The second applies the five-term test, then falls back to the first when uncertain. The third adds the tighter word bound before falling back. Record all choices, all route frequencies, all disagreements with the full C99 routine, and any disagreement of that baseline with Python for both alphabets and all 20 models. Test separately with synthetic diffuse speech evidence where no skip is expected. Compare on identical inputs and a common compiled implementation. Report nine interleaved timings by regime on seed 211, including access to actual optical features and INT8 decoding, with prepared speech scores. Add timings including all four AXS1 speech decodes on the same batches. All input buffers may already reside in RAM. A skipped image is an avoided call to the classifier, not measured disk traffic. Report the costs of failed tests too. No post hoc claim that the faster variant was selected before development.

The broader context and paper links are in [the acquisition protocol](ACQUISITION_PROTOCOL.md). This is a derived decision test for the discrete, smoothed group-mixture model. General multi-affine interpolation and early exit are established ideas.

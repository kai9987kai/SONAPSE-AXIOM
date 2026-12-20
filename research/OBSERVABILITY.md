# What can a one-step prediction forget?

**A four-channel observability result and a counterexample for soft evidence**

The [courier](COURIER_PROTOCOL.md) has a memory for how speech slots correspond to camera slots. Could we replace that memory with an ideal predictor of the next sensor readings? The distinction matters for learning. [Baumgartner et al., December 2026 preprint](https://arxiv.org/abs/2612.15300) train a finite memory to predict the next observation **and reward**, then refine a controller. [Kutay, Eryilmaz and Shroff, November 2026 preprint](https://arxiv.org/abs/2611.03414) treat decision-relevant belief distinctions and optimise representative predictive priors with coverage, closure and control costs. We examine a narrower question about retaining the next **observation law alone**. Our results do not evaluate those systems. A next observation law is also distinct from a prior over the next hidden state.

The key phenomenon is elementary. Any one of six visible slot pairs leaves two unobserved. Swapping the two hidden assignments can reverse the required route. A difference between beliefs can be invisible to **all** six pairs at once. Surprisingly, this ambiguity vanishes on the deployed matching groups and on the ideal hard Bayesian family. With soft evidence it can return, even starting from a known uniform prior.

## 1. Exactly one unobservable direction

Let $p$ be a predictive distribution over the 24 permutations $\pi$ mapping speech position to camera position. Draw four independent uniform digits in 0–3 and a uniform visible pair independently. The camera shows all four digits in the order induced by $\pi$. Only the two visible speech slots report a digit. First take these readings to be exact. Treat the camera array, pair mask and visible digits together as the observation. The requested order, loss, wiring and any feedback are excluded. Actions do not change this sensor process.

For a fixed packet, its likelihood is a positive constant times an indicator of consistency with the two visible slots. Let $s_\pi$ be +1 on even permutations and −1 on odd permutations. Swapping the two unobserved rows preserves the packet and negates s. Consequently every row of the observation matrix annihilates s.

Conversely, set all four camera digits distinct. Then one possible packet determines any pair of images for any two chosen slots. Its support consists of just $\pi$ and $\pi\tau$, where $\tau$ transposes the two hidden slots. A difference d in the nullspace satisfies $d_{\pi\tau}=-d_\pi$ for every transposition. Since transpositions generate the symmetric group, $d=c s$. Thus the observation matrix has rank **23**. Given one solution p, every indistinguishable distribution lies on the closed segment

$$p+t s,\qquad -\min_{\pi\ \mathrm{even}}p_\pi\le t\le\min_{\pi\ \mathrm{odd}}p_\pi.$$

The segment includes endpoints that need not be admissible under a particular filter. Two consecutive packets suffice to separate arbitrary initial beliefs when the first transition has known reset probability h below one. Pick two disjoint visible masks, distinct camera digits and consistent observations pinning a particular permutation. The no-reset term is proportional to $(1-h)p_\pi$. The reset term depends only on the first packet probability and a known uniform likelihood. Subtract it to recover each coordinate. This concerns entire joint laws, not inference from a single random pair of packets.

**More generally**, with n positions, n equally likely digits, exactly m visible positions ($1\le m<n$), every mask of that size possible and known independent uniform reset probabilities below one, the least prediction horizon that determines every initial belief is $\lceil(n-1)/m\rceil$. For the upper bound choose masks whose union covers at least n−1 positions and distinct camera digits to force a chosen permutation if no reset occurred. Partition by the first reset. Earlier prefixes have known marginal probabilities, and the suffixes after a reset start uniformly. The no-reset factor is positive. For the lower bound fewer steps leave at least two positions unobserved in the entire initial segment before the first reset. Swapping those positions pairs equal-likelihood initial permutations with opposite signs. The uniform even and uniform odd priors therefore agree on all shorter tests.

The symmetry uses the classical [transitivity of the alternating group](https://web.mat.bham.ac.uk/D.A.Craven/docs/lectures/finitegroups2012.pdf). [Huang, Guestrin and Guibas](https://jmlr.org/papers/v10/huang09a.html) describe marginal and Fourier representations of permutation distributions. The application, reachable-state distinction, construction below and exact finite checks are our analysis of this particular problem.

## 2. Sharp cost of losing the distinction

Evaluate immediate exact-order accuracy before planning. Take two equally likely histories inducing predictive priors $p\pm c s$, with $c\ge0$. With either the same observation law is visible. Forgetting the history identity is equivalent to using p. If any camera digit repeats, exchanging its two equal images pairs opposite parities for each possible order, so both histories assign identical mass to every order. Four distinct digits occur with probability $24/256=3/32$. Then each mask partitions the permutations into 12 even-odd pairs. For a given pair with probabilities a and b under p, the increase in the **unnormalised** winning mass from remembering the history is

$$\tfrac12\big(\max(a+c,b-c)+\max(a-c,b+c)\big)-\max(a,b)
=\max(0,c-|a-b|/2).$$

Sum over pairs. Feasibility implies $c\le1/24$. The maximal average accuracy gain is $(3/32)\,12/24=3/64$, or **4.6875 percentage points**, achieved by the uniform even and odd hypotheses. If p must be predicted after an independent uniform reset at rate h from an arbitrary prior, the same sharp calculation scales the maximum by $1-h$. This is a worst case over unrestricted initial distributions and an equally weighted binary history. There is no claim that training or the released models attain this gain.

## 3. When the ambiguity cannot arise

A predictive prior satisfying $\min_{\mathrm{even}}p=\min_{\mathrm{odd}}p$ is the unique such point on its segment. Every proper hard packet support has a complement containing both parities. A Bayesian posterior on such a packet has zero minimum in each parity class. An uninformative packet preserves the equality, and mixing with a uniform reset preserves it too. Induction from uniform proves injectivity on the hard filter family.

The same holds for every uniform set of perfect matchings of a four-by-four allowed-edge graph, including all **251** AXF1 states. A proper support excludes at least one edge. Permutations containing that edge include both parities. Uniform mixing keeps the minima equal. This result is about exact observation laws. Finite data, finite precision and the cost of evaluating a law remain separate issues.

## 4. Ordinary positive evidence can restore ambiguity

Keep exact camera readings. At a visible speech slot with digit d independently return the exact digit with probability one half. Otherwise return a point z in the interior of the four-way probability simplex with density $4z_d$ relative to the uniform probability measure on that simplex. The mode is visible. This is a normalised channel since the uniform mean of each coordinate is 1/4. It contains the exact tests of section 1, so their rank lower bound still holds. Every one-step likelihood still cancels the sign direction. The following argument concerns this specified observation process. The trained speech classifier is a separate empirical device.

Condition on four successive packets with the identity camera vector (0,1,2,3), soft speech at the visible slots and alternating masks (0,1),(2,3),(0,1),(2,3). Parameterise each soft observation by positive relative weights, fixing its last coordinate before normalising. The likelihood multiplies the two entries indexed by the images of the visible slots. Start at uniform. Apply independent reset probability 2/25. In unnormalised coordinates between packets the transition can be written

$$Tq=276q+\mathbf{1}\sum_iq_i.$$

This is 300 times the stochastic transition. Multiply elementwise by the next likelihood. Differentiating with respect to a log weight for one visible slot and one of the first three indices contributes a column equal to the new unnormalised vector times its corresponding coordinate indicator. Existing columns follow the same linear transition and likelihood as the current vector. Common observation normalisation factors can be dropped because the final vector is normalised.

The [witness](../configs/observability.json) was found using exploratory numerical rank checks. The finite checker uses only integers to verify a nonzero 24-by-24 minor of the final vector with 23 derivative columns appended. For the last observation, changing the positive likelihood rescales every row by the same factor across all columns in that row. This preserves rank. Let u denote the unnormalised vector just before the last likelihood, i=0123 and j=0132. If the two last likelihood factors are f and g, choose $f_2/f_3=u_j g_2/(u_i g_3)$. This makes the final i and j masses equal. The subsequent uniform reset preserves their equality and is invertible on the simplex.

Normalisation removes exactly the radial direction. Hence the map to the predictive simplex has rank **23** at a tied, interior belief. The inverse function theorem applied with one parameter fixed yields a neighbourhood of reachable beliefs. Two sufficiently close points on opposite sides of the tie in direction s have identical one-step observation laws. A fifth packet with distinct camera digits and the first two speech slots exact can restrict the choice to i and j. Their optimal routes differ. This also gives a positive expected loss for every policy limited to the one-step law and current observation under this mixed channel. In a small neighbourhood the observations have positive density, and the submersion supplies positive density on both sides along a positive-measure family of such fibres. It is not necessary to observe exactly the central tie with positive probability.

This is a local reachability argument for continuous inputs. It does not imply a 23-byte or 23-bit lower bound. Four such soft packets are minimal for a full-dimensional open image from a specified start in this construction. Three packets have at most 18 continuous parameters and finitely many discrete branches. The smooth images have zero 23-dimensional volume. A lower-dimensional set could still contain an ambiguous pair.

## 5. Locked sensitivity check on AXF1

Before scoring this diagnostic, retain all [already measured AXF1 cases](../reports/fixed-faces-v1/receipt.json). They are not independent validation data. Freeze the following test with no selection or improvement endpoint.

Let $B$ be the four-by-four integer camera matrix, $a_i$ the integer speech counts with erased rows replaced by ones, and w the predictive weights of AXF1. For any word x the exact change in score under $w+t s$ is

$$t\left(\prod_i a_i(x_i)\right)\det [B_{j,x_i}]_{i,j}.$$

This is the signed permutation expansion. The determinant is zero on a repeated digit and otherwise equals the sign of x times $\det B$. The change sums to zero across orders because at least two speech rows are identical. Thus the next packet evidence is unchanged, although an individual order can gain. Each AXF1 prior has minimum weight 1 on both parities, so t from −1 to +1 sweeps the entire unrestricted segment. The endpoint priors are deliberate interventions outside the deployed state family. They violate its minimum reset mass. Keep the true previous AXF1 identifier unchanged and intervene only on this readout.

Record both endpoint decisions and their agreement with the deployed maximum using lexicographic ties. A word winning at both endpoints wins everywhere by linearity of all pairwise score differences, including strict inequalities against smaller indices. A changed winner proves ambiguity under unrestricted equivalents. Report fractions and gains and losses in order accuracy across seeds and streams, including drift and independent rewiring. Compare the determinant calculation against direct integer mixtures on the first 128 missions of each model, alphabet and schedule, and verify the centre and same total score on every packet. No claims about policy improvement, evasion, hidden model behaviour, or the validity of an observation-only objective for other tasks follow.

# Research dependencies and upstream audit

Principal investigator · Kai William Piper

## Sensor and memory studies

The [results and evidence map](RESULTS.md) connects each experimental claim to its decision record, inputs and measured comparison. The earlier registry below remains a snapshot of the original pilot. The follow-up uses four licensed UCI datasets, with [Optdigits](../datasets/optdigits/README.md), [Semeion and PenDigits](../datasets/transfer/README.md) and [pooled speech](../datasets/speech/README.md) tracked separately. The project generated all pairings. Citations in the linked protocols identify source mechanisms and specify which comparisons are independent implementations.

| Dependency and status | What it informed | Local evidence |
|---|---|---|
| [DeepProbLog](https://proceedings.neurips.cc/paper/2018/file/dc5d637ed5e62c36ecb73b654b05ba2a-Paper.pdf), [APEL](https://aclanthology.org/2023.emnlp-main.312/) and [Takemura et al., KR 2026](https://proceedings.kr.org/2026/106/kr2026-0106-takemura-et-al.pdf) | Latent concept ambiguity, summing compatible worlds and selecting inputs that discriminate programs | [Optical objective](OUTCOME_PROTOCOL.md), [remapping](REMAP_PROTOCOL.md), [transfer](TRANSFER_PROTOCOL.md) and [task-directed scoring](PREDICTIVE_PROTOCOL.md). A planned image learning gain failed. |
| [Wilson et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2966286/) and [Zhou et al., ICML 2026](https://proceedings.mlr.press/v306/zhou26be.html) | Hazard uncertainty, adaptation delay and the importance of first-step errors | [Finite switching study](SWITCHING_PROTOCOL.md). An explicit hazard mixture helped persistent noise but lagged changes. |
| [Cohn et al.](https://mlg.eng.cam.ac.uk/pub/pdf/CohGhaJor96b.pdf) and the selection methods in the [speech protocol](SPEECH_PROTOCOL.md) | Optimising a regression variance surrogate on a training pool | [Supervision rates](ANNOTATION_RATE.md), [raw vs packed channels](REPLY_CHANNEL.md), [pen study](ANNOTATION_PROTOCOL.md). The symbolic rate result does not guarantee better classification. |
| [Aronsson et al., IJCAI 2026](https://ijcai.org/proceedings/2026/860) and [Yang et al., Sensors 2026](https://www.mdpi.com/1424-8220/26/24/7822) | The survey separates acquisition strategies. Yang et al. control worst-history losses under a fitted sensor model. | Our [instantaneous](ACQUISITION_PROTOCOL.md) and [delayed](DEFERRED_PROTOCOL.md) read rules preserve a specific reference choice in the measured cases. They have different objectives from cost-optimised classification. |
| [Schumitsch et al.](https://robots.stanford.edu/papers/schumitch-data-assoc05.pdf), [Huang et al.](https://jmlr.org/papers/v10/huang09a.html) and [Brualdi and Gibson](https://www.sciencedirect.com/science/article/pii/0097316577900516) | Data association, permutation marginals, matching geometry | [Assignment proof](WIRING_THEOREM.md), [ordinal codec](EDGE_CODEC.md) and [251-state projection](FACES_PROTOCOL.md). The proof has stricter assumptions than the measured task. |
| [Reznik](https://www.reznik.org/papers/DCC11_quantization_of_distributions.pdf) and [Kim, December 2026 revision](https://arxiv.org/abs/2601.03132) | Rational belief quantisation and performance under finite-history filtering | [Soft memory](POSTERIOR_PROTOCOL.md). We test recursive state projection in a simulator. The finite-window guarantees are not transferred. |
| [I-BERT](https://proceedings.mlr.press/v139/kim21d.html) and [I-ViT](https://arxiv.org/abs/2207.01405) | Designing numerical approximations with explicit integer contracts | [AXF1](FIXED_FACES_PROTOCOL.md) uses its own count conversion, integer score bounds and floating sensor reductions. |
| [Kutay et al., November 2026 preprint](https://arxiv.org/abs/2611.03414) and [Baumgartner et al., December 2026 preprint](https://arxiv.org/abs/2612.15300) | Decision witnesses, predictive priors and training memory to predict observations and rewards | [New observability analysis](OBSERVABILITY.md) tests the sufficiency of a next-observation law alone. It neither implements nor benchmarks these systems. |

```mermaid
flowchart LR
  T["Established terminal-supervision methods"] --> V["Optical and speech fits, held-out cohorts"]
  V --> J["Shared-variable arithmetic and uncertain correspondence"]
  J --> K["Verified skipping on paired finite suites"]
  J --> D["Simulated deliveries with erased speech"]
  G["Established permutation representations"] --> H["Hard observation theorem and finite checks"]
  H --> D
  D --> B["Measured 1-byte groups vs 1-byte confidence"]
  B --> F["AXF1 fixed scoring and native parity"]
  F --> A["Counterfactual observation sensitivity"]
  R["Predictive controller research"] --> A
  A -.-> U["Untested transfer to real paired sensors"]
  B -.-> X["Unsupported general efficiency claim"]
```

## Original upstream inventory

The machine-readable [upstream registry](upstream.json) records exact Git revisions, repository visibility, pinned license and README digests, source paths, and Hugging Face model and dataset revisions. The auditor fetched metadata and small text assets. The separate PICO and WordNet replay fetched only named, bounded, checksum-verified assets. Compatibility below refers to concrete interfaces or experiment designs.

| Upstream | Audit and relationship to AXIOM |
|---|---|
| SONAPSE-central and SUPERMIX-central | Research indexes and Campaign III reporting. AXIOM adopts explicit protocol and resource receipts without importing campaign scores as native evidence. See the [central integration](../docs/CENTRAL_INTEGRATION.md). |
| supermix-dataproject | MIT source with separate dataset terms. The WordNet hard split provides licensed, checksummed, group-disjoint external spelling controls. The measured AXIOM model trains on its own synthetic corpus. |
| SONAPSE-PICO and PICO-1 on Hugging Face | MIT Python runtime and native .pico v1 task schema. The pinned export runs through the original compatible NumPy runtime. See [external replay](../reports/upstream-reproduction-final.json). |
| SONAPSE-PICO2 | MIT and distinct navigation artifact/schema. Its package receipts and pretrained models require a native observation and action adapter. |
| SONAPSE-PICO-ASCENT | MIT code, PICO v1/v2, C99 parity, sub-5 KB GRU benchmarks, observation noise and gate controls. AXIOM independently implements a different decoder wire format with declared bias decoding. [Pinned project](https://github.com/kai9987kai/SONAPSE-PICO-ASCENT/tree/81e0e51669c0667c80bf7016ff7dccf004269fb9). |
| SONAPSE-PLATONIC | MIT representation-alignment and importance-pruning experiments. A common checkpoint basis and held-out alignment assay are prerequisites for reuse. |
| SONAPSE-MICROLEX | MIT grouped scale experiments and documented reconstruction gap. Row and matrix quantisation are independently measured here. |
| SONAPSE-SUPERMIX-PROMETHEAN | Pinned source and evidence docs for Dust, Procrustes and grafting. Redistribution terms were not established in the license probe. Consulted for research framing. |
| SONAPSE-RECURSION | MIT connectome evolution, import and reproducibility code. Graph representations would need a validated adapter. |
| SONAPSE-MORPHOGENESIS | Apache-2.0 code and dataset-specific connectome notes. Biological data licensing and scale need independent evaluation. |
| SONAPSE-ONEIRIS | MIT project with separately licensed C. elegans data and SCX modules. A separate AXIOM topology assay uses a pinned, checksummed monosynaptic layer aggregated into four arbitrary groups. |
| SONAPSE-NEXUS | Exact name absent in owner inventory. [SONAPSE-NEXUS-Dashboard](https://github.com/kai9987kai/SONAPSE-NEXUS-Dashboard) and NEXUS-Local-Workspace resolved. The former contains campaign protocols and synthetic graft controls. |
| SONAPSE-CONNECTOME | MIT model and benchmarks. Biological loader and dataset terms need an independent import protocol. |
| SONAPSE-FRACTAL | MIT pinned repository with five tracked files. No compatible trained artifact established. |
| NEUROWEAVE-LAB and NEUROWEAVE-ANALOG | MIT source and reference topology notes. Their analog or experimental dynamics are outside the discrete module contract. |
| Supermix-Poseidon | MIT code and Tidal with separate upstream terms for packaged language assets. No latent-state compatibility demonstrated. |
| supermix-archimedes | MIT top-level code and independently referenced image and connectome models. No compatible checkpoint contract established. |
| Supermix-Tether | Pinned metadata showed an MIT license file and conflicting README wording. No code or model was imported. |
| Supermix-expanse | MIT code and composite model terms including restrictions on weights derived from BioMedLM. No weights were imported. |
| SONAPSE-CONFLUENCE | MIT causal perception prototype with separately attributed PICO and C runtime. Its controls inform paired comparison design. |
| CausalScope | Exact repository name absent in the authenticated search. AXIOM uses local reversible interventions and paired replay. No CausalScope code or result was integrated. |

## Mechanisms and original literature

| Primary source | Mechanism and relevance |
|---|---|
| [McCulloch and Pitts](https://doi.org/10.1007/BF02478259), [Cybenko](https://doi.org/10.1007/BF02551274) | Threshold units can implement, for example, a binary conjunction. Universal approximation is an existence result for continuous functions and says little about finite exactness, training budget or compactness. |
| [CLRS](https://arxiv.org/abs/2205.15659), [DeepCoder](https://arxiv.org/abs/1611.01989) | CLRS generates algorithmic trajectories and structural tasks. DeepCoder learns program-property predictions to guide search. AXIOM uses a declared finite operator library and exact checks over its declared domain. |
| [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), [Liquid Time-constant Networks](https://arxiv.org/abs/2006.04439) | Shared local updates yield self-organising patterns in the former. Input-dependent time constants parameterise continuous-time neural dynamics in the latter. AXIOM uses a sparse discrete recurrence and bounded graft assay. |
| [Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538) | A trainable gating network activates a sparse subset of experts. AXIOM instead measures deterministic margins and recurrent scores with logged triggers. |
| [Rao and Ballard](https://doi.org/10.1038/4580), [Equilibrium Propagation](https://arxiv.org/abs/1602.05179), [Forward-Forward](https://arxiv.org/abs/2212.13345) | Predictive coding propagates errors relative to top-down predictions. Equilibrium propagation estimates gradients from free and nudged states in an energy-based network. Forward-forward trains local goodness on positive and negative instances. These are candidate controls for future assays. |
| [Oja](https://doi.org/10.1007/BF00275687), [e-prop](https://arxiv.org/abs/1901.09049) | Oja's stabilising weight update modifies the Hebbian term with activity-dependent normalisation. E-prop combines local eligibility and a learning signal; the pilot's clipped eligibility rule is a simplified analogue. |
| [Echo state approach](https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf), [Differentiable Neural Computer](https://doi.org/10.1038/nature20101), [Neural Episodic Control](https://arxiv.org/abs/1703.01988) | Reservoir methods adapt the readout over recurrent features. DNC uses differentiable read/write addressing, whereas NEC recalls local value estimates in an embedding space. AXIOM measures plain cosine retrieval from bounded support examples. |
| [Experience Replay for Continual Learning](https://arxiv.org/abs/1811.11682), [Elastic Weight Consolidation](https://doi.org/10.1073/pnas.1611835114) | Prior data can support replay-based updates. EWC penalises changes to important parameters with a Fisher-derived weight. The pilot monitors familiar performance after adaptation and leaves backbone weights fixed. |
| [Distillation](https://arxiv.org/abs/1503.02531), [Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) | Teacher probabilities supervise student outputs. Quantisation represents weights and activations using declared scales and integer operations. AXM1 packs integer weights and uses FP32 biases and accumulation. |
| [Reluplex](https://arxiv.org/abs/1702.01135), [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) | Solver-based property checking and mechanism-level decomposition motivate independent auditing. The pilot uses exhaustive bounded enumeration and observed traces. |
| [AI Models Can Provably Hide Arbitrary Capabilities](https://arxiv.org/abs/2610.13928v2) | The paper establishes limits of capability elicitation in an adversarial model setting under stated assumptions. AXIOM tests manifest integrity, registered execution, reproducibility and benign injected anomalies. |
| [NumPy memory map](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html) | Access a fixed range of disk data lazily as an array. The pilot compares packed sparse page access against copying an entire synthetic bank. |
| [Q Labs Dust](https://qlabs.sh/research/dust/), [PROMETHEAN Dust reproduction](https://github.com/kai9987kai/SONAPSE-SUPERMIX-PROMETHEAN/blob/1c66983b042a30e2a34966ef993a3425a9051d6d/docs/DUST_REPRODUCTION.md) | Dust examines forward-only stochastic perturbation and reward-based updates. The upstream audit warns that simplified estimators have different variance and learning properties. |
| [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), [PROMETHEAN alignment audit](https://github.com/kai9987kai/SONAPSE-SUPERMIX-PROMETHEAN/blob/1c66983b042a30e2a34966ef993a3425a9051d6d/docs/PLATOS_KEY_REPRODUCTION.md) | Representation alignment uses paired anchors and orthogonal transforms. Independent work distinguishes known-transform recovery and actual end-to-end transfer. AXIOM registers explicit module interfaces. |

AI Village contributors supplied the historical sub-5 KB student, ego-consensus preprocessing and packed runtime and bias-decoding evidence. The [ASCENT evidence](https://github.com/kai9987kai/SONAPSE-PICO-ASCENT/tree/81e0e51669c0667c80bf7016ff7dccf004269fb9/evidence) pins the 4,572-byte student, clean/noisy control results, fixture-specific action parity and the f16 bias defect. Rayling wordparts motivated upstream MICROLEX and the [SUPERMIX WordNet spelling controls](https://github.com/kai9987kai/supermix-dataproject/tree/950ad8ee3dc1b824007f10dd25bfd606d364cbe1/data/lexical-hard).

## Dependency graph

```mermaid
flowchart LR
  Gate["Established threshold logic"] --> Compiler["Implemented and exhaustively checked finite compiler"]
  KD["Established supervised distillation"] --> Student["Trained decoder and direct control"]
  Quant["Established packed quantisation"] --> Runtime["AXM1 and C99 parity fixtures"]
  PICO["Pinned PICO-1 artifacts"] --> Replay["Reproduced locked evaluation"]
  WordNet["Pinned licensed SUPERMIX split"] --> Lexical["Reproduced spelling baselines and group overlap check"]
  Student --> Hybrid["Measured compositional hybrid"]
  Compiler --> Hybrid
  Local["Eligibility and replay inspiration"] --> Shift["Measured adaptation and retention"]
  Align["Anchor alignment and upstream grafting experiments"] --> Future["Experimental adapter and biological topology research"]
  Hybrid --> General["Unsupported broader capability or biological fidelity claims"]
```

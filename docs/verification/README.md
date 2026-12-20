# SONAPSE-AXIOM · verification records

These checks are separated from the model-building experiments. They do not add independent samples to the published results. For commands and dependency versions see the [reproduction guide](../../REPRODUCTION_GUIDE.md). Use `python -m docs.verification.suite` at the project root to start.

| Evidence | Check and limits |
|---|---|
| [Preservation](preservation.json) | All original 537 report files and 6 exports matched the original Git blobs. No tracked file disappeared. The schema, source, readmes and workbench did evolve. |
| [Offline check](offline-checks.json) | Four core and four supplemental checks on the working tree with no native executables requested. |
| [Archive preflight](archived-preflight.json) | The four core preflight checks passed in an extracted Git archive of `5c7aef204c42c1c2b933448c4c68be3582b89542`. All 153 unit tests also passed from that extraction in 51.55 seconds. |
| [Source resolution](source-resolution.json) | 569 source references match the indexed files, 19 match earlier Git versions and one matches the recovered pre-commit server. The [supplement](historical-sources.zip) stores nine distinct snapshots as plain text, named by digest. [Offline checker](check_history.py) |
| [Model examples](model-examples.json) | All 13 directories passed the individual asset audit. All 12 follow-up model cards' Python examples ran from an extracted checkout. Output digests describe this environment. |
| [Fresh C99 builds](rebuilt-commands.json) | The verifier extracted only models, source and sample inputs from the three Windows ZIPs. Commands built in a temporary directory matched 100 packaged decisions per architecture. Ten binaries matched the original file hashes. Two stripped optical commands were smaller. |
| [Compact glyph](GLYPH.md) | Across two alphabets, two architectures and two search modes, the smaller builds matched the original output streams and 24,576 NumPy actions. Full scores are compared by digest in `parity.json` in the [compact ZIP](SONAPSE-AXIOM-glyph-compact-windows.zip). |
| [Decision supplement](ACTION_CODES.md) | [Independent arithmetic](action-code-result.json), [approximation examples](action-value-result.json), [offline explorer](decision-lab.html) and [browser checks](action-ui-result.json). The exact forecast is a freely supplied input to this analysis. |
| [Five supplemental checks](supplement-checks.json) | Both arithmetic checks, compact archive reconstruction and samples on both platforms, extended glyph comparison and historical resolution. |

The research index is frozen at its original creation. These later notes, test programs, compact archive, historical recovery and their records live outside the index. The source archive and release inventory cover the combined distribution. No archived historical source is loaded at runtime. Independent external reproduction remains open.

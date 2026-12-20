# SONAPSE-AXIOM · Combined CPU release

[Download the kit from Hugging Face](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Motion/resolve/af3394a82a11d0cb2b79bc74cd45cc8e311f3376/SONAPSE-AXIOM-CPU-kit.zip?download=true) · [Identical GitHub copy](SONAPSE-AXIOM-CPU-kit.zip) · [First prediction](START.md) · [All files on Hugging Face](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Motion/tree/af3394a82a11d0cb2b79bc74cd45cc8e311f3376) · [Licences](LICENSE)

The kit contains the original 15 specialist packages, eight separate runtime archives and seven offline HTML viewers. The Windows commands are unsigned. Check the digest before use. The Python recognition ZIP runs with Python 3.10+ and NumPy. The [complete source and research archive](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Motion/resolve/af3394a82a11d0cb2b79bc74cd45cc8e311f3376/source/SONAPSE-AXIOM-85dc163f4cb1.zip?download=true) includes the experimental checkpoints, C99 source and [research runtime files](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Motion/blob/af3394a82a11d0cb2b79bc74cd45cc8e311f3376/source/runtime-index.json).

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [CPU kit](SONAPSE-AXIOM-CPU-kit.zip) | 1,785,249 | `831bb70e645fd91f2382644807a7e2397c9212762e46b2c0a9c9dfe548fdb495` |
| [Kit contents](kit-index.json) | 12,056 | `37a3007d050b2e59fd3c0ea0b5d84a6b22e34ad74d83af5dc63498ea15d65531` |
| [Hub release index](release-index.json) | 16,418 | `15667e584cd3ec175b7f76c7af1d59054d440c42fe6174e0e0b38d5262aa0dfe` |
| [Windows motion](../exports/SONAPSE-AXIOM-motion-windows.zip) | 243,491 | `3a7e7e949fc361f5dd36da3bdef79a0aad8fd79bed6c52ef83f7367591df853f` |
| Research snapshot | 90,429,449 | `b4430fee6a75504fe72c726911cd1b39cc235065141d68afdbe0ba6d1e6d1d64` |

## What was verified

[GitHub revision 85dc163](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/85dc163f4cb1f24a2747cece0e2d432d653a9e35) is the source for this release. It reached main by fast-forward, preserving all 611 existing paths and adding 990. The publication records, links and kit in this directory follow the source revision so they can identify both public downloads. The downloadable archive preserves the research tree at that revision. The three earlier Hub repositories retain their own revisions and cards. No model was retrained for this packaging step.

| Evidence | Scope |
| --- | --- |
| [History comparison](evidence/ancestry.json) | 161 commits, 24 existing files edited and no files removed through the research revision |
| [Clean archive](evidence/clean-ui.json) | 204 tests passed, zero skipped, seven workbenches, CPU smoke training and replays. All 1,601 tracked files stayed unchanged. |
| [Navigation](evidence/navigation.json) | 12 checks, including provenance, recounts, packaging, both Windows builds and JavaScript samples |
| [Public downloads](evidence/public-downloads.json) | 102 authored files, 97,404,957 bytes. All lengths and SHA-256 hashes matched. Each of the 1,601 source members matched the public GitHub archive. The Hub manages its own `.gitattributes`. |
| [Downloaded runtime checks](evidence/public-runtimes.json) | Ten commands across eight bundles. The motion checks exercised 600 example routes and 41,954 actions per build. The NANO x64 archive replayed 160 tasks with zero action mismatches. |
| [Offline browser results](evidence/public-viewers.json) | Seven downloaded HTML files. Includes 600 motion traces and 2,048 routes on each of three trip pages, with overlapping examples. |

The results cover the listed tests on one Windows computer. They cannot rule out regressions on untested inputs or other hardware. The research accuracy figures and the unsuccessful hypotheses remain in the [scientific report](../SCIENTIFIC_REPORT.md) and [negative results](../NEGATIVE_RESULTS.md).

## Repeat the checks

Run from the repository root. These commands only inspect local files. The second command checks the ZIP, including its exact member names, against the pinned kit index. The tests also rebuild the kit in a fresh directory and exercise failures for changed, missing and additional files. The compressed digest can vary across zlib versions, so the rebuild test compares all unpacked files.

```powershell
Get-FileHash distribution/SONAPSE-AXIOM-CPU-kit.zip -Algorithm SHA256
python distribution/verify_release.py distribution/SONAPSE-AXIOM-CPU-kit.zip --index-sha256 37a3007d050b2e59fd3c0ea0b5d84a6b22e34ad74d83af5dc63498ea15d65531
python distribution/test_release.py -v
python distribution/build_kit.py build/my-kit
```

To repeat the public verification, use a **new** directory. This performs anonymous HTTPS downloads of about 98 MB at the pinned revision, checks the full index and compares every uncompressed source file. No Hub client, access token or model execution is needed. The index covers all authored files except itself. The separate index digest above pins it.

```powershell
python distribution/check_public.py build/motion-public --record build/my-downloads.json
```

After checking provenance, run the samples from the downloaded kit. The default exercises both NumPy models. For native execution add `--arch x64`, `--arch arm64` or `--arch both`. Use `both` only on Windows ARM64 with x64 support. The NANO x64 library is skipped in ARM64-only mode. The viewer checks use the project test dependencies and an installed browser.

```powershell
python distribution/check_runtimes.py build/motion-public/SONAPSE-AXIOM-CPU-kit.zip
python distribution/check_runtimes.py build/motion-public/SONAPSE-AXIOM-CPU-kit.zip --arch both --record build/my-runtimes.json
python distribution/check_viewers.py build/motion-public --browser "C:\Program Files\Google\Chrome\Application\chrome.exe" --record build/my-views.json
```

For the complete research and browser checks see the [reproduction guide](../REPRODUCTION_GUIDE.md). The [published model checker](../docs/verification/published_models.py) remains available for the earlier Lab and EXG1 packages.

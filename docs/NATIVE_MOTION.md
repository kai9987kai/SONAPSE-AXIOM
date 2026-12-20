# SONAPSE-AXIOM · From sensor packet to action

Kai William Piper · Windows x64 and ARM64 · Offline

Two C99 commands connect the existing 4,996-byte EXG1 specialist to an optional navigation simulator. The first predicts an ordered sequence of four stops from pooled speech and digit-image features. The second plans the route. It has eight explicit policies. The simulator controls a single moving gate on a deterministic grid. The files in this bundle are examples from known tests. The trained recognisers use two four-digit alphabets, 0–3 and 6–9.

[Download the ZIP](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/codex/outcome-learning/exports/SONAPSE-AXIOM-motion-windows.zip) · [SHA-256 and sizes](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/exports/motion-release.json) · [Validation plan](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/ROUTE_VALIDATION.md) · [EXG1 models](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/tree/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899)

## See a decision

Check the ZIP against the digest in the trusted release record. Extract it into an empty folder. Open **route.html** in a modern browser. The file needs neither a server nor an internet connection. Choose a policy to inspect its path or select **Check all examples**. This last action uses an independent JavaScript planner to reconstruct the actions and metrics for all 600 example paths from the recorded orders and board files. The neural outputs are recorded separately. **Save case** stores two text lines. Paste them into the board and route boxes to review a standalone prediction. An imported route carries no target label.

On trip 49 the model predicted **1021**, encoded as 73. The original planner timed out at 108 ticks. The packed bank switched at tick 20 and arrived at 58, six moves arrived at 60 and always waiting arrived at 48. Advance to trip 110 for a longer loop. Trip 23 is a different failure. The model predicted **1110** when the request was **1210**. A completed route for that order earns no delivery credit.

## Run the models without Python

Both commands are unsigned. Use the matching processor version after checking provenance. From the extracted directory in PowerShell, use the following commands for x64. For ARM64 change the first line to `$suffix = '-arm64'`. This demo sends a saved feature packet through both programs. The supplied state 30 is the recorded byte after trip 48, before trip 49.

```powershell
$suffix = ''
$gate = ".\bin\axiom-gate$suffix.exe"
$route = ".\bin\axiom-route$suffix.exe"
$model = ".\models\AXIOM-GATE-0123"
Get-Content samples/trip-49.txt | & $gate "$model\model.axf" "$model\rank.exg" 30 | & $route all samples/trip-49.axn
```

Trip 110 starts from byte 155 and trip 23 from 231. Replace the packet, state and board together. For a fresh sequential stream, use the first 32 packets in order. The gate defaults to byte 154. The 6–9 command uses a different pair of files and a separate stream. No seed, board or true order is passed to the sensor model.

```powershell
Get-Content samples/0123.txt | & $gate "$model\model.axf" "$model\rank.exg" | & $route bank samples/0123.axn
$model = ".\models\AXIOM-GATE-6789"
Get-Content samples/6789.txt | & $gate "$model\model.axf" "$model\rank.exg" | & $route six samples/6789.axn
Get-Content samples/assigned.txt | & $route all samples/assigned.axn assigned
```

The last line bypasses the model and accepts an explicit order per map. The selected missions are 320, 18, 1,090, 9,044, 6,485, 14,447, 22,165 and 32,768 from [Contact lab](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/CONTACT_RESULTS.md). These diagnostic cases and the three highlighted neural cases were selected for illustration. Trip 23 also appears in the first 32. The examples are unsuitable for estimating accuracy.

## Interchange

The earlier [EXG1 contract](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/50807a114a11ca0fe04c8253f9509f21556dd557/docs/GATE.md) is unchanged and reproduced in `GATE.md` in the ZIP. `axiom-route POLICY boards.axn [assigned]` expects one eight-integer EXG1 line per board on standard input. With `assigned`, provide one decimal order in 0–255 per line. An order is four base-four digits, most significant first, including leading zeros. Add six to each decoded position for 6–9. Only the first integer drives the planner. The parser checks ranges and basic EXG1 consistency, without authenticating the sender. Board and prediction files must have the same number of lines in the same order. Pairing by position is the caller’s responsibility. A malformed or empty stream returns status 2. Discard all output on failure, since valid earlier records can already have been emitted.

```text
AXN1 side factor start depot station0 station1 station2 station3 column top bottom phase walls
```

Use one ASCII line per board with spaces between fields and no trailing spaces. The emitted format uses LF. The reader also accepts CRLF. Maximum input length is 639 bytes per line excluding the terminator. Side is 5–20, factor is 1–50 and the tick deadline is their product. Sites are distinct free cell numbers `y × side + x` from the top left, starting at zero. The four stations and the depot must be reachable from the start with the gate omitted. The gate is in a fixed zero-based column from row top to row bottom inclusive, on a free vertical segment with top < bottom. Phase is the zero-based starting index in the cycle from top to bottom and back, omitting repeated endpoints. The walls field has exactly side² binary digits in row-major order with 1 for a wall.

The simulator validates the board using full geometry and provides local observations at each tick. The controller sees adjacent walls and the adjacent gate. It retains known walls and receives the successive targets. The clock and the hidden geometry are for the simulator only. Each episode starts with empty motion memory.

The output has one ASCII line for the chosen policy, or eight lines per map in the order below for `all`.

```text
policy order returned ticks moves cargo walls trigger searches senses actions
```

`returned` requires four pickups and depot arrival by the inclusive deadline. The request label is absent from the route input, so a return alone cannot establish delivery. `walls` counts distinct learned walls. `trigger` is a one-based switch tick or zero. `searches` counts path searches, excluding prevalidation. `senses` counts ticks when the gate was adjacent. Tape symbols are S, E, N, W, dot for wait and P for pickup. The simulator forbids entry into the gate’s current cell. The gate may move onto a waiting agent without terminating the trip.

| Policy | Decision rule |
|---|---|
| `local` | Plan around an adjacent gate and replan every tick. |
| `six` | After six alternating moves along the same edge with no map reset, use the wait rule. The sixth movement counts. |
| `wait` | Plan around remembered walls and wait when the preferred next step is blocked. |
| `first` | Switch on the third occurrence of the first blocked-step label. |
| `streak` | Switch on three equal consecutive contact observations. |
| `count` | Switch at 6 × side + 1 contacts. |
| `hybrid` | Track the first label until a mismatch, then count all contacts. |
| `bank` | Switch on the first third occurrence of any label. |

Six moves uses six alternating movements, which include five changes of direction. Contacts are counted before acting, while six moves updates after acting. A pickup or new wall clears an untriggered contact history. The switch persists to the end of the trip. See [the proof and assumptions](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/CONTACT_PROOF.md). No real-world safety guarantee is provided.

## Verification and rebuilding

The optional verifier uses Python 3.10+ and its standard library. Run it on the unmodified extracted tree. Files added to the tree change the inventory. Use its optional `--manifest-sha256` with the external manifest digest. The local manifest alone does not identify an authentic release. Inspection alone does not execute either native command.

```powershell
python verify.py
python verify.py --execute x64
python verify.py --rebuild x64 --cc gcc
```

Use `arm64` for a native ARM64 check. Use `both` on Windows ARM64 with x64 support. Rebuilding runs newly compiled commands on the same examples. It does not run bundled executables. The Windows build used GCC 15.2.0 for x64 and Zig’s Clang via the Python ziglang package for ARM64. The optional POSIX source recipe `python verify.py --rebuild host --cc cc` needs the system math library and OpenSSL development headers. It has not been tested on this Windows host. The standalone motion command itself only needs a C99 compiler and the three motion sources. Use `cc -std=c99 -Os src/route_cli.c -o axiom-route` with `contact.c` and `loop.c` beside it.

The gate uses 4,976 model bytes, a 20-byte sidecar and one byte of persistent state per stream. The packed bank uses 3–12 bytes of logical state in addition to the existing map and planner. The native routine reserves the 12-byte maximum. These counts exclude programs, generated tables, operating-system libraries, parsing, example data, temporary storage and the rest of the working set. The distribution manifest accounts for all bundled files separately.

## Attribution

Kai William Piper · SONAPSE-AXIOM. Code under MIT. Models and adapted sensor examples under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The UCI Machine Learning Repository sources are [Spoken Arabic Digit](https://doi.org/10.24432/C52C9Q) by M. Bedda and N. Hammami and [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak. Changes include selection, deduplication, pooling, synthetic matching and occlusion, model training and compression. The boards and routes are synthetic. No endorsement by data providers is implied.

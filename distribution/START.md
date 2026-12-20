# SONAPSE-AXIOM · CPU kit

Kai William Piper (kai9987kai) · SONAPSE, SUPERMIX and PICO

The kit combines 15 existing specialist packages, eight separate runtime ZIPs and seven browser files. It preserves the published model files and adds a single download for the complete set. The [source and research archive](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/85dc163f4cb1f24a2747cece0e2d432d653a9e35) contains the experiments, training artifacts and C99 source. See [component licences and dataset attribution](LICENSE).

## First run

1. Verify the outer archive against the [release record](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/main/distribution) before opening it. Extract the kit to an empty directory.
2. For a recorded example, open `viewers/SONAPSE-AXIOM-trip-49.html`. Compare the original path against the memory and waiting policies. Open `viewers/SONAPSE-AXIOM-deliveries.html` for the full historical counts. The browser replays motion from recorded predictions.
3. For live inference with Python 3.10+ and NumPy, run these commands from the extracted kit. Leave the nested Python ZIP intact.

```powershell
python -I verify_release.py
python -I releases/SONAPSE-AXIOM-gate-numpy.zip verify
python -I releases/SONAPSE-AXIOM-gate-numpy.zip demo 0123
python -I releases/SONAPSE-AXIOM-gate-numpy.zip demo 6789
```

## From two sensors to a path on Windows

The executables are unsigned. Check their provenance before use. Extract `releases/SONAPSE-AXIOM-motion-windows.zip` into its own empty directory. Open PowerShell there. Set `$suffix` to `'-arm64'` for native ARM64 or `''` for x64.

```powershell
$suffix = ''
$model = ".\models\AXIOM-GATE-0123"
Get-Content samples/trip-49.txt |
    & ".\bin\axiom-gate$suffix.exe" "$model\model.axf" "$model\rank.exg" 30 |
    & ".\bin\axiom-route$suffix.exe" all samples/trip-49.axn
```

The expected stop order is 1021. The original planner times out at 108 ticks. The packed counter bank arrives at 58 and waiting arrives at 48. The initial byte 30 comes from trip 48. See the [motion guide](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/85dc163f4cb1f24a2747cece0e2d432d653a9e35/docs/NATIVE_MOTION.md) for streams, fresh resets, explicit orders and the optional verifier.

## Find a model

Every directory under `models` contains its own card and required inference files. Keep model files together. Most families have separate specialists for 0–3 and 6–9. The folder `AXIOM-GLYPH` denotes 0–3. NANO uses a synthetic symbol task. File sizes in `kit-index.json` count the inference assets separately from the cards, runtimes, examples, viewers and setup.

| Filename after SONAPSE-AXIOM- | Contents |
| --- | --- |
| `motion-windows.zip` | EXG1 recognition and eight grid policies, samples and viewer |
| `gate-numpy.zip` | Both EXG1 specialists and portable Python inference |
| `gate-windows.zip` | Standalone stateful EXG1 inference |
| `faces-windows.zip` | Two fixed sequence decoders |
| `courier-windows.zip` | Two courier decoders |
| `lab-windows.zip` | Optical, pen, pooled spoken-digit and joint sensor experiments |
| `glyph-compact-windows.zip` | Compact optical inference |
| `nano-windows-x64.zip` | Original NANO pilot, x64 libraries and supplementary ARM64 decoder |

Use separate output directories for the ZIPs. The local verifiers apply to the files within their respective packages. The combined verifier checks indexed bytes offline without running models. A trusted external digest is required to establish which version you have.

All studies are bounded research experiments. Inputs are specific feature arrays, the missions are simulated, and the included examples were selected for inspection. No claim of general speech recognition or physical navigation follows from these results.

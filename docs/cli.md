# Command-line translator

```sh
spirv-as --target-env vulkan1.1 tests/data/compute/ids.spvasm -o build/ids.spv
build/spirv2air_cli build/ids.spv build/ids.metallib --buffer 0:0:0
build/spirv2air_cli --version
```

The first two arguments are an input SPIR-V file and an output metallib file. Pass the validated SPIR-V binary directly. The output entry point is always `main`.

| Option | Meaning |
| --- | --- |
| `--entry-point NAME` | Select the SPIR-V entry point by name |
| `--execution-model vertex\|tess-eval\|fragment\|compute` | Select a SPIR-V stage, including when names match across stages |
| `--buffer SET:BINDING:INDEX` | Direct buffer binding to a Metal slot. Fixed uniform and storage buffer arrays use consecutive slots starting at INDEX. |
| `--texture SET:BINDING:INDEX` | Direct texture binding to a Metal texture index, including texture-backed fragment input attachments (repeat per resource) |
| `--sampler SET:BINDING:INDEX` | Direct graphics sampler binding to Metal sampler index |
| `--direct-graphics` | Select direct resource bindings and location-based varying names for vertex and fragment shaders |
| `--direct-bindings` | Select direct fragment resource bindings with the default graphics varying names |
| `--push-constant INDEX` | Metal buffer index for a push constant block in compute or direct-binding graphics |
| `--function-constant-set SET` | Map that descriptor set's uint4 uniforms to Metal function constants ([binding contract](bindings.md#function-constants)) |
| `--storage-buffer SET:BINDING:OFFSET` | Graphics storage buffer whose address is at that argument-buffer offset (repeatable) |
| `--platform macos\|ios\|ios-simulator` | Target platform ([platforms](air.md#platforms)) |
| `--min-os MAJOR[.MINOR]` | Minimum OS version of the target |
| `--no-jump-thread` | Disable dispatch-loop jump threading |
| `--inline-functions` / `--no-inline-functions` | Inline SPIR-V helpers (default) or keep reachable helpers and calls in AIR |
| `--half-packing-rounding rne\|rtz` | Select nearest-even (default) or toward-zero `PackHalf2x16` conversion |

Graphics shaders default to the [argument-buffer layout](bindings.md). Use `--direct-graphics` for vertex and fragment shaders targeting macOS 10.15, iOS 12.0 or iOS Simulator 13.0. For iOS devices, `--platform ios` defaults to iOS 18.0. Pass `--min-os 12.0` to select the minimum supported deployment target.

For a shader that uses `OpArrayLength`, the CLI prints the lowest free Metal buffer slot allocated for
the size table. Bind 64-bit byte ranges indexed by the queried storage buffer slots, including each queried
descriptor array element. Each range starts at its bound buffer offset.

Exit codes: 0 success, 1 translation rejected, 2 argument or I/O error.

## Batch mode

`spirv2air_cli --manifest INPUT.txt OUTPUT_DIR` translates many modules at once.

- Each manifest row is `<source-key> <stage> <variant> <SPIR-V path>`, with whitespace-separated fields.
- Output files are named `<key>.<stage>.<variant>.metallib`, where `<key>` is the source key's basename up to its first dot. Output names must be unique.
- Batch mode uses the default graphics options. It accepts `--inline-functions`, `--no-inline-functions`, `--function-constant-set`, `--storage-buffer` and `--half-packing-rounding` after `--manifest INPUT.txt OUTPUT_DIR`.
- It reports translation totals and diagnostics, and returns 1 if any module fails.
- The older form `spirv2air_cli INPUT.txt OUTPUT_DIR` is still accepted for `.txt` manifests.

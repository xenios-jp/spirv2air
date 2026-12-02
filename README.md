# spirv2air

spirv2air compiles a subset of SPIR-V straight to Apple AIR and writes a loadable metallib. It is BSD-3-Clause C++17, needs no LLVM, and runs no shader compiler at runtime. It includes its own LLVM bitcode writer (`airbc`), metallib container writer (`mtlb`), and compute-kernel builder (`airkit`).

It started as the shader backend for the xenia emulator's Metal renderer. The default graphics layout follows that integration; `spirv2air::Options` configures it. It is not a general Vulkan implementation.

## Why

Metal accepts shaders in two forms: Metal Shading Language source, which the driver compiles at runtime, or a metallib that already holds AIR, the LLVM-based intermediate representation Metal's GPU compilers consume.

Most translation layers take the source route. MoltenVK converts SPIR-V to MSL with SPIRV-Cross and compiles it with `newLibraryWithSource:`. Mesa's KosmicKrisp converts NIR to MSL and compiles it through the Metal 4 compiler (`MTL4LibraryDescriptor.source`). Either way, every new shader is printed as MSL and then parsed, type-checked and lowered to AIR again at runtime before the GPU backend sees it.

The other route is DXIL to AIR through Apple's Metal Shader Converter. That converter is a closed-source binary library, so a project using it must ship Apple's library and cannot change or debug how it lowers code.

spirv2air takes the AIR route without the closed dependency:
- It lowers SPIR-V straight to AIR bitcode, writes the metallib container itself, and loads it with `newLibraryWithData:`.
- There is no MSL source step, no LLVM, and no Apple converter library at build or run time.
- Output is deterministic, so it can be cached by content.

The driver still compiles AIR to GPU machine code at pipeline creation. spirv2air removes the source-to-AIR stage, not that final step.

## Targets

| Platform | Lowest deployment target | AIR | Default deployment target |
| --- | --- | --- | --- |
| macOS | 10.15 | 2.2 | 14.0 |
| iOS | 12.0 | 2.1 | 18.0 |
| iOS Simulator | 13.0 | 2.2 | 18.0 |

AIR 2.1 and 2.2 graphics require direct bindings and use the legacy instruction and texture ABI. A higher minimum OS selects a newer AIR version (for example macOS 26 or iOS 26 gives AIR 2.8); see [Platforms](docs/air.md#platforms). Select a target with `Options::platform` and `minOsMajor`/`minOsMinor`, or with the CLI flags `--platform` and `--min-os`.

The GPU tests run on Apple-silicon Macs. iOS output has run on an iPhone through xenia. Building requires the macOS SDK; output is little-endian only.

## Build and test

You need the Xcode command-line tools, CMake 3.20+, Ninja, SPIRV-Headers, and SPIRV-Tools (the optimizer library and `spirv-as` for test fixtures). CMake does not download dependencies.

The translator requires SPIRV-Headers with `spv::OpFmaKHR` and `spv::CapabilityFMAKHR`. The test assembler must support `SPV_KHR_fma`. SPIRV-Headers and SPIRV-Tools from the matching `vulkan-sdk-1.4.357.0` tags are verified. To select specific installations, pass `-DSPIRV2AIR_SPIRV_HEADERS_DIR=/path/to/SPIRV-Headers/include` and `-DSPIRV_AS=/path/to/spirv-as` when configuring.

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build -L CPU --output-on-failure
ctest --test-dir build -L GPU --output-on-failure -j 1   # needs a Metal device
```

| CMake option | Default | Effect |
| --- | --- | --- |
| `SPIRV2AIR_SPIRV_HEADERS_DIR` | searched | SPIRV-Headers include directory |
| `SPIRV2AIR_BUILD_TRANSLATOR` | `ON` | `OFF` builds only `airbc`, `mtlb` and `airkit`, without SPIRV-Headers or SPIRV-Tools |
| `SPIRV2AIR_ENABLE_DIAGNOSTICS` | `ON` | Enable optional IR dumps and stage timing |
| `SPIRV2AIR_BUILD_CLI` | top level | Build `spirv2air_cli` |
| `SPIRV2AIR_BUILD_TESTS` | top level | Build the tests (also gated by `BUILD_TESTING`) |
| `SPIRV2AIR_BUILD_GPU_TESTS` | `ON` | Build the tests that need a Metal device |
| `SPIRV2AIR_ENABLE_VERIFY` | `OFF` | IR verifiers in optimized builds (always on in Debug) |

CPU tests cover translation, configurable bindings, rejection diagnostics, determinism, the CLI, and container round trips. GPU tests compare results against hand-written MSL on the device.

With the Xcode Metal toolchain installed, `ctest --test-dir build -L OfflineMetal --output-on-failure` runs GPU comparisons against offline-compiled metallibs targeting macOS 10.15 and 14.0. These cases compare exact readbacks for workgroup control flow, aggregate buffer stores, signed and unsigned storage textures, and rendering with sampling, texel fetch, interpolation, and discard.

## Usage

### C++ API

```cpp
#include <spirv2air.h>

// words holds the validated SPIR-V as emitted by the shader compiler.
spirv2air::Options options;
options.bindings = {{0, 0, 0, 0}};  // set, binding, Metal buffer index, Metal texture index
// For a multi-entry module, select one entry point.
// options.entryPoint = "main";
// options.executionModel = spirv2air::ExecutionModel::GLCompute;
// options.platform = spirv2air::Platform::IOS;  // Defaults to iOS 18.0.
// options.minOsMajor = 12;  // Select the iOS device minimum.
auto result = spirv2air::translate(words.data(), words.size(), options);
if (!result.ok()) {
  // result.error names the rejected construct.
} else {
  // result.metallib holds the library; load it with -[MTLDevice newLibraryWithData:error:].
}
```

- Pass validated SPIR-V directly to `translate` without rewriting it first. Use `spirv-val` to check input before conversion.
- A call selects one entry point and exports it as `main`. If the name is shared by multiple stages, specify the execution model too. The translator expands decoration groups and resolves specialization defaults. Helpers are inlined by default. Set `Options::inlineFunctions = false` to emit reachable helpers as internal AIR functions with direct calls. See [function calls](docs/spirv-op-coverage.md#function-calls) for supported signatures.
- To bake a variant, update the module before calling `translate`. For example, `spirv-opt --set-spec-const-default-value "5:-0.0" shader.spv -o specialized.spv` sets the value of floating-point `SpecId` 5. C++ callers can pass a map from `SpecId` to literal strings to SPIRV-Tools' `CreateSetSpecConstantDefaultValuePass`. For a compute shader, `Result::workgroupSize` reports the resolved dispatch dimensions.
- Set `Options::useMetalFunctionConstants` to specialize one metallib with Metal. The translator can emit Metal function constants for eligible `bool`, `i32`, `u32`, and `f32` specialization constants. Constants needed for layout, workgroup dimensions, or other compile-time operands keep their SPIR-V defaults.
- `Result::functionConstants` lists the emitted `SpecId` values and their types. The type selects the active member of each `defaultValue` union. Supply the default value or a native override such as `float value = -0.0f` in `MTLFunctionConstantValues` using the corresponding Metal type and `SpecId` index.
- **Cache keys** must include the input module, every translation option, and `spirv2air::kVersion`.
- **Graphics shaders** use the layout in [the binding contract](docs/bindings.md): resource and sampler heaps, a top-level argument buffer, texture index records, and the xenia-derived defaults (`vertexIndexRelativeToBase`, `positionInfToNan`) that can be turned off.

### CMake

| Use | How |
| --- | --- |
| Source dependency | `add_subdirectory(path/to/spirv2air)` and link `spirv2air::spirv2air`. Tests, the CLI and installation rules are off when embedded. |
| AIR libraries only | Also set `SPIRV2AIR_BUILD_TRANSLATOR=OFF` and link `spirv2air::airkit` (or `airbc`, `mtlb`). |
| Installed package | `cmake --install build --prefix PREFIX`, then `find_package(spirv2air 1.0 CONFIG REQUIRED)`. |
| Direct include | `include(path/to/spirv2air/cmake/spirv2air.cmake)` defines the library targets only. It may be included more than once. |

Build C++ callers with the headers shipped with the linked library. Recompile callers when the public type layouts change.

`translate` takes explicit Metal slot mappings keyed by SPIR-V descriptor set and binding. Set the buffer, texture and sampler indices used by the shader, including both indices for a combined image sampler. A fixed, one-dimensional array of uniform buffers, storage buffers, sampled textures, samplers, or combined image samplers uses consecutive direct slots beginning at each assigned index. Uniform-buffer and sampled-resource arrays can select an element per invocation. A separate sampled texture array is emitted as one Metal array argument covering the declared slot range. Bind a compatible texture at every slot the shader accesses. Read-only storage image arrays use consecutive texture slots, and their length may be set by SPIR-V specialization constants. The translator emits AIR and packages it in a metallib. The caller loads the library and creates Metal pipelines.

The translator finds the `SPIRV-Tools-opt` CMake package by default. Source consumers may set `SPIRV2AIR_SPIRV_TOOLS_TARGET` to an existing optimizer target. Set `SPIRV2AIR_INSTALL=ON` in a parent project to enable installation when its SPIRV-Tools dependency is available to installed consumers.

### Command line

```sh
spirv-as --target-env vulkan1.1 tests/data/compute/ids.spvasm -o build/ids.spv
build/spirv2air_cli build/ids.spv build/ids.metallib --buffer 0:0:0
```

All flags and the batch manifest format are in [docs/cli.md](docs/cli.md).

## Supported SPIR-V

Supported entry-point execution models:
- `Vertex`;
- `Fragment`;
- `TessellationEvaluation`, for triangle and quad domains, emitted as a Metal post-tessellation vertex function;
- `GLCompute`, with `LocalSize`, `LocalSizeId`, or the `WorkgroupSize` built-in constant.

Supported capabilities: `Shader`, `DenormFlushToZero`, `DerivativeControl`, `DemoteToHelperInvocation`, `ImageQuery`, `Tessellation`, `SampleRateShading`, `InterpolationFunction`, `GroupNonUniform`, `GroupNonUniformVote`, `ClipDistance`, `CullDistance` and `FloatControls2` (strict `FPFastMathMode None` only; other masks and `FPFastMathDefault` are rejected). A supported capability does not mean every operation it allows is implemented.

**Types:** booleans, 32-bit integers and floats, vectors, floating-point matrices, arrays and structs. Buffer layout follows explicit member offsets, array strides and row- or column-major matrix strides, including scalar-aligned 32-bit layouts. `RelaxedPrecision` keeps 32-bit arithmetic.

**Compute:**
- direct vertex and fragment ClipDistance support, using native Metal clipping and perspective-interpolated fragment inputs;
- 16-bit floating-point and integer scalar/vector values, explicit 16-bit buffer and matrix layout, stage I/O, and native half math and conversions;
- storage and uniform buffers, fixed one-dimensional arrays of storage buffer descriptors with dynamic indices, push constants, and aggregate buffer copies and stores respecting declared offsets and matrix strides;
- private and workgroup variables, invocation and workgroup IDs;
- logical storage buffer and workgroup pointers with pointer access chains, selection, phi nodes, equality and element differences;
- workgroup and subgroup control barriers;
- relaxed 32-bit integer atomics, including load, store, increment/decrement and compare-exchange;
- texel fetches from 2D textures: multisampled, integer and float; explicit mip-level sampling from float and integer textures;
- storage images (1D, 2D, 2D array, 3D, cube and cube array), with reads, writes and size queries. For SPIR-V images with format `Unknown`, the caller supplies a compatible Metal pixel format. Integer image operands may specify the extension matching the declared signedness. Direct-binding graphics stages use the same storage-image lowering.
- read and query non-arrayed 2D multisampled storage images. Bind a readable multisampled Metal texture. Writes require a different Metal representation and are unsupported.
- directly bound uniform and typed storage texel buffers, using `OpImageFetch`, `OpImageRead` and `OpImageWrite`. Bind a packed 2D texture with 4096 texels per row. These images cannot report their logical length.

**Graphics:**
- direct vertex/fragment bindings with `GraphicsBindingMode::Direct` (CLI `--direct-graphics`); use `--buffer`, `--texture` and `--sampler` to assign slots;
- Location/Component stage interfaces, with packed vertex attributes and fragment color outputs;
- push constants with explicit SPIR-V member offsets and strides; use `--push-constant INDEX` to assign the constant buffer slot;
- comparison sampling and size/mip queries on directly bound 2D, 2D-array, cube and cube-array depth textures, and texel fetch on directly bound 2D and 2D-array depth textures;
- float and integer color gathers and depth-comparison gathers on 2D, cube and their array views, with individual or four-tap offsets on 2D;
- projective sampling on non-arrayed 1D, 2D and 3D float and integer textures, including 2D depth comparisons. Bind a nearest-neighbor sampler for integer textures;
- directly bound 2D texel fetch with a constant offset, and multisample reads and queries on non-arrayed 2D textures;
- direct-binding vertex outputs and fragment inputs and outputs accept structs, interface blocks, arrays and matrices of 32-bit numeric values. Location decorations determine the flattened Metal interface, fragment members retain their interpolation qualifiers, and output initializers are preserved;
- float, 32-bit int and uint scalar and vector varyings by location (integer fragment inputs must be `Flat`, as Vulkan requires), `Flat` float varyings (flat values come from the first vertex of a triangle, as in Vulkan's default);
- depth and sample-mask outputs; sample ID and sample-mask inputs;
- center-sampled `BaryCoordNoPerspKHR` fragment inputs (float3 linear primitive barycentrics); perspective and non-center barycentric inputs are rejected;
- centroid, sample, perspective and no-perspective interpolation; `InterpolateAtCentroid`, `InterpolateAtSample` and `InterpolateAtOffset` (pull-model interpolation, [air.md](docs/air.md#pull-model-interpolation));
- discard and demote-to-helper; derivatives;
- `OpGroupNonUniformAny` at Subgroup scope, as MSL's `simd_any` (checked in pixel shaders);
- bindless float texture sampling of 2D, 2D-array, 3D, cube and cube-array textures, with `Bias`, `Lod` and `Grad` operands;
- up to eight combined clip and cull distances. Cull distances are approximated with a steep clip distance; see the comment in `translate.cpp`;
- storage buffers at configured argument-buffer offsets, supporting loads and 32-bit integer atomics;
- uint4 uniforms mapped to Metal function constants.

**Math:**
- `GLSL.std.450`:
  - rounding: `Floor`, `Ceil`, `Trunc`, `Round`, `RoundEven`, `Fract`;
  - float: `FAbs`, `FSign`, `Sqrt`, `InverseSqrt`, `Exp`, `Exp2`, `Log`, `Log2`, `Pow`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Atan2`, `Sinh`, `Cosh`, `Tanh`, `Asinh`, `Acosh`, `Atanh`, `Radians`, `Degrees`, `Fma`, `Ldexp`, `Modf`, `ModfStruct`, `Frexp`, `FrexpStruct`;
  - interpolation: `FMix`, `Step`, `SmoothStep`;
  - geometric: `Length`, `Distance`, `Cross` (3-component), `Normalize`, `FaceForward`, `Reflect`, `Refract`;
  - square matrices of order 2 through 4: `Determinant`, `MatrixInverse`;
  - min, max and clamp: `FMin`, `FMax`, `FClamp`, `NMin`, `NMax`, `NClamp`, `SMin`, `SMax`, `SClamp`, `UMin`, `UMax`, `UClamp`;
  - integer: `SAbs`, `SSign`, `FindILsb`, `FindSMsb`, `FindUMsb`;
  - packing: `PackHalf2x16`, `UnpackHalf2x16`, and Pack/Unpack `Snorm4x8`, `Unorm4x8`, `Snorm2x16`, `Unorm2x16`.
- `Fract` is `x - floor(x)`.
- The new trigonometric, interpolation and geometric operations follow Apple's compiler for the same MSL functions. `Step` follows the SPIR-V wording (0 if `x < edge`, otherwise 1, so a NaN operand gives 1; MSL `step` gives 0), `FMix` is MSL `mix`, and in compute `Length`/`Normalize` keep MSL's overflow and underflow rescaling.
- Explicit `FPFastMathMode None` preserves signed zero in compute multiplication. Legacy `NoContraction` compute products retain the SPIRV-Cross compatibility lowering.
- `PackHalf2x16` defaults to nearest even, overflows to infinity, and keeps NaN. `Options::halfPackingRounding = HalfPackingRounding::TowardZero` selects explicit truncation instead: finite overflow saturates at the largest finite half, while infinities, signed zeros and half subnormals are preserved. The policy does not affect other float operations and belongs in cache keys.
- Zero-count bitfield extract gives 0; zero-count insert keeps the base.
- Graphics math uses Metal's fast (`air.fast_*`) intrinsics. Denormals are flushed.

[docs/spirv-op-coverage.md](docs/spirv-op-coverage.md) has the per-family coverage table and the full list of implemented opcodes.

## Not supported

Anything outside the subset above is rejected with a diagnostic. Some unrelated module-level records may be ignored. Translate only validated SPIR-V, and check a new family of shaders on the GPU.

| Area | Not supported | Why |
| --- | --- | --- |
| Execution models | Tessellation control, mesh/task, ray tracing | Not implemented yet |
| Execution models | Geometry; isoline tessellation | Metal has no geometry or isoline stage; these would need emulation |
| Types | 8-, 16- and 64-bit numeric types | Not implemented yet |
| Constants | Specialization expressions that cannot be folded by SPIRV-Tools | Rejected with a translation diagnostic |
| Math | `GLSL.std.450` operations not listed above: `IMix`, `PackDouble2x32`, `UnpackDouble2x32`; other extended instruction sets | Not implemented yet |
| Varyings | Composite vertex attributes and pull-model interpolation of composite inputs; 8-, 16- and 64-bit varyings | Not implemented yet |
| Resources | Runtime-sized and multidimensional descriptor arrays | Not implemented yet |
| Images | Formatless and multisampled storage images; storage image atomics; graphics `OpImageFetch` outside direct texel buffers and non-arrayed 2D textures; implicit LOD in compute | Not implemented yet |
| Sampling | Sparse sampling; `MinLod` operand | Not implemented yet |
| Atomics and memory | Non-relaxed memory order; standalone memory barriers on older targets | Require Metal 3.2 |
| Subgroups | Subgroup arithmetic and ballot instructions; votes other than `OpGroupNonUniformAny` | Not implemented yet |

## Libraries and documentation

- **Headers:**
  - `src/airkit/airkit.h`: compute kernel arguments (buffers, textures with float, half, int or uint texels, samplers, builtins), AIR intrinsic helpers, and library packing.
  - `src/airbc/airbc.h`: the IR and bitcode writer.
  - `src/metallib/metallib.h`: container sizing and writing.
- **Docs:**
  - [AIR notes](docs/air.md) and [container notes](docs/metallib.md) describe this implementation's output.
  - [The binding contract](docs/bindings.md) describes the graphics layout.
  - [CLI](docs/cli.md) covers the command-line tool.
- [CONTRIBUTING.md](CONTRIBUTING.md) covers the test policy, the verifier build and the debugging switches.
- Licence: [LICENSE](LICENSE).

### Mixed depth sampling

With direct bindings, comparison instructions select the depth texture ABI
for the descriptor they reference, even when the SPIR-V depth operand is
unknown. Regular sample and gather instructions can use the same depth
view with a regular sampler. Supply a comparison sampler for the Dref
instructions.

### Direct descriptor aliases

Compatible variables at the same descriptor set and binding share the mapped
Metal argument. Buffer views keep their own SPIR-V member layouts while
sharing the underlying bytes. A combined image sampler can be declared as
separate image and sampler variables at that binding. Compatible aliases use
the same resource class, descriptor count, and texture representation.

### Input attachments

With direct graphics bindings, map each `SubpassData` descriptor to a Metal
texture slot. Bind a 2D view of the selected layer of the stored input
attachment, with the same pixel coordinates and sample count. The shader reads
the current pixel and, for multisampled views, the sample specified in SPIR-V.
Use a separate render pass to consume the stored input.

### Ordered framebuffer attachment feedback

`GraphicsBindings::framebufferFetchMask` explicitly maps `InputAttachmentIndex N`
onto Metal color attachment N (bits 0–7). With the default mask of zero, the argument-buffer ABI rejects
input attachments. This is a host integration contract, not a general Vulkan
subpass implementation: the caller must bind the corresponding color attachment,
check raster-order-group support, and disable fixed-function blending when the
shader performs blending. Include the mask in shader cache keys.

The fragment-only subset accepts non-arrayed, non-depth, float `SubpassData`
images with unknown format and `Sampled=2`. `OpImageRead` must return float4 and
use constant zero int2 coordinates. Multisampled reads must directly use the
current `SampleId`; arbitrary sample reads and additional image operands are
rejected. Every attachment requires a matching float4 color output. Both sides
use raster order group zero, preserving feedback between overlapping primitives
within a draw. No texture heap or descriptor entry is consumed for an attachment.

A single-sampled `SubpassData` image may be read for a multisampled attachment. Metal
returns the current sample's color, and runs only the code that depends on the read
per sample; reading `SampleId` instead runs the whole function per sample (3.7-4.2x
on 4x MSAA layers of a heavy shader, measured on an M5 Pro). Use the multisampled
form only when the shader needs `SampleId` anyway.

`feedback_gpu` checks 100 overlapping primitives in one draw followed by 20 in a
second draw at 1×/2×/4× MSAA. A second case seeds distinct per-sample values and
uses `SampleId` only for the attachment read. These tests establish ordered
feedback, not a guest render-target encoding or blend implementation.

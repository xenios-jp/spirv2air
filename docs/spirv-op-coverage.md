# Shader operation coverage

Coverage audit for the 32-bit Shader profile on the macOS 14 / AIR 2.6 / Metal 3.1 target. Scalar and vector
operands are supported unless a row says otherwise.
This is an audit of common operations, not a claim that every SPIR-V capability or execution model is implemented. Unsupported instructions return a translation error.

| Family | Operations | Status |
| --- | --- | --- |
| Signed division | `OpSDiv`, `OpSRem`, `OpSMod` | Supported, including guarded zero divisors and signed overflow |
| Unsigned division | `OpUDiv`, `OpUMod` | Supported; zero divisors are guarded |
| Floating remainder | `OpFRem`, `OpFMod` | Supports binary16 and binary32. `OpFRem` uses truncating AIR fmod. `OpFMod` uses the SPIR-V floor formula. |
| Dynamic vectors | `OpVectorExtractDynamic`, `OpVectorInsertDynamic` | Supported, with a defined out-of-range choice |
| Replicated composites | `OpConstantCompositeReplicateEXT`, `OpCompositeConstructReplicateEXT` | Repeats one value across the elements of a vector, fixed-length array, or homogeneous struct. |
| Extended integers | `OpIAddCarry`, `OpISubBorrow`, `OpUMulExtended`, `OpSMulExtended` | Supported for both structure members and every vector lane; native AIR signed/unsigned high products |
| Bit operations | `OpBitReverse`, `OpBitCount`, shifts, bitfield insert/extract | Supported, including zero-count extract/insert. Bitfield and bit-scan intrinsics are verified against the macOS 10.15 and iOS 12.0 offline compiler. |
| Intel integer operations | `SPV_INTEL_shader_integer_functions2` | Supports 32-bit scalars and vectors. Count, absolute difference, saturating arithmetic and averages use AIR intrinsics available at both minimum targets. |
| Classification | `OpIsInf`; `OpIsNan` | Supported |
| Compiler hints | `OpAssumeTrueKHR`, `OpExpectKHR` | The assumption is ignored and the expected-value hint returns the original input. |
| Floating-point execution modes | `SignedZeroInfNanPreserve`, `FPFastMathDefault` | Accepts binary16 and binary32 modes and keeps arithmetic strict without optional contraction. |
| Selection/copy | Vector/scalar `OpSelect`, `OpCopyObject`; `OpCopyLogical` | Supported |
| Memory access operands | `OpLoad`, `OpStore`, `OpCopyMemory` | Accepts `None`, `Aligned`, and `Nontemporal`. Keeps existing type and layout alignment and preserves `Volatile` on buffer accesses. Rejects unsupported memory operands, including availability and visibility. |
| Typed memory copy | `OpCopyMemory` | Copies matching fixed-size values through function-local or buffer pointers, reading the full value before storing. |
| Variable pointers | `OpPtrAccessChain`, `OpPtrEqual`, `OpPtrNotEqual`, `OpPtrDiff` | Direct-bound storage buffers and workgroup memory support pointer selection, phi nodes, and pointer values in function-local storage. Storage-buffer pointer arithmetic uses the declared element stride. |
| Resource value copies | `OpCopyObject` | Preserves image and sampled-image metadata for fetches, queries, and sampling, and carries SampleId through copies for framebuffer fetch. |
| Quantization | `OpQuantizeToF16` | Supported: half rounding, then half subnormals flush to signed zero |
| Integer GLSL | `SAbs`, `SSign`, `UClamp`; signed/unsigned min/max and `SClamp` | Supported |
| Float GLSL | `FSign`, `Exp`, `Log`, `Pow` | Supported |
| Matrix value operations | `OpMatrixTimesVector`, `OpVectorTimesMatrix`, `OpMatrixTimesScalar`, `OpMatrixTimesMatrix`, `OpOuterProduct`, `OpTranspose`; GLSL.std.450 `Determinant` and `MatrixInverse` | Matrices use column vectors. Determinant and inverse accept square matrices of order two through four. |
| Half-precision conversions | `OpFConvert`, `OpConvertSToF`, `OpConvertUToF`, `OpConvertFToS`, `OpConvertFToU` | Supports scalar and vector binary16 conversions. Conversions to binary16 use round-to-nearest-even. Conversions to 32-bit integers use the matching AIR conversion. |
| Half-precision math | GLSL.std.450 intrinsic-backed rounding, trigonometry, and exponential functions | Uses half AIR intrinsics in ordinary mode. Explicit floating-point modes widen these calls to precise FP32 AIR and round the results back to FP16. |
| FP32-only GLSL lowerings | `FSign`, `Modf`, `ModfStruct`, `Frexp`, `FrexpStruct`, `Ldexp`, `Radians`, `Degrees`, `FMix`, `Step`, `SmoothStep`, `Length`, `Distance`, `Cross`, `Normalize`, `FaceForward`, `Reflect`, `Refract` | Rejects binary16 inputs with a translation diagnostic. |
| Fused multiply-add | `OpFmaKHR`, GLSL.std.450 `Fma` | Uses the AIR fused intrinsic for 16-bit and 32-bit scalars and vector components. |
| Fragment termination | `OpKill`, `OpTerminateInvocation` | Both end the invocation using Metal fragment discard. |
| Fragment derivative width | `OpFwidth` | Uses native AIR for 32-bit scalar and vector operands. |
| Fragment derivative controls | `OpDPdxFine`, `OpDPdyFine`, `OpDPdxCoarse`, `OpDPdyCoarse`, `OpFwidthFine`, `OpFwidthCoarse` | Uses quad operations for 32-bit operands. |
| Stencil export | `FragStencilRefEXT` fragment output | The render pipeline provides a stencil attachment. |
| Dual-source output | Fragment `Index` decorations | Color outputs at location zero use indices zero and one. The caller sets the blend state. |
| Vertex rasterization outputs | `Position`, `PointSize`, `ClipDistance` | Position and point size can be standalone or members of the per-vertex block. Point size starts at one. Standalone clip distances feed the rasterizer. |
| Normalized packing | Pack/Unpack Snorm/Unorm 4x8 and 2x16 | All eight, using AIR's pack/unpack intrinsics |
| Half packing | `PackHalf2x16`, `UnpackHalf2x16` | Supported; IEEE binary16 conversion |
| Decomposition | `Modf`, `ModfStruct`, `Frexp`, `FrexpStruct` | Supported, including signed zero and subnormal handling |
| Exponents/scans | `Ldexp`, `FindILsb`, `FindSMsb`, `FindUMsb` | Supported |
| Image queries | `OpImageQuerySize`, `OpImageQuerySizeLod`, `OpImageQueryLevels`, `OpImageQuerySamples` | Supported for the image types below |
| Depth comparison | `OpImageSampleDrefImplicitLod`, `OpImageSampleDrefExplicitLod` | Direct 2D and cube depth bindings, with or without array layers; explicit `Lod` and 2D `ConstOffset` supported. Explicit gradients use native comparison on iOS and macOS Metal 2.3 or later. Earlier macOS targets support zero gradients via explicit level zero |
| Mixed depth sampling | Ordinary sampling and gather with Dref operations | The direct descriptor uses a single depth texture argument. Regular samples and 2D texel fetches expand the depth to `(D, 0, 0, 1)`. |
| Integer sampling | `OpImageSample*Lod`, `OpImageGather` | Direct sampled textures with signed or unsigned 32-bit components. Bind a compatible integer pixel format and a nearest-neighbor sampler. |
| Projective sampling | `OpImageSampleProj*Lod` | Non-arrayed 1D, 2D and 3D float or integer textures; depth comparison on 2D |
| Texture gather | `OpImageGather`, `OpImageDrefGather` | Float or integer 2D and cube textures, including array views; 2D supports `ConstOffset`, `Offset` and `ConstOffsets` |
| Texture-backed input attachments | `OpImageRead` with `SubpassData` | Direct fragment bindings read the stored input at the current pixel. Bind a 2D texture view with the original sample count. Multisampled reads use the shader's explicit sample index. |
| Texel fetch | `OpImageFetch` | Direct 1D, 2D, 2D array and 3D textures, including non-arrayed multisampled 2D. Supports `ConstOffset`. Metal 1D fetches allow an omitted LOD or a constant LOD of zero. |
| Texel buffers | `OpImageFetch`, `OpImageRead`, `OpImageWrite` | Direct `Buffer` images use 2D Metal textures with 4096 texels per row. Constant offsets apply to the linear index before coordinate conversion. Storage texel buffers require a declared format. Packed textures cannot report their logical length. |
| Image extraction/LOD | `OpImage`; `OpImageQueryLod` | LOD queries on 2D, 2D-array, 3D, cube and cube-array sampled images |
| Atomic RMW | Add/sub, and/or/xor, signed/unsigned min/max, exchange | 32-bit relaxed operations with checked memory scopes. The minimum-target tests cover storage-buffer atomics and threadgroup addition. Relaxed exchange also supports fragment storage buffers. |
| Additional atomics | Load/store, integer increment/decrement, strong compare/exchange | Supported on device buffers and compute Workgroup memory; relaxed ordering |
| Control barriers | Workgroup/subgroup execution, uniform/workgroup/cross-workgroup/image memory flags | Supported in compute, including combined flags |
| Subgroup vote | `OpGroupNonUniformAny`, `OpGroupNonUniformAll`, `OpSubgroupAnyKHR`, `OpSubgroupAllKHR`, `OpSubgroupAllEqualKHR` | Boolean votes over active lanes using AIR SIMD-group intrinsics. |
| Subgroup election and ballot | `OpGroupNonUniformElect`, `OpGroupNonUniformBallot` | Elects the first active lane and returns ballot masks as four 32-bit words. |
| Subgroup inputs | `SubgroupSize`, `SubgroupLocalInvocationId`, `SubgroupId` | Compute supports all three. Fragment shaders support subgroup size and local invocation ID. |
| Sample position | `SamplePosition` | Runs the fragment once per sample and uses the sample location for `FragCoord.xy`. |
| Compute workgroup size | `WorkgroupSize`, `LocalSizeId` | Resolves constants for the compute function. `WorkgroupSize` takes precedence over execution modes. |
| Integer subgroup arithmetic | `OpGroupNonUniformIAdd`, `OpGroupNonUniformIMul` | Reduce, inclusive scan, and exclusive scan on 32-bit integer scalars and vectors. Requires Metal 2.2 on macOS and Metal 2.3 on iOS. |
| Floating-point subgroup arithmetic | `OpGroupNonUniformFAdd`, `OpGroupNonUniformFMul` | Reduce, inclusive scan, and exclusive scan on binary16 and binary32 scalars and vectors. Requires Metal 2.2 on macOS and Metal 2.3 on iOS. |
| Workgroup booleans | Scalars, vectors, arrays, and structures | Uses addressable 16-bit lanes in threadgroup memory and boolean values in SSA. |
| Buffer layout | Uniform and storage aggregates | Loads and stores laid-out arrays, structures, and row-major and column-major matrices. Scalar and vector accesses use the declared component width for alignment and preserve unused padding. Volatile buffer loads and stores retain that flag on each lowered access. |
| Runtime array length | `OpArrayLength` | Direct-bound storage blocks with a 32-bit result. The translator allocates a free slot for the byte-range table and reports it in `Result::bufferSizeBuffer`. Each entry is indexed by the queried buffer slot and starts at its bound buffer offset. |
| Memory barriers | `OpMemoryBarrier`, non-relaxed atomic ordering | Compute shaders with only invocation-local storage can discard GLSL450 memory fences while retaining control barriers. An acquire-release fence for WorkgroupMemory alone can merge into an immediately following workgroup control barrier with matching semantics, even if the fence declares Device scope. A single-invocation workgroup can also discard an entry-block fence after a workgroup control barrier when preceding stores are local and the shader performs no atomic, coherent, or volatile access. |
| Vulkan memory model | Compute with invocation-private storage | Accepts the logical model without shared storage or resources. An adjacent workgroup control barrier can absorb a matching WorkgroupMemory fence. |
| Storage image access | `OpImageRead`, `OpImageWrite` | Direct 1D, 2D, 2D array, 3D, cube and cube-array storage textures. A cube-array coordinate uses a flat face index, split into a Metal face and array layer. For `Unknown` image formats the caller binds a compatible Metal pixel format. Non-arrayed 2D multisampled storage images support sample reads and queries through the read-only Metal multisample texture ABI. Views with the same image type at one descriptor binding share the same Metal texture argument and access mode. |
| Other image operations | Sparse images, query format/order, other dimensions | Outside the image profile; rejected |
| Other atomic widths/forms | 64-bit/float/flag atomics, Kernel-only weak compare/exchange | Outside the Shader/32-bit capability profile; rejected |
| Trig, interpolation and geometric GLSL | `Round`, `Tan`, `Asin`, `Acos`, `Atan`, `Atan2`, `Sinh`, `Cosh`, `Tanh`, `Asinh`, `Acosh`, `Atanh`, `Radians`, `Degrees`, `FMix`, `Step`, `SmoothStep`, `Length`, `Distance`, `Cross`, `Normalize`, `FaceForward`, `Reflect`, `Refract` | Supported; checked bit for bit against MSL in compute (fast math off) and, with a small tolerance for `Refract`, in fragment |
| Pull-model interpolation | `InterpolateAtCentroid`, `InterpolateAtSample`, `InterpolateAtOffset` on a location input or one of its components | Supported in fragment shaders; checked bit for bit against MSL interpolants and against known positions on 2X and 4X targets ([air.md](air.md#pull-model-interpolation)) |
| Other GLSL math | `IMix`, `PackDouble2x32`, `UnpackDouble2x32` | Not implemented |
| Draw parameters | `BaseVertex`, `BaseInstance`, `InstanceIndex` | Vertex shaders read native Metal draw arguments. `VertexIndex` keeps the caller's selected convention. |
| Device index | Scalar 32-bit `BuiltIn DeviceIndex` input | Emits zero for single-device execution. |
| View index | Scalar 32-bit `BuiltIn ViewIndex` graphics input | Single-view pipelines emit zero. |
| Direct vertex positions | Vertex entry points without a write to `BuiltIn Position` | Translation reports a missing position. |
| HLSL counter association | `OpDecorateId CounterBuffer` | The counter uses its own SPIR-V descriptor and ordinary buffer instructions. Its association does not change the binding layout. |
| Module structure | Multiple entry points, helper functions, decoration groups and specialization defaults | Normalized internally for the selected entry point. The runtime descriptor capability is accepted when the module declares no runtime array types. |
| Narrow types | 8-bit and 16-bit SPIR-V integers | Core arithmetic, conversions, control flow and buffer members follow the declared integer width and byte alignment. Individual intrinsics can impose stricter width limits. |
| Broader type profile | 64-bit SPIR-V types and other execution models/capabilities | Outside this compiler's profile |

Direct sampled images support 1D, 2D, 3D and cube shapes. The relevant instruction restricts element types
and dimensionality. Native Metal 1D textures have a single mip level. 1D float sampling uses the base
level with implicit LOD, bias, explicit LOD or gradients, and supports an optional constant offset. Array size
queries return the logical layer count, counting each six-face cube as one layer. Direct depth bindings expose
size and mip-level queries. Fragment shaders may use implicit derivatives for depth comparisons. 2D and 2D-array depth views also support texel fetch. Query format/order and weak
compare/exchange are Kernel-profile operations, not gaps in Shader support.

Integer addition/subtraction/multiplication and negation carry no LLVM overflow flags: signed overflow wraps.
Shift counts are masked with 31. Integer division guards its operands before emitting the divide, including
`INT_MIN/-1`; selecting a fallback after an invalid LLVM divide would be insufficient. Zero divisors produce an
all-ones quotient (unsigned `UINT_MAX`, signed `-1`) and the dividend as the remainder/modulus. `INT_MIN/-1` produces
`INT_MIN` and remainder/modulus zero. These deterministic choices apply where SPIR-V leaves the result undefined.
Out-of-range dynamic extraction returns zero; insertion leaves the vector unchanged. Invalid indices never reach
LLVM's extract/insert instructions. `SAbs(INT_MIN)` wraps to `INT_MIN`. `FSign(NaN)` returns positive zero.
`Frexp` returns the original zero/NaN/infinity with exponent zero for those special inputs. `Modf` preserves the
input sign on a zero fraction, including infinite inputs. Normalized packing maps NaN to zero; rounding follows the native AIR builtin.

`coverage_intrinsics.metal` is our own MSL source for reproducing AIR names/signatures. Compile with
`xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=14.0 -fno-fast-math -S -emit-llvm`.
The minimum OS flag matters: current SDKs otherwise emit newer atomic intrinsic signatures. Metal 3.1 rejects `atomic_thread_fence`; Metal 3.2 exposes a sequentially consistent fence, so adding
standalone barriers or stronger atomics requires an explicit newer-target design. A control barrier is not a safe
replacement for a memory-only barrier, which may occur in divergent code.

Validation is performed in an explicit `CMAKE_BUILD_TYPE=Debug` build (no NDEBUG), so both IR structure and dominance verifiers run. New/expanded GPU fixtures are `integer` (SPIR-V 1.5,
for logical copy), `float_math`, `packing`, `atomic_extra`, and `fetch`. They validate with spirv-val, translate with
the internal debug verifier, and their emitted AIR passes Apple's LLVM verifier. The CPU references in
`compute_gpu.mm` cover wrapping/overflow, zero divisors, masked shifts, dynamic indexing, both extended-result
members, scalarized vector lanes, NaN/infinity/signed zero/subnormals, normalized and half packing, decomposition,
atomic old/new values, and texture dimensions/levels/samples. Exp/log/pow and unpacked normalized values use a
small floating-point tolerance; exact operations use bit comparisons, accepting any NaN payload. Arithmetic
references also accept the CPU-computed flush-to-zero alternative advertised by AIR; bitwise Frexp and Modf
fraction handling preserve subnormals exactly. Pow comparisons cover its defined GLSL domain.

## Execution and type profile

Execution models are Vertex, Fragment, TessellationEvaluation (triangle/quad post-tessellation vertex functions), and GLCompute. Each translation selects one entry point. Internal helper functions may also be emitted for strong compare/exchange. Shader scalar data include booleans, 8/16/32-bit integers, and 16/32-bit floats, with vectors, arrays, runtime buffer arrays and structs. Individual instructions and resource types can impose narrower limits. Compute resources use explicit Options bindings; graphics resources use the argument-buffer layout in docs/bindings.md.

Accepted capabilities are Shader, DenormFlushToZero, DrawParameters, DerivativeControl, DemoteToHelperInvocation, ImageQuery, Tessellation, SampleRateShading, InterpolationFunction, GroupNonUniform, GroupNonUniformVote, ClipDistance and CullDistance, and FragmentShaderPixelInterlockEXT with a raster-ordered buffer configured ([bindings.md](bindings.md)).
Direct bindings can lower ordered, pixel-rate fragment interlock when the entry point reduces to a single block after inlining and constant-branch elimination. Each storage buffer accessed inside the region must be used exclusively inside it. This lowering requires a Metal GPU with raster order groups. Acceptance of a capability does not implement every associated operation. Extended instructions are GLSL.std.450 only. The integer/logical-copy fixture uses SPIR-V 1.5; the remaining new fixtures use 1.3.

Unused cooperative matrix code and physical storage buffer declarations can be removed before translation.
Entry points with remaining cooperative matrix or physical pointer types are unsupported.

Direct graphics bindings use Metal's default flat interpolation for integer fragment inputs with no interpolation decoration.

In a straight-line GLSL450 compute entry point, a volatile storage image may be read once when the result directly feeds
the only storage buffer write. This preserves the read through its data dependency. Multiple reads, unused reads, and
paths with other memory accesses or synchronization require a separate lowering.

## Complete implemented instruction inventory

This inventory covers body-lowering cases in this compiler, subject to the type, operand, stage, image, scope and ordering restrictions above. Module declarations, annotations and execution modes are decoded separately. Every instruction not listed is outside the implemented body profile.

136 core instructions:

`OpAccessChain`, `OpAll`, `OpAny`, `OpArrayLength`, `OpAtomicAnd`, `OpAtomicCompareExchange`, `OpAtomicExchange`, `OpAtomicIAdd`, `OpAtomicIDecrement`, `OpAtomicIIncrement`, `OpAtomicISub`, `OpAtomicLoad`, `OpAtomicOr`, `OpAtomicSMax`, `OpAtomicSMin`, `OpAtomicStore`, `OpAtomicUMax`, `OpAtomicUMin`, `OpAtomicXor`, `OpBitCount`, `OpBitFieldInsert`, `OpBitFieldSExtract`, `OpBitFieldUExtract`, `OpBeginInvocationInterlockEXT`, `OpBitReverse`, `OpBitcast`, `OpBitwiseAnd`, `OpBitwiseOr`, `OpBitwiseXor`, `OpBranch`, `OpBranchConditional`, `OpCompositeConstruct`, `OpCompositeExtract`, `OpCompositeInsert`, `OpControlBarrier`, `OpConvertFToS`, `OpConvertFToU`, `OpConvertSToF`, `OpConvertUToF`, `OpCopyLogical`, `OpCopyObject`, `OpDPdx`, `OpDPdxCoarse`, `OpDPdxFine`, `OpDPdy`, `OpDPdyCoarse`, `OpDPdyFine`, `OpDemoteToHelperInvocation`, `OpDot`, `OpEndInvocationInterlockEXT`, `OpExtInst`, `OpFAdd`, `OpFDiv`, `OpFMod`, `OpFMul`, `OpFNegate`, `OpFOrdEqual`, `OpFOrdGreaterThan`, `OpFOrdGreaterThanEqual`, `OpFOrdLessThan`, `OpFOrdLessThanEqual`, `OpFOrdNotEqual`, `OpFRem`, `OpFSub`, `OpFUnordEqual`, `OpFUnordGreaterThan`, `OpFUnordGreaterThanEqual`, `OpFUnordLessThan`, `OpFUnordLessThanEqual`, `OpFUnordNotEqual`, `OpIAdd`, `OpIAddCarry`, `OpIEqual`, `OpIMul`, `OpINotEqual`, `OpISub`, `OpISubBorrow`, `OpImage`, `OpImageFetch`, `OpImageQueryLevels`, `OpImageQueryLod`, `OpImageQuerySamples`, `OpImageQuerySize`, `OpImageQuerySizeLod`, `OpImageSampleExplicitLod`, `OpImageSampleImplicitLod`, `OpInBoundsAccessChain`, `OpIsHelperInvocationEXT`, `OpIsInf`, `OpIsNan`, `OpKill`, `OpLine`, `OpLoad`, `OpLogicalAnd`, `OpLogicalEqual`, `OpLogicalNot`, `OpLogicalNotEqual`, `OpLogicalOr`, `OpLoopMerge`, `OpMemoryBarrier`, `OpNoLine`, `OpNop`, `OpNot`, `OpPhi`, `OpQuantizeToF16`, `OpReturn`, `OpSDiv`, `OpSGreaterThan`, `OpSGreaterThanEqual`, `OpSLessThan`, `OpSLessThanEqual`, `OpSMod`, `OpSMulExtended`, `OpSNegate`, `OpSRem`, `OpSampledImage`, `OpSelect`, `OpSelectionMerge`, `OpShiftLeftLogical`, `OpShiftRightArithmetic`, `OpShiftRightLogical`, `OpStore`, `OpSwitch`, `OpUDiv`, `OpUGreaterThan`, `OpUGreaterThanEqual`, `OpULessThan`, `OpULessThanEqual`, `OpUMod`, `OpUMulExtended`, `OpUndef`, `OpUnreachable`, `OpVectorExtractDynamic`, `OpVectorInsertDynamic`, `OpVectorShuffle`, `OpVectorTimesScalar`.

The installed Khronos GLSL.std.450 instruction enumeration supplies the complete extended-instruction set below. Numerical semantics and undefined-case choices remain subject to the preceding notes.

| GLSL.std.450 status | Exact operations |
| --- | --- |
| Implemented (78) | `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atan2`, `Atanh`, `Ceil`, `Cos`, `Cosh`, `Cross`, `Degrees`, `Determinant`, `Distance`, `Exp`, `Exp2`, `FAbs`, `FClamp`, `FMax`, `FMin`, `FMix`, `FSign`, `FaceForward`, `FindILsb`, `FindSMsb`, `FindUMsb`, `Floor`, `Fma`, `Fract`, `Frexp`, `FrexpStruct`, `InterpolateAtCentroid`, `InterpolateAtOffset`, `InterpolateAtSample`, `InverseSqrt`, `Ldexp`, `Length`, `Log`, `Log2`, `MatrixInverse`, `Modf`, `ModfStruct`, `NClamp`, `NMax`, `NMin`, `Normalize`, `PackHalf2x16`, `PackSnorm2x16`, `PackSnorm4x8`, `PackUnorm2x16`, `PackUnorm4x8`, `Pow`, `Radians`, `Reflect`, `Refract`, `Round`, `RoundEven`, `SAbs`, `SClamp`, `SMax`, `SMin`, `SSign`, `Sin`, `Sinh`, `SmoothStep`, `Sqrt`, `Step`, `Tan`, `Tanh`, `Trunc`, `UClamp`, `UMax`, `UMin`, `UnpackHalf2x16`, `UnpackSnorm2x16`, `UnpackSnorm4x8`, `UnpackUnorm2x16`, `UnpackUnorm4x8` |
| Unsupported (3) | `IMix`, `PackDouble2x32`, `UnpackDouble2x32` |

## Function calls

`Options::inlineFunctions` defaults to `true`. With `false`, reachable SPIR-V helpers become internal AIR functions. Direct calls preserve argument order and return values. Helpers receive entry-point state they use through additional arguments.

Retained helpers support LLVM-representable value parameters and results, function/private/workgroup pointers, and sampled texture and sampler parameters. A combined sampled image uses separate AIR texture and sampler arguments. Pointer returns and other pointer parameter storage classes require inlining. Retained helpers that terminate the fragment, demote the invocation, or need unresolved comparison-sampling bindings report a diagnostic.

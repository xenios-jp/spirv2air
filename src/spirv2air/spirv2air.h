// spirv2air: SPIR-V -> Apple AIR -> metallib.
//
// Graphics stages use the argument-buffer layout in Options by default. Vertex and fragment can also use direct bindings.
// Compute uses direct bindings. The generated Metal function is named "main".
// Unsupported constructs return a diagnostic in Result::error. See the public README for the supported subset.
#pragma once
#include <cstddef>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace spirv2air {
// Identifies the output format for caches: two builds with the same kVersion must produce byte-identical output
// for the same input. Bump it with every change that changes any output byte.
inline constexpr char kVersion[] = "spirv2air 1.0.9";

// Non-semantic extended instruction set read by spirv2air (SPV_KHR_non_semantic_info; other consumers ignore it).
// KeepBranch (no operands; result type void) in a block makes the conditional branch ending that block reach the
// output as a branch with its join's phis, where spirv2air would otherwise turn a small if into a select. Use it
// where the backend must see the value arrive through its own block (see translate.cpp).
inline constexpr char kSpirv2airExtSet[] = "NonSemantic.spirv2air";
inline constexpr uint32_t kSpirv2airKeepBranch = 1;

enum class FunctionConstantType { Bool, Int32, UInt32, Float32 };

union FunctionConstantValue {
  bool boolean;
  int32_t i32;
  uint32_t u32;
  float f32;
};

struct FunctionConstant {
  uint32_t specId;
  FunctionConstantType type;
  FunctionConstantValue defaultValue;  // The type discriminator selects the active union member.
};

struct Result {
  std::vector<uint8_t> metallib;  // one function, "main"
  std::string error;              // empty on success
  // Metal slot for the OpArrayLength size table, or -1 when absent. Bind 64-bit byte ranges
  // (little-endian uint2) indexed by the queried storage buffer slots, starting at their binding offsets.
  int bufferSizeBuffer = -1;
  std::array<uint32_t, 3> workgroupSize = {1, 1, 1};  // Resolved dimensions for compute shaders.
  // Specialization constants emitted as Metal function constants, sorted by SpecId.
  std::vector<FunctionConstant> functionConstants;
  bool ok() const { return error.empty(); }
};

// Direct Metal slots for a SPIR-V descriptor set and binding.
// A descriptor with multiple compatible SPIR-V variables uses one mapping.
// The resource type selects the namespace. Each slot is the base for a fixed descriptor array.
// A combined image sampler uses both texture and sampler slots.
struct ResourceBinding {
  uint32_t set = 0, binding = 0;
  uint32_t buffer = 0;   // [[buffer(n)]]: first slot of a fixed buffer array, or a single buffer
  uint32_t texture = 0;  // [[texture(n)]]: sampled and storage images
  uint32_t sampler = 0;  // [[sampler(n)]]: separate and combined samplers
};

// Graphics resource layout. Defaults preserve the original xenia integration contract. This is a host ABI,
// not a general Vulkan descriptor mapper. All offsets/strides are bytes; pointer slots must be 8-byte aligned.
// Different bindings and descriptor sets must not alias resources that are used together.
// A device buffer a graphics shader reads and writes through a StorageBuffer variable at (set, binding): its
// address is the 8-byte pointer at byte argumentBufferOffset of the top-level argument buffer. Loads and integer
// atomics (add, and, or, min, max) are supported, in every graphics stage.
struct StorageBufferSlot {
  uint32_t set = 0, binding = 0, argumentBufferOffset = 0;
};

struct GraphicsBindings {
  uint32_t resourceHeapBuffer = 0, samplerHeapBuffer = 1, argumentBuffer = 2;
  // One float per control point, patch after patch. Negative disables this input (translation then fails if used).
  int controlPointBuffer = 6;
  // Fragment-stage coherent uint occlusion counter (ZPD in the original integration). Negative disables it.
  int occlusionCounterBuffer = 7;
  uint32_t sharedMemorySet = 0, sharedMemoryBinding = 0;
  uint32_t occlusionCounterSet = 0, occlusionCounterBinding = 1;
  // Fragment-stage raster-ordered storage buffer (xenia's EDRAM under fragment shader interlock): the
  // StorageBuffer at (rasterOrderedSet, rasterOrderedBinding) becomes this direct device buffer in raster order
  // group 0, so the fragments covering a pixel access it in primitive order. Pixel interlock, which it implements,
  // is rejected while this is negative (default).
  int rasterOrderedBuffer = -1;
  uint32_t rasterOrderedSet = 0, rasterOrderedBinding = 2;
  uint32_t constantsSet = 1, constantBufferCount = 5;
  // "Fetch state" uniforms as Metal function constants. A Uniform variable in this descriptor set must be a block
  // holding one uint4; binding N becomes the uint4 function constant named "spirv2air_fc_<N>" (function constant index
  // N), set by the host in MTLFunctionConstantValues (setConstantValue:type:withName:, type MTLDataTypeUInt4). Reads
  // of the variable (member 0, optionally one component) read the constant. The shader fails to specialize in Metal
  // until every constant it uses has a value. Negative disables this (default). The set takes precedence over
  // constantsSet.
  int32_t functionConstantSet = -1;
  // Function constant values baked into the code: binding -> the uint4 value. A bound constant is read as a plain
  // constant (the module has no function constant for it and the code folds it); a binding without an entry stays a
  // Metal function constant. The result then needs no specialization in Metal, which costs the host a compile
  // of its own when the system shader cache is cold.
  std::map<uint32_t, std::array<uint32_t, 4>> functionConstantValues;
  // Further StorageBuffer variables, besides shared memory and the occlusion counter (xenia's tile cull bounds:
  // {0, 4, 112}). A StorageBuffer variable matching none of the entries is rejected.
  std::vector<StorageBufferSlot> storageBuffers;
  uint32_t vertexTexturesSet = 2, fragmentTexturesSet = 3;
  // Uniform binding n loads its pointer at constantBaseOffset + n * constantStride.
  uint32_t constantBaseOffset = 0, constantStride = 8;
  uint32_t sharedMemoryReadOffset = 48, sharedMemoryWriteOffset = 56;
  uint32_t vertexTextureIndicesOffset = 64, fragmentTextureIndicesOffset = 72;
  // Per-binding index records in the stage's index buffer contain two uint heap indices.
  uint32_t textureIndexStride = 8, textureIndexOffset = 0, samplerIndexOffset = 4;
  // Heap records hold 64-bit handles. Defaults: {buffer address, texture handle, metadata}.
  uint32_t descriptorStride = 24, textureHandleOffset = 8, samplerHandleOffset = 0;
  // Opt-in ordered framebuffer feedback: InputAttachmentIndex N maps to Metal color(N).
  // Float4 SubpassData reads must use zero coordinates and, for a multisampled image, the current SampleId.
  // A single-sampled SubpassData image may stand for a multisampled attachment: its read is the current
  // sample's color, and the function keeps running per pixel, with only the code that depends on the read
  // run per sample. SampleId, by contrast, runs the whole function per sample.
  // The caller binds the matching color attachment and disables fixed-function blending.
  // Include this mask in shader cache keys. Zero preserves the default resource ABI.
  uint32_t framebufferFetchMask = 0;
};

// The platform and deployment target determine the metallib format, AIR version, and intrinsic ABI.
enum class Platform { MacOS, IOS, IOSSimulator };

// Conversion policy for GLSL.std.450 PackHalf2x16. This does not affect
// QuantizeToF16 or other floating-point operations. Include it in cache keys.
enum class HalfPackingRounding { NearestEven, TowardZero };

// Values match the SPIR-V execution model enumerants.
enum class ExecutionModel : uint32_t { Vertex = 0, TessellationEvaluation = 2, Fragment = 4, GLCompute = 5 };

enum class GraphicsBindingMode {
  ArgumentBuffers,          // Original graphics resource and varying ABI.
  DirectFragmentResources,  // Direct fragment resources with the original varying ABI.
  Direct                   // Direct resources and location-based stage varyings.
};

struct Options {
  Platform platform = Platform::MacOS;
  // Zero selects macOS 14.0, iOS 18.0, or iOS Simulator 18.0.
  uint16_t minOsMajor = 0, minOsMinor = 0;
  // Maps resources in compute and direct-binding graphics stages. Each used resource must have a mapping.
  std::vector<ResourceBinding> bindings;
  // [[buffer(n)]] of the push constant block in compute and direct-binding graphics stages.
  // Bind the original SPIR-V byte layout in constant address space. -1: none.
  int pushConstantBuffer = -1;
  // Selects the graphics resource and varying ABI. Compute always uses direct resource bindings.
  GraphicsBindingMode graphicsBindingMode = GraphicsBindingMode::ArgumentBuffers;
  // Thread constant jumps through a switch-based dispatch loop (including the Xenos loop emitted by xenia).
  // Enabled by default; disabling preserves the original dispatch control flow. This option affects output bytes.
  bool jumpThread = true;
  // Used by vertex, fragment and tessellation-evaluation modules; ignored by GLCompute.
  GraphicsBindings graphics;
  // Original graphics conventions: VertexIndex = vertex_id - base_vertex; nonfinite position xyz becomes NaN.
  // Disable for callers that want the native Metal vertex_id and unmodified position respectively.
  bool vertexIndexRelativeToBase = true;
  bool positionInfToNan = true;
  HalfPackingRounding halfPackingRounding = HalfPackingRounding::NearestEven;
  bool flipVertexY = false;
  bool convertClipDepth = false;
  // Select an entry point by name and, when needed, execution model. Omitted selectors match any entry.
  // Exactly one entry point must match. Each call emits one Metal function named "main".
  std::optional<std::string> entryPoint;
  std::optional<ExecutionModel> executionModel;
  // Preserve eligible scalar SpecIds as Metal function constants. Values needed during translation are baked.
  // Supply an override or the default provided by Result::functionConstants at specialization time.
  bool useMetalFunctionConstants = false;
  // When false, retain reachable helper functions and their calls in AIR.
  bool inlineFunctions = true;
};

// Translate validated SPIR-V into a metallib using the caller's Metal slot assignments.
Result translate(const uint32_t* words, size_t word_count, const Options& options = {});

}  // namespace spirv2air

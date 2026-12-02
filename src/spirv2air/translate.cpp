// SPIR-V -> AIR for vertex, fragment, tessellation-evaluation and compute shaders.
// See spirv2air.h for the interface. Graphics uses an argument buffer and descriptor heaps; compute uses direct
// resources at the Metal indices in Options, invocation-id arguments and threadgroup globals.
//
// First decode types, constants, decorations, and module-scope variables. Then translate each function's basic blocks and fill in phi inputs once all blocks exist.
// Represent entry-point inputs, outputs, and locals with alloca before mem2reg promotes them to SSA.
// The entry point's exit block packs the outputs. Helper functions return according to their own signatures.
#include <spirv/unified1/GLSL.std.450.h>

#include <algorithm>
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#endif
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <spirv/unified1/spirv.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "airbc.h"
#include "metallib/metallib.h"
#include "spirv2air/branchfold.h"
#include "spirv2air/cleanup.h"
#include "spirv2air/cse.h"
#include "spirv2air/instsimplify.h"
#include "spirv2air/jumpthread.h"
#include "spirv2air/mem2reg.h"
#include "internal/spirv2air/prepare.h"
#include "spirv2air/scalarize.h"
#include "spirv2air/simplifycfg.h"
#include "spirv2air/spirv2air.h"

namespace spirv2air {
namespace {

#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
// Per-stage wall time, summed over all modules and printed at exit when S2A_STAGE_TIMES is set in the environment.
struct StageTimer {
  static constexpr const char* kNames[7] = {"translate", "promoteAllocas", "scalarize", "cse",
                                            "cleanup",   "writeBitcode",   "mtlb"};
  static inline std::atomic<int64_t> totals[7]{};
  bool on = std::getenv("S2A_STAGE_TIMES") != nullptr;
  std::chrono::steady_clock::time_point last = on ? std::chrono::steady_clock::now() :
                                                   std::chrono::steady_clock::time_point{};
  void lap(int stage) {
    if (!on) return;
    static const int registered = std::atexit([] {
      double sum = 0;
      for (const auto& t : totals) sum += t.load(std::memory_order_relaxed);
      for (int i = 0; i < 7; ++i) {
        double time = totals[i].load(std::memory_order_relaxed);
        std::fprintf(stderr, "stage %-15s %10.1f ms %5.1f%%\n", kNames[i], time / 1000000,
                     sum == 0 ? 0 : 100 * time / sum);
      }
    });
    (void)registered;
    auto now = std::chrono::steady_clock::now();
    totals[stage].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count(),
                           std::memory_order_relaxed);
    last = now;
  }
};

#endif

using namespace airbc;

struct Unsupported : std::runtime_error {
  using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const std::string& what) { throw Unsupported(what); }

constexpr uint32_t kNone = ~0u;
constexpr uint32_t kTexelBufferRowWidth = 4096;  // Matches the SPIRV-Cross MSL buffer texture layout.
constexpr const char* kDataLayout =
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-"
    "v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-"
    "v1024:1024:1024-n8:16:32";

// LLVM comparison predicates.
enum : uint8_t {
  F_OEQ = 1, F_OGT = 2, F_OGE = 3, F_OLT = 4, F_OLE = 5, F_ONE = 6, F_ORD = 7, F_UNO = 8, F_UEQ = 9,
  F_UGT = 10, F_UGE = 11, F_ULT = 12, F_ULE = 13, F_UNE = 14,
  I_EQ = 32, I_NE = 33, I_UGT = 34, I_UGE = 35, I_ULT = 36, I_ULE = 37, I_SGT = 38, I_SGE = 39, I_SLT = 40,
  I_SLE = 41,
};
constexpr uint32_t kWorkgroupFence = uint32_t(spv::MemorySemanticsAcquireReleaseMask) |
                                    spv::MemorySemanticsWorkgroupMemoryMask;
constexpr uint32_t kGLSLFenceSemantics = kWorkgroupFence | spv::MemorySemanticsUniformMemoryMask |
    spv::MemorySemanticsImageMemoryMask | spv::MemorySemanticsAtomicCounterMemoryMask;

// The air.fast_* math intrinsics (Apple's compiler names them for MSL fast::) carry no fast-math flags. LLVM's nnan and
// ninf let the compiler assume NaN and Inf never occur, nsz lets it treat -0 as +0, and SPIR-V grants those only per
// instruction through FPFastMathMode (NotNaN, NotInf, NSZ), never to the intrinsics' operands in general. Apple's
// compiler writes either `fast` (all flags, fast math on) or no flags (fast:: under -fno-fast-math, clean Q22). A
// matrix of fmin/fmax/clamp/saturate/floor/ceil/trunc/rint/fabs/sqrt/rsqrt/exp2/log2/sin/cos over NaN, +-Inf, +-0, +-1,
// +-2.5 and 0.5, for both intrinsic spellings (air.fast_X and air.X) with no flags, with reassoc nsz arcp afn and with
// fast, gave identical results on the GPU tested (fmin/fmax return the non-NaN operand, zero signs preserved), so the
// flags buy nothing measurable; tests/math_gpu.mm keeps the NaN/Inf/-0 behavior covered. No flags is the choice that
// follows SPIR-V semantics for any input.

struct Inst {
  const uint32_t* w;  // w[0] is the opcode word
  uint16_t op, wc;
  uint32_t operand(unsigned i) const { return w[1 + i]; }
};

uint32_t readMemoryAccessMask(const Inst& in, unsigned& word, const char* opcode) {
  constexpr uint32_t supported = uint32_t(spv::MemoryAccessVolatileMask) |
      spv::MemoryAccessAlignedMask | spv::MemoryAccessNontemporalMask;
  if (word >= in.wc) return 0;
  const uint32_t mask = in.w[word++];
  if (mask & ~supported) fail(std::string("unsupported ") + opcode + " memory operands");
  if (mask & spv::MemoryAccessAlignedMask) {
    if (word >= in.wc) fail(std::string("missing ") + opcode + " alignment");
    const uint32_t alignment = in.w[word++];
    if (!alignment || (alignment & (alignment - 1))) fail(std::string("invalid ") + opcode + " alignment");
  }
  return mask;
}

bool hasVolatileAccess(const Inst& in, unsigned word, const char* opcode) {
  const uint32_t mask = readMemoryAccessMask(in, word, opcode);
  if (word != in.wc) fail(std::string("unsupported ") + opcode + " memory operands");
  return (mask & spv::MemoryAccessVolatileMask) != 0;
}

std::pair<uint32_t, uint32_t> copyMemoryMasks(const Inst& in, uint32_t version) {
  unsigned word = 3;
  const uint32_t target = readMemoryAccessMask(in, word, "OpCopyMemory");
  if (word == in.wc) return {target, target};
  if (version < 0x00010400u) fail("two OpCopyMemory masks require SPIR-V 1.4");
  const uint32_t source = readMemoryAccessMask(in, word, "OpCopyMemory");
  if (word != in.wc) fail("unsupported OpCopyMemory memory operands");
  return {target, source};
}

// A SPIR-V type, with what the lowering needs precomputed.
struct SType {
  uint16_t op = 0;
  uint32_t elem = kNone;   // Vector/Array/RuntimeArray: element; Pointer: pointee; SampledImage: image
  uint32_t count = 0;      // Vector: components; Array: length; Int/Float: width
  uint32_t storage = 0;    // Pointer: storage class
  spv::Dim dim = spv::DimMax;  // Image
  spv::ImageFormat imageFormat = spv::ImageFormatUnknown;
  uint8_t imageDepth = 0;   // OpTypeImage Depth operand
  uint8_t imageSampled = 0; // OpTypeImage Sampled operand
  bool arrayed = false;
  bool depth = false;
  bool storageImage = false;
  bool multisampled = false;      // Image
  bool isSigned = false;          // Int
  std::vector<uint32_t> members;  // Struct
  Type* llvm = nullptr;    // value type; null for types without one (pointers, images, runtime arrays)
};

struct Decorations {
  uint32_t builtin = kNone, location = kNone, binding = kNone, set = kNone, stride = 0;
  uint32_t attachment = kNone, component = 0, colorIndex = 0;
  bool invariant = false, centroid = false, flat = false, noperspective = false, sample = false;
  bool bufferBlock = false, nonWritable = false, nonReadable = false;  // BufferBlock on a struct type; NonWritable on a variable
  bool noContraction = false;
  bool explicitMathMode = false;
  bool unsupportedFPRounding = false;
};
struct MatrixLayout {
  uint32_t stride = 0;
  bool rowMajor = false;
};

struct MemberDecorations {
  std::vector<uint32_t> offset, builtin;
  std::vector<MatrixLayout> matrices;
  std::map<uint32_t, Decorations> varyings;
  std::set<uint32_t> nonWritableMembers;
  bool nonWritable = false;
};

struct StageVarying {
  uint32_t variable, type;
  std::vector<uint32_t> indices;
  Decorations qualifiers;
};
using StageVaryings = std::map<uint32_t, std::vector<StageVarying>>;

// Where an OpVariable or access chain points.
struct Pointer {
  enum Kind : uint8_t { Invalid, Private, Buffer, BufferArray, Resource, Attachment, FunctionConstant } kind = Invalid;
  uint32_t type = kNone;      // SPIR-V pointee type
  Value* ptr = nullptr;       // Private: typed storage pointer; Buffer: i8 addrspace(N)* base
  Value* offset = nullptr;    // Buffer: i64 byte offset from ptr
  unsigned addrSpace = 0;     // Buffer
  MatrixLayout matrix;
  uint32_t vectorStride = 0;  // Zero means contiguous scalar lanes.
  uint32_t variable = kNone;  // the root variable or pointer parameter
  Value* boolVectorIndex = nullptr;  // When non-null, ptr points to the boolean vector containing this component.
  Value* sampler = nullptr;     // Sampler paired with a direct sampled image
  Value* bufferSlot = nullptr;  // Metal storage buffer slot for OpArrayLength
  // FunctionConstant: the uint4 constant is member 0 of the block; component selects one element (-1: all four), by
  // the constant index fcComponent or, when that is negative, the dynamic index fcIndex (null: all four).
  int fcComponent = -1;
  Value* fcIndex = nullptr;
  uint32_t elementStride = 0;  // Last explicitly laid out array/vector step.
};

enum class AttrClass { Pure, Bits, Texture, TextureRead, TextureWrite, TextureFence, Derivative, Discard, Atomic, Barrier, Count };
// These values are the access operands of AIR texture intrinsics.
enum class ImageAccess { Sample = 0, Read = 1, Write = 2, ReadWrite = 3 };

struct LoadedImage {
  uint32_t type;
  ImageAccess access;
};

const char* textureVectorSuffix(const SType& scalar) {
  return scalar.op == spv::OpTypeFloat ? ".v4f32" : scalar.isSigned ? ".s.v4i32" : ".u.v4i32";
}

const char* imageDimension(const SType& image) {
  switch (image.dim) {
    case spv::Dim1D: return "1d";
    case spv::DimSubpassData:
    case spv::Dim2D: return image.multisampled ? "2d_ms" : image.arrayed ? "2d_array" : "2d";
    case spv::Dim3D: return "3d";
    case spv::DimCube: return image.arrayed ? "cube_array" : "cube";
    case spv::DimBuffer: return "2d";
    default: fail("image dimension " + std::to_string(image.dim));
  }
}

class Translator {
 public:
  Translator(const uint32_t* words, size_t count, const Options& options,
             const std::map<uint32_t, detail::PreparedFunctionConstant>& functionConstants)
      : words_(words), count_(count), options_(options), preparedFunctionConstants_(functionConstants) {
    // Apple's toolchain sets the AIR version and file version from the deployment target (see mtlb::make_target).
    platform_ = options.platform == Platform::IOS            ? mtlb::Platform::IOS
                : options.platform == Platform::IOSSimulator ? mtlb::Platform::IOSSimulator
                                                             : mtlb::Platform::MacOS;
    target_ = mtlb::make_target(platform_, {options.minOsMajor, options.minOsMinor});
    airVersion_ = mtlb::air_version(platform_, target_.os_version);
  }
  std::vector<uint8_t> run();
  std::array<uint32_t, 3> workgroupSize() const { return localSize_; }
  int bufferSizeBuffer() const { return bufferSizeSlot_; }
  std::vector<FunctionConstant> takeFunctionConstants() { return std::move(reflectedFunctionConstants_); }

 private:
  // ---- pass 1
  void decode();
  void declareType(const Inst& in);
  void validateImageType(const SType& image);
  void declareConstant(const Inst& in);
  Type* llvmType(uint32_t type) const;
  std::string varyingTypeName(uint32_t type, unsigned width = 0) const;
  std::string varyingName(uint32_t location, uint32_t component) const;
  const SType& type(uint32_t id) const;
  uint32_t constU32(uint32_t id) const;
  bool isConstant(uint32_t id) const { return id < consts_.size() && consts_[id]; }
  bool isConstFloat(uint32_t id, float f) const;
  bool legacyAir() const { return airVersion_ < mtlb::Version{2, 3}; }
  bool hasTextureResidency() const { return !(airVersion_ < mtlb::Version{2, 2}); }
  bool hasSimdGroupArithmetic() const {
    return !(airVersion_ < (platform_ == mtlb::Platform::MacOS ? mtlb::Version{2, 2} : mtlb::Version{2, 3}));
  }
  mtlb::Version languageVersion() const {
    if (airVersion_ < mtlb::Version{2, 5}) return airVersion_;
    if (airVersion_ < mtlb::Version{2, 6}) return {3, 0};
    return {3, 1};
  }

  // ---- signature, entry and exit
  void buildSignature();
  unsigned clipDistanceCount(uint32_t typeId) const;
  bool writesVertexPosition() const;
  void addVaryings(StageVaryings& varyings, uint32_t variable, bool flatten);
  void addVarying(StageVaryings& varyings, uint32_t location, StageVarying varying);
  Type* packedVaryingType(const std::vector<StageVarying>& varyings);
  void flattenVarying(StageVaryings& varyings, uint32_t variable, uint32_t typeId, uint32_t& location,
                      std::vector<uint32_t>& indices, const Decorations& qualifiers);
  void buildComputeSignature();
  void addSampleInputs(uint32_t sampleId, uint32_t sampleMaskIn, uint32_t samplePosition);
  const char* subgroupInput(uint32_t builtin) const;
  void buildEntry();
  void buildComputeEntry();
  Value* inputValue(uint32_t var, Type* t);
  void buildExit();
  Value* clipAndCullDistances(const Pointer& p, int clipMember, int cullMember, Type* result);
  void finalizeMetadata();
  unsigned addArg(Type* t, std::vector<Metadata*> md);
  void addDirectBuffer(uint32_t var, unsigned index, unsigned addrSpace, bool readOnly);
  void initDirectBuffer(Pointer& pointer, uint32_t var);
  void addBufferSizeTable();
  Value* arrayLength(const Pointer& p, uint32_t member);
  void addDirectResource(uint32_t var);
  void initDirectResource(Pointer& pointer, uint32_t var);
  void analyzeImageResources();
  bool isDepthTexture(const SType& image, const Value* texture) const;
  bool sameDescriptor(uint32_t lhs, uint32_t rhs) const;
  ImageAccess storageImageAccess(uint32_t var, const SType& image) const;

  // ---- body
  struct FunctionBody {
    size_t begin = 0, end = 0;
    Function* function = nullptr;
    std::vector<Value*> captures;
  };
  void translateHelpers();
  void translateFunction(size_t begin, size_t end);
  void translateHelper(uint32_t id, FunctionBody& body, const std::unordered_set<Value*>& entryValues);
  void captureEntryValues(FunctionBody& body, const std::unordered_set<Value*>& entryValues);
  void appendParameterTypes(uint32_t typeId, std::vector<Type*>& types);
  void bindParameter(const Inst& parameter, Function* function, size_t& index);
  Value* functionCall(const Inst& in);
  Type* texturePointerType(const SType& image, bool depth);
  Type* resourceParameterType(uint32_t typeId);
  void translate(const Inst& in);
  Value* val(uint32_t id) const;
  BasicBlock* block(uint32_t label);

  // ---- memory
  Value* byteAddress(const Pointer& p, Builder& builder);
  Value* bufferAddress(const Pointer& p, Type* elem);
  Value* pointerValue(uint32_t id, Builder& builder, bool addressOnly = false);
  Pointer pointerFromValue(const SType& type, Value* value);
  uint32_t pointerStride(uint32_t id) const;
  Pointer pointerAccessChain(const Inst& in);
  Value* pointerDifference(const Inst& in);
  std::pair<Pointer, uint32_t> bufferElementLayout(Pointer p);
  Pointer bufferMember(Pointer p, uint32_t index);
  Value* load(const Pointer& p, bool isVolatile = false);
  Value* loadBuffer(Pointer p, bool isVolatile);
  void storeBuffer(Pointer p, Value* value, bool isVolatile);
  void store(const Pointer& p, Value* v, bool isVolatile = false);
  Pointer accessChain(const Pointer& base, const uint32_t* idx, unsigned n);
  Value* loadResource(const Pointer& p);
  Value* tlabSlot(uint32_t offset, Type* pointee);
  Value* addOffset(Value* offset, Value* add);

  // ---- arithmetic helpers
  Value* splat(Value* s, unsigned n);
  Value* leadingComponents(Value* value, unsigned count);
  Value* negate(Value* value);
  Value* fusedMultiplyAdd(Value* lhs, Value* rhs, Value* addend);
  Value* derivative(Value* value, bool x, bool fine, bool coarse);
  Value* subgroupOperation(const Inst& in);
  Value* intelIntegerOperation(const Inst& in);
  Value* dot(Value* lhs, Value* rhs);
  Value* matrixTimesVector(Value* matrix, Value* vector);
  template <class F> Value* perComponent(ValueRef ops, F&& f);
  Function* declare(const std::string& name, Type* ret, const std::vector<Type*>& params, AttrClass cls);
  Value* intrinsic(const std::string& name, Type* ret, ValueRef args, AttrClass cls,
                   uint8_t fmf = 0);
  Value* fast(const char* op, ValueRef args);
  Function* intrinsicDecl(const std::string& name, Type* ret, ValueRef args, AttrClass cls);
  static bool countIsNonZeroConst(const Value* v) {
    if (v->vk != Value::Const || v->type->kind != Type::Int) return false;
    const auto* c = static_cast<const Constant*>(v);
    return c->ck == Constant::Int && c->bits != 0;
  }
  static bool constU32(const Value* v, uint32_t& out) {
    if (v->vk != Value::Const || v->type->kind != Type::Int) return false;
    const auto* c = static_cast<const Constant*>(v);
    if (c->ck != Constant::Int && c->ck != Constant::Null) return false;
    out = c->ck == Constant::Int ? static_cast<uint32_t>(c->bits) : 0;
    return true;
  }
  Value* cint(int64_t v) { return m_.constInt(i32_, v); }
  Value* shiftAmount(Value* v, Type* base);
  Value* convertNumeric(Value* value, Type* result, char resultKind, char sourceKind);
  Value* integerDivide(Value* x, Value* y, uint16_t op);
  Value* extendedInteger(const Inst& in);
  Value* extInst(const Inst& in);
  Value* findMsb(Value* x, bool sign);
  Value* geometric(const Inst& in);
  Value* interpolate(Builder& b, uint32_t var, const char* at, Value* extra);
  Value* interpolateAt(const Inst& in);
  Value* splitFloat(const Inst& in, bool frexp);
  Value* packNormalized(const char* name, Value* x);
  Value* sample(const Inst& in, bool project = false);
  Value* sampleCompare(const Inst& in, bool project = false);
  Value* gather(const Inst& in);
  Value* fetch(const Inst& in);
  Value* readSampledTexture(const SType& image, Value* texture, Value* coord, Value* index, Value* layer = nullptr);
  Value* readInputAttachment(const Inst& in, const SType& image);
  Value* textureResult(const std::string& name, Type* texel, ValueRef args, AttrClass attrs);
  Value* storageImageIO(const Inst& in);
  Value* atomic(const Inst& in);
  Value* atomicExtra(const Inst& in);
  Value* imageQuery(const Inst& in);
  Value* packedTexelCoordinates(Value* index);
  void controlBarrier(const Inst& in);
  const ResourceBinding& binding(uint32_t var) const;
  Value* scalarCast(CastOpc opc, Value* v, Type* to);

  const uint32_t* words_;
  size_t count_;
  const Options& options_;
  const std::map<uint32_t, detail::PreparedFunctionConstant>& preparedFunctionConstants_;
  mtlb::Platform platform_ = mtlb::Platform::MacOS;
  mtlb::Target target_;
  mtlb::Version airVersion_{2, 6};
  std::vector<Inst> insts_;
  std::vector<uint32_t> uses_;  // how many times each id is used as an operand
  // By result id, sized on first use (an entry is empty while its first member is null / 0, which no operand is).
  std::vector<std::pair<Value*, Value*>> mulOps_;           // contractable OpFMul results
  std::vector<uint32_t> absOf_;                             // FAbs result -> its operand
  std::vector<std::pair<uint32_t, uint32_t>> absMin_;       // NMin/FMin(FAbs x, FAbs y) -> (x, y)
  template <class V> V& slotFor(std::vector<V>& table, uint32_t id) {
    if (table.empty()) table.resize(vals_.size());
    return table[id];
  }
  size_t functionBegin_ = 0, functionEnd_ = 0;
  std::map<uint32_t, FunctionBody> functions_;
  std::vector<Function*> helpers_;
  Function* bodyFunction_ = nullptr;
  const uint32_t* redundantEntryFence_ = nullptr;
  bool resourceFreeFences_ = false;
  void checkEntryFence(size_t index, const std::vector<uint32_t>& root);
  void collectRasterOrderedBuffers(const std::vector<uint32_t>& pointerRoots);
  bool isObservableVolatileImageRead(const std::vector<uint32_t>& pointerRoots) const;
  Type* workgroupStorageType(Type* valueType);
  Value* convertWorkgroupValue(Value* value, Type* target);

  Module m_;
  std::unique_ptr<Builder> b_, entryB_;
  Value* demoted_ = nullptr;  // private i1 set by OpDemoteToHelperInvocation, created on first use
  Type *i1_, *i8_, *i16_, *i32_, *i64_, *f16_, *f32_, *v4f32_;
  Type *tlabTy_, *resHeapTy_, *smpHeapTy_, *samplerTy_;
  std::map<int, Type*> textureTypes_;           // by spv::Dim, plus kArrayedKey for an arrayed image
  static constexpr int kArrayedKey = 0x100, kMultisampledKey = 0x200;
  Value* arrayLayer(Value* coordinate);

  std::vector<SType> types_;
  std::vector<Decorations> decor_;
  std::map<uint32_t, MemberDecorations> memberDecor_;
  std::vector<Constant*> consts_;
  std::vector<Value*> vals_;
  std::vector<Pointer> ptrs_;
  std::vector<uint32_t> globals_;  // module-scope OpVariables
  std::vector<uint32_t> varType_;  // Pointer-valued id -> its SPIR-V pointer type
  std::map<uint32_t, uint32_t> varInit_;  // module-scope OpVariable -> its initializer
  std::vector<bool> stored_;       // per variable: written by some OpStore (directly or through a chain)
  std::vector<BasicBlock*> blocks_;  // by label id
  std::vector<bool> labels_;         // per id: defined by an OpLabel
  std::vector<std::pair<Instruction*, Inst>> phis_;
  std::unordered_map<std::string, Function*> decls_;
  std::vector<std::pair<const char*, Function*>> fastDecls_;  // fast()'s callee per op literal
  const AttrList* classAttrs_[static_cast<unsigned>(AttrClass::Count)] = {};  // declare()'s attribute list per AttrClass, built on first use
  std::map<uint32_t, std::pair<Value*, Value*>> sampledImages_;  // id -> (texture, sampler)
  std::map<uint32_t, uint32_t> sampledImageType_;                 // id -> SPIR-V image type
  int argFragmentPosition_ = -1;
  int argSamplePositionIndex_ = -1;
  std::map<uint32_t, uint32_t> attachmentArgs_;  // input attachment variable -> AIR argument
  std::set<uint32_t> sampleIdLoads_;
  std::map<uint32_t, LoadedImage> loadedImages_;

  spv::ExecutionModel model_ = spv::ExecutionModelMax;
  uint32_t entryId_ = kNone;
  std::vector<uint32_t> interface_;
  bool earlyFragmentTests_ = false;
  bool stencilRefReplacing_ = false;
  bool needsFineDerivatives_ = false;
  bool localVulkanMemoryModel_ = false;
  bool explicitFloatMode_ = false;
  uint32_t volatileImage_ = kNone;
  bool directPixelInterlock_ = false;
  std::set<uint32_t> rasterOrderedBuffers_;
  const char* depthQualifier_ = "air.any";  // DepthLess / DepthGreater
  // Tessellation evaluation becomes a post-tessellation vertex function.
  enum class PatchDomain { None, Triangle, Quad } patchDomain_ = PatchDomain::None;
  unsigned controlPoints_ = 1;  // length of the per-control-point input; air.patch_control_point
  uint32_t tessCoord_ = kNone, controlPointInput_ = kNone;
  bool tese() const { return patchDomain_ != PatchDomain::None; }
  bool compute() const { return model_ == spv::ExecutionModelGLCompute; }
  bool directGraphics() const { return options_.graphicsBindingMode == GraphicsBindingMode::Direct; }
  bool directFragmentResources() const {
    return options_.graphicsBindingMode != GraphicsBindingMode::ArgumentBuffers;
  }
  bool directResources() const {
    return compute() || directGraphics() ||
           (model_ == spv::ExecutionModelFragment && directFragmentResources());
  }
  std::array<uint32_t, 3> localSize_ = {1, 1, 1};
  uint32_t glslExt_ = kNone;
  uint32_t spirv2airExt_ = kNone;  // NonSemantic.spirv2air (KeepBranch)
  bool keepBranch_ = false;        // the current block holds KeepBranch; read by its conditional branch

  struct Output {
    Type* type;
    std::vector<Metadata*> md;
    uint32_t variable;
    std::vector<uint32_t> indices;
    bool position = false;
    int cullMember = -1;  // air.clip_distance with cull distances: the member of gl_CullDistance (see buildExit)
    std::vector<StageVarying> packed;
  };
  struct InputElement {
    unsigned argument;
    std::vector<uint32_t> indices;
    Type* type = nullptr;
    unsigned component = 0;
  };
  bool usesArrayLength_ = false, variablePointers_ = false;
  int argBufferSizes_ = -1, bufferSizeSlot_ = -1;
  static constexpr unsigned kBufferSlots = 31;
  static constexpr unsigned kTextureSlots = 128;
  static constexpr unsigned kSamplerSlots = 16;
  struct DirectBuffer {
    uint32_t variable = 0;
    unsigned arg = 0;
  };
  struct DirectTexture {
    uint32_t variable;
    uint32_t type;
    ImageAccess access;
    int arg;
  };
  struct DirectResourceArgs {
    int primary = -1;
    int sampler = -1;
  };
  std::array<DirectBuffer, kBufferSlots> directBuffers_{};
  std::map<unsigned, std::pair<uint32_t, int>> directSamplers_;
  std::map<unsigned, DirectTexture> directTextures_;
  std::vector<uint32_t> depthComparisons_;
  bool hasPackedStorageTexelBuffers_ = false;
  std::unordered_map<uint32_t, unsigned> packedImageAccess_;
  std::map<std::pair<uint32_t, uint32_t>, unsigned> storageAliasUse_;
  std::set<std::pair<uint32_t, uint32_t>> depthTextureBindings_;
  std::map<int, Type*> depthTextureTypes_;
  std::vector<Type*> argTypes_;
  std::vector<std::vector<Attr>> argAttributes_;
  std::vector<std::vector<Metadata*>> argMD_;
  std::vector<mtlb::VertexAttribute> vertexAttributes_;
  std::vector<std::string> vertexAttributeNames_;
  std::unordered_map<uint32_t, std::vector<DirectResourceArgs>> directResourceArgs_;
  std::unordered_map<uint32_t, unsigned> directTextureArrayArgs_;
  std::vector<Output> outputs_;
  int argVertexId_ = -1, argBaseVertex_ = -1, argTlab_ = -1, argResHeap_ = -1, argSmpHeap_ = -1, argPatchId_ = -1,
      argControlPoints_ = -1;
  std::map<uint32_t, std::vector<InputElement>> compositeInputArgs_;
  std::map<uint32_t, int> argOfInput_;  // Input variable -> argument
  // Input variables read by InterpolateAt*, which become pull-model interpolant arguments -> whether an OpLoad
  // also reads them.
  std::map<uint32_t, bool> pulled_;
  Type* interpolantTy_ = nullptr;
  bool usesTextures_ = false, usesSamplers_ = false;

  Function* main_ = nullptr;
  Type* retTy_ = nullptr;
  BasicBlock* entry_ = nullptr;
  BasicBlock* exit_ = nullptr;
  uint32_t firstLabel_ = kNone;
  Value* textureIndices_ = nullptr;

  struct ScalarFunctionConstant {
    Type* type;
    FunctionConstantType kind;
    detail::PreparedFunctionConstant constant;
  };
  struct EmittedFunctionConstant {
    GlobalVariable* global;
    std::string name;
    const char* typeName;
    uint8_t metalType;
    std::optional<FunctionConstant> specialization;
  };
  std::map<uint32_t, ScalarFunctionConstant> scalarFunctionConstants_;
  std::map<uint32_t, EmittedFunctionConstant> emittedFunctionConstants_;
  std::vector<mtlb::FunctionConstant> fcEntries_;
  std::vector<FunctionConstant> reflectedFunctionConstants_;
  void loadScalarFunctionConstants();
  void writeFunctionConstantMetadata();
  GlobalVariable* addFunctionConstant(uint32_t index, Type* type, unsigned align, const char* typeName,
                                      const char* mangledType, uint8_t metalType,
                                      std::optional<FunctionConstant> specialization = {});
  bool isFunctionConstant(uint32_t var) const;
  bool readOnlyTable(uint32_t var, Value* init, Pointer& p);
  int storageSlot(const Decorations& d) const {
    for (size_t k = 0; k < options_.graphics.storageBuffers.size(); ++k)
      if (options_.graphics.storageBuffers[k].set == d.set && options_.graphics.storageBuffers[k].binding == d.binding)
        return int(k);
    return -1;
  }
  Value* functionConstant(uint32_t binding);
};

// ---------------------------------------------------------------- pass 1

const SType& Translator::type(uint32_t id) const {
  if (id >= types_.size() || !types_[id].op) fail("not a type: %" + std::to_string(id));
  return types_[id];
}

// "float", "int2", "uint4", ...: the air.arg_type_name of a varying or colour output. The LLVM type has no signedness,
// so it comes from the SPIR-V OpTypeInt. Each stage names the type its own module declares: Apple's compiler accepts
// a signed/unsigned mismatch between a vertex output and a fragment input at one location and passes the bits through
// unchanged (tests/flat_gpu.mm), so no cross-stage reconciliation is needed (or possible: stages translate separately).
std::string Translator::varyingTypeName(uint32_t id, unsigned width) const {
  const SType& st = type(id);
  const SType& scalar = st.op == spv::OpTypeVector ? type(st.elem) : st;
  const char* base;
  if (scalar.op == spv::OpTypeFloat) base = scalar.count == 16 ? "half" : "float";
  else if (scalar.count == 8) base = scalar.isSigned ? "char" : "uchar";
  else if (scalar.count == 16) base = scalar.isSigned ? "short" : "ushort";
  else base = scalar.isSigned ? "int" : "uint";
  if (!width) width = st.op == spv::OpTypeVector ? st.count : 1;
  return width > 1 ? base + std::to_string(width) : base;
}

std::string Translator::varyingName(uint32_t location, uint32_t component) const {
  std::string name = (directGraphics() ? "locn" : "texcoord") + std::to_string(location);
  if (component) name += "_" + std::to_string(component);
  return name;
}

Type* Translator::llvmType(uint32_t id) const {
  Type* t = type(id).llvm;
  if (!t) fail("type %" + std::to_string(id) + " has no value representation");
  return t;
}

Type* scalarType(Type* t) { return t->kind == Type::Vector ? t->elem : t; }
unsigned varyingWidth(Type* t) { return t->kind == Type::Vector ? t->n : 1; }

bool isFloatVector(Type* t) {
  const auto kind = scalarType(t)->kind;
  return kind == Type::Float || kind == Type::Half;
}

bool isIntVector(Type* t) { return scalarType(t)->kind == Type::Int; }

std::string numericTypeName(Type* t) {
  const auto* scalar = scalarType(t);
  const std::string prefix = t->kind == Type::Vector ? "v" + std::to_string(t->n) : "";
  if (scalar->kind == Type::Int) return prefix + "i" + std::to_string(scalar->n);
  return prefix + (scalar->kind == Type::Half ? "f16" : "f32");
}

// airbc interns +0.0 as a Null constant.
bool isFloatBits(const Constant* c, float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  if (c->ck == Constant::Null) return bits == 0;
  return c->ck == Constant::FP && c->bits == bits;
}

// +0, -0 or null, or a composite of them.
bool isFloatZero(const Constant* c) {
  if (c->ck == Constant::Aggregate) return std::all_of(c->ops.begin(), c->ops.end(), isFloatZero);
  return isFloatBits(c, 0.0f) || isFloatBits(c, -0.0f);
}

uint32_t Translator::constU32(uint32_t id) const {
  // airbc interns zero as a Null constant.
  if (!isConstant(id) || consts_[id]->type->kind != Type::Int ||
      (consts_[id]->ck != Constant::Int && consts_[id]->ck != Constant::Null))
    fail("expected an integer constant, got %" + std::to_string(id));
  return uint32_t(consts_[id]->bits);
}

bool Translator::isConstFloat(uint32_t id, float f) const {
  if (!isConstant(id) || consts_[id]->type != f32_) return false;
  return isFloatBits(consts_[id], f);
}

void validateFastMathMask(uint32_t flags, bool hasDefault) {
  constexpr uint32_t transform = spv::FPFastMathModeAllowTransformMask;
  constexpr uint32_t contractAndReassoc = uint32_t(spv::FPFastMathModeAllowContractMask) | spv::FPFastMathModeAllowReassocMask;
  const uint32_t allowed = spv::FPFastMathModeNotNaNMask | spv::FPFastMathModeNotInfMask |
      spv::FPFastMathModeNSZMask | spv::FPFastMathModeAllowRecipMask | contractAndReassoc | transform |
      (hasDefault ? 0u : spv::FPFastMathModeFastMask);
  if ((flags & ~allowed) || ((flags & transform) && (flags & contractAndReassoc) != contractAndReassoc))
    fail("unsupported FPFastMathMode mask");
}

void Translator::decode() {
  if (count_ < 5 || words_[0] != spv::MagicNumber) fail("not SPIR-V");
  if (options_.halfPackingRounding != HalfPackingRounding::NearestEven &&
      options_.halfPackingRounding != HalfPackingRounding::TowardZero)
    fail("unsupported half packing rounding mode");
  uint32_t bound = words_[3];
  types_.resize(bound);
  decor_.resize(bound);
  consts_.resize(bound);
  vals_.resize(bound);
  ptrs_.resize(bound);
  stored_.resize(bound);
  labels_.resize(bound);
  varType_.resize(bound, kNone);
  for (size_t pos = 5; pos < count_;) {
    uint16_t wc = uint16_t(words_[pos] >> 16), op = uint16_t(words_[pos] & 0xFFFF);
    if (!wc || pos + wc > count_) fail("truncated instruction");
    insts_.push_back({words_ + pos, op, wc});
    pos += wc;
  }
  {
    uses_.assign(bound, 0);
    for (const Inst& in : insts_) {
      if (in.op == spv::OpDecorate || in.op == spv::OpMemberDecorate || in.op == spv::OpName) continue;
      for (unsigned k = 1; k < in.wc; ++k)
        if (in.w[k] < bound) ++uses_[in.w[k]];
    }
    for (uint32_t i = 0; i < bound; ++i)
      if (uses_[i]) --uses_[i];  // its own result id
  }

  std::vector<uint32_t> root(bound, kNone);  // access chain -> its root variable
  std::array<uint32_t, 3> localSizeIds{};
  std::vector<std::pair<uint32_t, uint32_t>> floatMathDefaults;
  uint32_t workgroupSizeId = kNone;
  size_t firstMemoryBarrier = 0;
  std::unordered_set<uint32_t> componentTargets;
  bool logicalGLSL450 = false;
  bool hasNonPrivateStorage = false;
  bool sampleRateShading = false;
  bool multipleWorkgroupSizes = false;
  bool usesNonUniformIndexing = false;
  bool seenFunction = false;
  bool usesDemote = false;
  FunctionBody* currentFunction = nullptr;
  for (size_t i = 0; i < insts_.size(); ++i) {
    const Inst& in = insts_[i];
    switch (in.op) {
      case spv::OpCapability: {
        uint32_t c = in.operand(0);
        // Some producers declare capabilities even when the module contains no type that can use them.
        if (c == spv::CapabilityRuntimeDescriptorArray) {
          if (std::none_of(insts_.begin(), insts_.end(),
                           [](const Inst& type) { return type.op == spv::OpTypeRuntimeArray; }))
            break;
        }
        const bool imageCapability = c == spv::CapabilityImage1D ||
                                     c == spv::CapabilitySampled1D ||
                                     c == spv::CapabilitySampledBuffer ||
                                     c == spv::CapabilityImageBuffer ||
                                     c == spv::CapabilityImageGatherExtended ||
                                     c == spv::CapabilitySampledCubeArray || c == spv::CapabilityImageCubeArray ||
                                     c == spv::CapabilityStorageImageExtendedFormats ||
                                     c == spv::CapabilityStorageImageMultisample ||
                                     c == spv::CapabilityStorageImageReadWithoutFormat ||
                                     c == spv::CapabilityStorageImageWriteWithoutFormat;
        const bool descriptorIndexing = c == spv::CapabilityUniformBufferArrayDynamicIndexing ||
                                        c == spv::CapabilityStorageBufferArrayDynamicIndexing ||
                                        c == spv::CapabilitySampledImageArrayDynamicIndexing ||
                                        c == spv::CapabilityStorageImageArrayDynamicIndexing;
        const bool nonUniformIndexing = c == spv::CapabilityShaderNonUniform ||
                                        c == spv::CapabilityUniformBufferArrayNonUniformIndexing ||
                                        c == spv::CapabilitySampledImageArrayNonUniformIndexing;
        usesNonUniformIndexing |= nonUniformIndexing;
        const bool variablePointers = c == spv::CapabilityVariablePointers ||
                                      c == spv::CapabilityVariablePointersStorageBuffer;
        variablePointers_ |= variablePointers;
        const bool narrowTypes = c == spv::CapabilityInt8 || c == spv::CapabilityFloat16 ||
                                 c == spv::CapabilityInt16 || c == spv::CapabilityStorageBuffer8BitAccess ||
                                 c == spv::CapabilityUniformAndStorageBuffer8BitAccess ||
                                 c == spv::CapabilityStorageBuffer16BitAccess ||
                                 c == spv::CapabilityUniformAndStorageBuffer16BitAccess ||
                                 c == spv::CapabilityStorageInputOutput16;
        // These capabilities can belong to another entry point. Legacy graphics
        // binding requirements are checked on the selected entry and its inputs.
        const bool fragmentInput = c == spv::CapabilityInputAttachment || c == spv::CapabilitySampleRateShading;
        const bool stencilExport = c == spv::CapabilityStencilExportEXT;
        sampleRateShading |= c == spv::CapabilitySampleRateShading;
        const bool directPixelInterlock = directGraphics() && c == spv::CapabilityFragmentShaderPixelInterlockEXT;
        const bool directClipDistance = directGraphics() &&
                                        (c == spv::CapabilityClipDistance || c == spv::CapabilityCullDistance);
        const bool valueCapability = c == spv::CapabilityDeviceGroup || c == spv::CapabilityDrawParameters ||
                                     c == spv::CapabilityMultiView ||
                                     c == spv::CapabilityReplicatedCompositesEXT || c == spv::CapabilityFMAKHR ||
                                     c == spv::CapabilityExpectAssumeKHR ||
                                     c == spv::CapabilityIntegerFunctions2INTEL ||
                                     c == spv::CapabilityDemoteToHelperInvocation ||
                                     c == spv::CapabilityVulkanMemoryModel ||
                                     c == spv::CapabilitySignedZeroInfNanPreserve ||
                                     c == spv::CapabilityFloatControls2;
        const bool subgroupCapability = c == spv::CapabilityGroupNonUniform ||
                                        c == spv::CapabilityGroupNonUniformVote ||
                                        c == spv::CapabilityGroupNonUniformBallot ||
                                        c == spv::CapabilityGroupNonUniformArithmetic ||
                                        c == spv::CapabilitySubgroupVoteKHR;
        if (subgroupCapability && (airVersion_ < mtlb::Version{2, 2} ||
            (c == spv::CapabilityGroupNonUniformArithmetic && !hasSimdGroupArithmetic())))
          fail("SIMD-group operations are unavailable on the selected Metal target");
        if (legacyAir() && !subgroupCapability && !fragmentInput && !directPixelInterlock && !directClipDistance && !stencilExport && !valueCapability && c != spv::CapabilityShader && c != spv::CapabilityDerivativeControl &&
            c != spv::CapabilityImageQuery && !imageCapability && !descriptorIndexing && !nonUniformIndexing && !narrowTypes && !variablePointers)
          fail("capability outside the legacy AIR subset: " + std::to_string(c));
        if (c != spv::CapabilityShader && c != spv::CapabilityDenormFlushToZero &&
            c != spv::CapabilityDerivativeControl && c != spv::CapabilityDemoteToHelperInvocation &&
            !fragmentInput && c != spv::CapabilityImageQuery && c != spv::CapabilityTessellation &&
            c != spv::CapabilityClipDistance &&
            c != spv::CapabilityCullDistance &&
            c != spv::CapabilityFragmentBarycentricKHR && c != spv::CapabilityFragmentShaderPixelInterlockEXT &&
            c != spv::CapabilityInterpolationFunction && !stencilExport &&
            !subgroupCapability && !valueCapability && !imageCapability && !descriptorIndexing && !nonUniformIndexing && !narrowTypes && !variablePointers)
          fail("capability " + std::to_string(c));
        if (c == spv::CapabilityFragmentShaderPixelInterlockEXT && !directPixelInterlock &&
            options_.graphics.rasterOrderedBuffer < 0)
          fail("pixel interlock requires graphics.rasterOrderedBuffer");
        break;
      }
      case spv::OpExtInstImport:
        if (!std::strcmp(reinterpret_cast<const char*>(in.w + 2), kSpirv2airExtSet))
          spirv2airExt_ = in.operand(0);
        else if (!std::strcmp(reinterpret_cast<const char*>(in.w + 2), "GLSL.std.450"))
          glslExt_ = in.operand(0);
        else
          fail("extended instruction set");
        break;
      case spv::OpEntryPoint: {
        if (entryId_ != kNone) fail("more than one entry point");
        model_ = spv::ExecutionModel(in.operand(0));
        entryId_ = in.operand(1);
        unsigned w = 3;  // the name: a nul-terminated string; skip to past the word holding the nul
        while (w < in.wc && (in.w[w] & 0xFF000000u) && (in.w[w] & 0xFF0000u) && (in.w[w] & 0xFF00u) &&
               (in.w[w] & 0xFFu))
          ++w;
        for (++w; w < in.wc; ++w) interface_.push_back(in.w[w]);
        break;
      }
      case spv::OpExecutionModeId:
        if (in.wc == 5 && in.operand(1) == spv::ExecutionModeFPFastMathDefault) {
          floatMathDefaults.emplace_back(in.operand(2), in.operand(3));
          explicitFloatMode_ = true;
          break;
        }
        if (in.wc != 6 || in.operand(1) != spv::ExecutionModeLocalSizeId)
          fail("unsupported ID-based execution mode");
        for (unsigned c = 0; c < 3; ++c) localSizeIds[c] = in.operand(2 + c);
        break;
      case spv::OpSpecConstantTrue: case spv::OpSpecConstantFalse: case spv::OpSpecConstant:
      case spv::OpSpecConstantComposite: case spv::OpSpecConstantOp:
      case spv::OpDecorationGroup: case spv::OpGroupDecorate: case spv::OpGroupMemberDecorate:
        fail("unsupported module instruction " + std::to_string(in.op));
      case spv::OpDecorateId:
        // CounterBuffer associates a resource with its counter. Explicit instructions perform the actual accesses.
        if (in.wc >= 3 && in.operand(1) == spv::DecorationCounterBuffer && in.wc != 4)
          fail("invalid CounterBuffer decoration");
        break;
      case spv::OpMemoryModel:
        logicalGLSL450 = in.operand(0) == spv::AddressingModelLogical && in.operand(1) == spv::MemoryModelGLSL450;
        localVulkanMemoryModel_ = in.operand(1) == spv::MemoryModelVulkan;
        if ((directFragmentResources() || localVulkanMemoryModel_) &&
            (in.operand(0) != spv::AddressingModelLogical ||
             (!localVulkanMemoryModel_ && in.operand(1) != spv::MemoryModelGLSL450)))
          fail("unsupported memory model");
        break;
      case spv::OpExecutionMode:
        switch (in.operand(1)) {
          case spv::ExecutionModeEarlyFragmentTests: earlyFragmentTests_ = true; break;
          case spv::ExecutionModeTriangles: patchDomain_ = PatchDomain::Triangle; break;
          case spv::ExecutionModeQuads: patchDomain_ = PatchDomain::Quad; break;
          case spv::ExecutionModeLocalSize:
            for (unsigned c = 0; c < 3; ++c) localSize_[c] = in.operand(2 + c);
            break;
          // Spacing and winding are Metal pipeline state; the caller must set them.
          case spv::ExecutionModeSpacingEqual:
          case spv::ExecutionModeSpacingFractionalEven:
          case spv::ExecutionModeSpacingFractionalOdd:
          case spv::ExecutionModeVertexOrderCw:
          case spv::ExecutionModeVertexOrderCcw:
          case spv::ExecutionModeOriginUpperLeft:
          case spv::ExecutionModeDepthReplacing:
            break;
          case spv::ExecutionModeStencilRefReplacingEXT:
            stencilRefReplacing_ = true;
            break;
          case spv::ExecutionModePixelInterlockOrderedEXT:
            directPixelInterlock_ = directGraphics();
            break;
          case spv::ExecutionModeDepthLess:
            depthQualifier_ = "air.less";
            break;
          case spv::ExecutionModeDepthGreater:
            depthQualifier_ = "air.greater";
            break;
          case spv::ExecutionModeSignedZeroInfNanPreserve:
            if (in.wc != 4 || (in.operand(2) != 16 && in.operand(2) != 32))
              fail("unsupported SignedZeroInfNanPreserve width");
            explicitFloatMode_ = true;
            break;
          case spv::ExecutionModeDenormFlushToZero: break;
          case spv::ExecutionModeIsolines:
            // Metal's tessellator has triangle and quad domains only.
            fail("execution mode " + std::to_string(in.operand(1)) + " (Isolines: Metal has no isoline domain)");
          default: fail("execution mode " + std::to_string(in.operand(1)));
        }
        break;
      case spv::OpDecorate: {
        Decorations& d = decor_[in.operand(0)];
        switch (in.operand(1)) {
          case spv::DecorationFPRoundingMode:
            d.unsupportedFPRounding = in.operand(2) != spv::FPRoundingModeRTE;
            break;
          case spv::DecorationFPFastMathMode:
            if (in.wc != 4) fail("malformed FPFastMathMode decoration");
            validateFastMathMask(in.operand(2), !floatMathDefaults.empty());
            // Fast-math flags allow relaxation. Keep decorated instructions strict
            // while preserving the existing behavior of undecorated instructions.
            d.noContraction = true;
            d.explicitMathMode = true;
            break;
          case spv::DecorationBuiltIn:
            d.builtin = in.operand(2);
            if (d.builtin == spv::BuiltInWorkgroupSize) {
              multipleWorkgroupSizes |= workgroupSizeId != kNone && workgroupSizeId != in.operand(0);
              workgroupSizeId = in.operand(0);
            }
            break;
          case spv::DecorationInputAttachmentIndex: d.attachment = in.operand(2); break;
          case spv::DecorationLocation: d.location = in.operand(2); break;
          case spv::DecorationIndex: d.colorIndex = in.operand(2); break;
          case spv::DecorationComponent:
            componentTargets.insert(in.operand(0));
            d.component = in.operand(2);
            break;
          case spv::DecorationBinding: d.binding = in.operand(2); break;
          case spv::DecorationDescriptorSet: d.set = in.operand(2); break;
          case spv::DecorationArrayStride: d.stride = in.operand(2); break;
          case spv::DecorationInvariant: d.invariant = true; break;
          case spv::DecorationCentroid: d.centroid = true; break;
          case spv::DecorationFlat: d.flat = true; break;
          case spv::DecorationNoPerspective: d.noperspective = true; break;
          case spv::DecorationSample:
            d.sample = true;
            break;
          case spv::DecorationBufferBlock:
            d.bufferBlock = true;
            break;
          case spv::DecorationNonWritable:
            d.nonWritable = true;
            break;
          case spv::DecorationCoherent: break;  // device atomics are coherent already (the ZPD counter)
          case spv::DecorationVolatile:
            if (volatileImage_ != kNone) fail("multiple Volatile variables are unsupported");
            volatileImage_ = in.operand(0);
            break;
          case spv::DecorationRestrict: case spv::DecorationAliased:
          case spv::DecorationBlock:
          case spv::DecorationNonUniform:  // Handle selection is per invocation without a uniformity assumption.
          case spv::DecorationRelaxedPrecision:  // Full 32-bit precision satisfies RelaxedPrecision.
            break;
          case spv::DecorationNonReadable: d.nonReadable = true; break;
          case spv::DecorationNoContraction:  // no `contract` flag is ever set; NoContraction only blocks the fmuladd below
            d.noContraction = true;
            break;
          default: fail("decoration " + std::to_string(in.operand(1)));
        }
        break;
      }
      case spv::OpMemberDecorate: {
        MemberDecorations& d = memberDecor_[in.operand(0)];
        uint32_t member = in.operand(1);
        if (d.offset.size() <= member) {
          d.offset.resize(member + 1, kNone);
          d.builtin.resize(member + 1, kNone);
          d.matrices.resize(member + 1);
        }
        switch (in.operand(2)) {
          case spv::DecorationInvariant: d.varyings[member].invariant = true; break;
          case spv::DecorationOffset: d.offset[member] = in.operand(3); break;
          case spv::DecorationMatrixStride: d.matrices[member].stride = in.operand(3); break;
          case spv::DecorationRowMajor: d.matrices[member].rowMajor = true; break;
          case spv::DecorationColMajor: d.matrices[member].rowMajor = false; break;
          case spv::DecorationRelaxedPrecision: break;
          case spv::DecorationBuiltIn: d.builtin[member] = in.operand(3); break;
          case spv::DecorationLocation: d.varyings[member].location = in.operand(3); break;
          case spv::DecorationComponent:
            componentTargets.insert(in.operand(0));
            d.varyings[member].component = in.operand(3);
            break;
          case spv::DecorationFlat: d.varyings[member].flat = true; break;
          case spv::DecorationNoPerspective: d.varyings[member].noperspective = true; break;
          case spv::DecorationCentroid: d.varyings[member].centroid = true; break;
          case spv::DecorationSample: d.varyings[member].sample = true; break;
          case spv::DecorationNonWritable:
            d.nonWritable = true;
            d.nonWritableMembers.insert(member);
            break;
          case spv::DecorationRestrict:
          case spv::DecorationCoherent:  // the ZPD counter: device-scope atomics are its only accesses
          case spv::DecorationNonReadable: break;
          default: fail("member decoration " + std::to_string(in.operand(2)));
        }
        break;
      }
      case spv::OpTypeVoid: case spv::OpTypeBool: case spv::OpTypeInt: case spv::OpTypeFloat:
      case spv::OpTypeVector: case spv::OpTypeMatrix:
      case spv::OpTypeArray: case spv::OpTypeRuntimeArray: case spv::OpTypeStruct:
      case spv::OpTypePointer: case spv::OpTypeFunction: case spv::OpTypeImage: case spv::OpTypeSampler:
      case spv::OpTypeSampledImage:
        declareType(in);
        break;
      case spv::OpConstant: case spv::OpConstantTrue: case spv::OpConstantFalse: case spv::OpConstantComposite:
      case spv::OpConstantNull: case spv::OpConstantCompositeReplicateEXT:
      case spv::OpSpecConstantCompositeReplicateEXT:
        declareConstant(in);
        break;
      case spv::OpUndef:  // module scope (spirv-opt hoists them there); function scope is translated in place
        if (!seenFunction) {
          const uint32_t id = in.operand(1);
          if (type(in.operand(0)).op == spv::OpTypePointer) varType_[id] = in.operand(0);
          const auto native = preparedFunctionConstants_.find(id);
          if (native != preparedFunctionConstants_.end()) {
            Type* t = llvmType(in.operand(0));
            FunctionConstantType kind;
            if (t == i1_) kind = FunctionConstantType::Bool;
            else if (t == f32_) kind = FunctionConstantType::Float32;
            else if (t == i32_)
              kind = type(in.operand(0)).isSigned ? FunctionConstantType::Int32 : FunctionConstantType::UInt32;
            else
              fail("unsupported Metal function constant type for SpecId " + std::to_string(native->second.specId));
            scalarFunctionConstants_.emplace(id, ScalarFunctionConstant{t, kind, native->second});
            break;
          }
          consts_[in.operand(1)] = m_.constUndef(llvmType(in.operand(0)));
          vals_[in.operand(1)] = consts_[in.operand(1)];
          if (type(in.operand(0)).op == spv::OpTypePointer) varType_[in.operand(1)] = in.operand(0);
        }
        break;
      case spv::OpDPdxFine: case spv::OpDPdyFine: case spv::OpFwidthFine:
        needsFineDerivatives_ = true;
        break;
      case spv::OpVariable:
        varType_[in.operand(1)] = in.operand(0);
        if (!seenFunction) {
          uint32_t id = in.operand(1);
          const uint32_t storage = in.operand(2);
          hasNonPrivateStorage |= storage != spv::StorageClassPrivate && storage != spv::StorageClassInput;
          if (localVulkanMemoryModel_ && storage != spv::StorageClassPrivate &&
              storage != spv::StorageClassInput && storage != spv::StorageClassOutput)
            fail("Vulkan memory model with shared memory or resources");
          globals_.push_back(id);
          if (in.wc > 4) {
            varInit_[id] = in.operand(3);
            if (storage == spv::StorageClassOutput) stored_[id] = true;
          }
        }
        break;
      case spv::OpFunction: {
        if (currentFunction) fail("nested SPIR-V function");
        auto [function, inserted] = functions_.try_emplace(in.operand(1));
        if (!inserted) fail("duplicate SPIR-V function");
        currentFunction = &function->second;
        currentFunction->begin = i;
        seenFunction = true;
        break;
      }
      case spv::OpFunctionEnd:
        if (!currentFunction) fail("unexpected OpFunctionEnd");
        currentFunction->end = i;
        currentFunction = nullptr;
        break;
      case spv::OpFunctionCall:
        // When a call is retained, the callee may write through pointer arguments.
        for (unsigned w = 4; w < in.wc; ++w) {
          const uint32_t id = in.w[w];
          if (id < bound) stored_[root[id] == kNone ? id : root[id]] = true;
        }
        break;
      case spv::OpDemoteToHelperInvocation:
        usesDemote = true;
        break;
      case spv::OpMemoryBarrier:
        if (!firstMemoryBarrier) firstMemoryBarrier = i;
        break;
      case spv::OpArrayLength: usesArrayLength_ = true; break;
      case spv::OpImageSampleDrefImplicitLod:
      case spv::OpImageSampleDrefExplicitLod:
      case spv::OpImageSampleProjDrefImplicitLod:
      case spv::OpImageSampleProjDrefExplicitLod:
      case spv::OpImageDrefGather:
        depthComparisons_.push_back(in.operand(2));
        break;
      case spv::OpLabel:
        if (in.operand(0) < bound) labels_[in.operand(0)] = true;
        break;
      case spv::OpAccessChain:
      case spv::OpInBoundsAccessChain: {
        uint32_t base = in.operand(2);
        root[in.operand(1)] = root[base] != kNone ? root[base] : base;
        break;
      }
      case spv::OpCopyObject: case spv::OpCopyLogical:
        root[in.operand(1)] = root[in.operand(2)] == kNone ? in.operand(2) : root[in.operand(2)];
        break;
      case spv::OpStore: case spv::OpCopyMemory: {
        uint32_t p = in.operand(0);
        stored_[root[p] != kNone ? root[p] : p] = true;
        break;
      }
      case spv::OpExtInst:  // modf and frexp with a pointer write the whole part through it
        if (in.operand(2) != glslExt_) break;
        if (in.wc > 6 && (in.w[4] == GLSLstd450Modf || in.w[4] == GLSLstd450Frexp)) {
          uint32_t p = in.w[6];
          stored_[root[p] != kNone ? root[p] : p] = true;
        } else if (in.wc > 5 && in.w[4] >= GLSLstd450InterpolateAtCentroid &&
                   in.w[4] <= GLSLstd450InterpolateAtOffset) {
          uint32_t p = in.w[5];
          if (p < bound) pulled_.emplace(root[p] != kNone ? root[p] : p, false);
        }
        break;
      default: break;
    }
  }
  // A pulled input reads its declared interpolation only where something loads it (or may, through a copy).
  if (!pulled_.empty())
    for (const Inst& in : insts_) {
      uint32_t p = in.op == spv::OpLoad || in.op == spv::OpCopyObject || in.op == spv::OpCopyLogical ? in.operand(2)
                   : in.op == spv::OpCopyMemory                                                      ? in.operand(1)
                                                                                                     : kNone;
      if (p == kNone || p >= bound) continue;
      if (auto it = pulled_.find(root[p] != kNone ? root[p] : p); it != pulled_.end()) it->second = true;
    }
  const auto entry = functions_.find(entryId_);
  if (currentFunction || entry == functions_.end() || !entry->second.end) fail("no entry point");
  functionBegin_ = entry->second.begin;
  functionEnd_ = entry->second.end;
  if (directResources() && !globals_.empty()) {
    std::vector<bool> used(bound);
    if (!detail::collectUsedInterfaceIds(words_, count_, used))
      fail("could not determine the active SPIR-V interface");
    globals_.erase(std::remove_if(globals_.begin(), globals_.end(), [&](uint32_t id) {
      const auto storage = type(varType_[id]).storage;
      const bool interface = storage == spv::StorageClassInput || storage == spv::StorageClassOutput ||
                             storage == spv::StorageClassUniform || storage == spv::StorageClassUniformConstant ||
                             storage == spv::StorageClassStorageBuffer || storage == spv::StorageClassPushConstant;
      return interface && !used[id] && (storage != spv::StorageClassOutput || !varInit_.count(id));
    }), globals_.end());
  }
  if (!directGraphics() && !componentTargets.empty()) {
    // A discarded interface block can leave its type and member decorations behind.
    std::function<bool(uint32_t)> hasComponent = [&](uint32_t id) {
      if (componentTargets.count(id)) return true;
      const auto& t = type(id);
      if (t.op == spv::OpTypeArray) return hasComponent(t.elem);
      return std::any_of(t.members.begin(), t.members.end(), hasComponent);
    };
    for (uint32_t var : globals_) {
      const auto& pointer = type(varType_[var]);
      if ((pointer.storage == spv::StorageClassInput || pointer.storage == spv::StorageClassOutput) &&
          (componentTargets.count(var) || hasComponent(pointer.elem)))
        fail("Component requires direct graphics bindings");
    }
  }
  if (functions_.size() > 1) {
    if (options_.inlineFunctions) fail("more than one function after inlining");
    if (usesDemote) fail("retained functions with OpDemoteToHelperInvocation are unsupported");
  }
  for (const auto& [target, flags] : floatMathDefaults) {
    const auto& scalar = type(target);
    if (scalar.op != spv::OpTypeFloat || (scalar.count != 16 && scalar.count != 32))
      fail("unsupported FPFastMathDefault type");
    validateFastMathMask(constU32(flags), true);
  }
  if (variablePointers_ && !directResources())
    fail("variable pointers require direct graphics bindings");
  if (usesNonUniformIndexing && !directResources())
    fail("non-uniform descriptor indexing requires direct resource bindings");
  if (model_ != spv::ExecutionModelVertex && model_ != spv::ExecutionModelFragment &&
      model_ != spv::ExecutionModelTessellationEvaluation && model_ != spv::ExecutionModelGLCompute)
    fail("execution model " + std::to_string(model_));
  if (volatileImage_ != kNone && (!logicalGLSL450 || !isObservableVolatileImageRead(root)))
    fail("Volatile requires one observable storage image read in a straight-line compute entry");
  if (directPixelInterlock_) {
    if (model_ != spv::ExecutionModelFragment || sampleRateShading || variablePointers_)
      fail("direct pixel interlock requires a pixel-rate fragment shader without variable pointers");
    collectRasterOrderedBuffers(root);
  }
  if ((model_ == spv::ExecutionModelTessellationEvaluation) != (patchDomain_ != PatchDomain::None))
    fail("tessellation domain");
  if (compute()) {
    if (multipleWorkgroupSizes) fail("ambiguous WorkgroupSize built-in");
    // Vulkan gives WorkgroupSize precedence over both LocalSize and LocalSizeId.
    if (workgroupSizeId != kNone) {
      if (!isConstant(workgroupSizeId)) fail("WorkgroupSize must be constant");
      const auto* size = consts_[workgroupSizeId];
      if (size->ck != Constant::Aggregate || size->ops.size() != 3) fail("invalid WorkgroupSize constant");
      for (unsigned c = 0; c < 3; ++c)
        if (!constU32(size->ops[c], localSize_[c])) fail("invalid WorkgroupSize component");
    } else if (localSizeIds[0]) {
      for (unsigned c = 0; c < 3; ++c) localSize_[c] = constU32(localSizeIds[c]);
    }
    if (std::find(localSize_.begin(), localSize_.end(), 0) != localSize_.end()) fail("invalid zero workgroup dimension");
    if (logicalGLSL450 && firstMemoryBarrier) {
      resourceFreeFences_ = !hasNonPrivateStorage && !variablePointers_;
      if (!resourceFreeFences_) checkEntryFence(firstMemoryBarrier, root);
    }
  }
}

bool Translator::isObservableVolatileImageRead(const std::vector<uint32_t>& pointerRoots) const {
  if (!compute() || functions_.size() != 1 || volatileImage_ >= varType_.size() ||
      varType_[volatileImage_] == kNone) return false;
  const auto& pointer = type(varType_[volatileImage_]);
  if (pointer.storage != spv::StorageClassUniformConstant || !type(pointer.elem).storageImage ||
      decor_[volatileImage_].nonReadable) return false;

  // The entire entry point has one read and its dependent store. There is no control flow or other
  // memory access that could let the compiler drop, merge, or duplicate the read.
  uint32_t imageHandle = kNone, texel = kNone;
  bool sawLabel = false, wroteResult = false;
  for (size_t i = functionBegin_ + 1; i < functionEnd_; ++i) {
    const auto& in = insts_[i];
    switch (in.op) {
      case spv::OpLine: case spv::OpNoLine: case spv::OpNop: break;
      case spv::OpLabel:
        if (sawLabel) return false;
        sawLabel = true;
        break;
      case spv::OpLoad:
        if (in.wc != 4 || in.operand(2) != volatileImage_ || imageHandle != kNone) return false;
        imageHandle = in.operand(1);
        break;
      case spv::OpImageRead:
        if (imageHandle == kNone || in.operand(2) != imageHandle || texel != kNone) return false;
        texel = in.operand(1);
        break;
      case spv::OpCompositeExtract:
      case spv::OpCopyObject:
        if (texel == kNone || in.operand(2) != texel) return false;
        texel = in.operand(1);
        break;
      case spv::OpAccessChain: case spv::OpInBoundsAccessChain:
        if (in.wc < 4 || !std::all_of(in.w + 4, in.w + in.wc, [&](uint32_t id) { return isConstant(id); }))
          return false;
        break;
      case spv::OpStore: {
        if (in.wc != 3 || texel == kNone || in.operand(1) != texel || wroteResult) return false;
        const uint32_t address = in.operand(0);
        if (address >= pointerRoots.size()) return false;
        const uint32_t root = pointerRoots[address] == kNone ? address : pointerRoots[address];
        if (root >= varType_.size() || varType_[root] == kNone) return false;
        const auto& output = type(varType_[root]);
        if (output.storage != spv::StorageClassStorageBuffer &&
            !(output.storage == spv::StorageClassUniform && decor_[output.elem].bufferBlock)) return false;
        wroteResult = true;
        break;
      }
      case spv::OpReturn: break;
      default: return false;
    }
  }
  return sawLabel && wroteResult;
}

bool isAtomicOp(uint16_t op) {
  return (op >= spv::OpAtomicLoad && op <= spv::OpAtomicXor) || op == spv::OpAtomicFlagTestAndSet ||
         op == spv::OpAtomicFlagClear || op == spv::OpAtomicFAddEXT || op == spv::OpAtomicFMinEXT ||
         op == spv::OpAtomicFMaxEXT;
}

void Translator::collectRasterOrderedBuffers(const std::vector<uint32_t>& pointerRoots) {
  std::set<uint32_t> storageBuffers;
  for (uint32_t var : globals_) {
    const SType& ptr = type(varType_[var]);
    if (ptr.storage == spv::StorageClassInput || ptr.storage == spv::StorageClassOutput ||
        ptr.storage == spv::StorageClassPrivate) continue;
    const bool storageBuffer = ptr.storage == spv::StorageClassStorageBuffer ||
        (ptr.storage == spv::StorageClassUniform && decor_[ptr.elem].bufferBlock);
    if (!storageBuffer || type(ptr.elem).op != spv::OpTypeStruct)
      fail("direct pixel interlock requires storage buffer resources");
    storageBuffers.insert(var);
  }

  std::set<uint32_t> buffersOutsideRegion;
  bool label = false, began = false, ended = false, returned = false;
  auto recordAccess = [&](uint32_t pointer) {
    const uint32_t root = pointerRoots[pointer] == kNone ? pointer : pointerRoots[pointer];
    if (!storageBuffers.count(root)) return;
    (began && !ended ? rasterOrderedBuffers_ : buffersOutsideRegion).insert(root);
  };

  for (size_t i = functionBegin_ + 1; i < functionEnd_; ++i) {
    const Inst& in = insts_[i];
    const auto op = in.op;
    if (op == spv::OpLine || op == spv::OpNoLine || op == spv::OpNop) continue;
    if (op == spv::OpLabel && !label) { label = true; continue; }
    if (label && !began && op == spv::OpVariable) continue;
    if (label && !began && op == spv::OpBeginInvocationInterlockEXT) { began = true; continue; }
    if (began && !ended && op == spv::OpEndInvocationInterlockEXT) { ended = true; continue; }
    if (ended && !returned && op == spv::OpReturn) { returned = true; continue; }
    if (!label || returned || op == spv::OpLabel || op == spv::OpBeginInvocationInterlockEXT ||
        op == spv::OpEndInvocationInterlockEXT || op == spv::OpKill || op == spv::OpTerminateInvocation ||
        op == spv::OpDemoteToHelperInvocation || op == spv::OpReturn || op == spv::OpFunctionCall ||
        op == spv::OpMemoryBarrier || op == spv::OpControlBarrier || isAtomicOp(op))
      fail("direct pixel interlock requires one entry block with a single straight-line region");

    switch (op) {
      case spv::OpLoad: recordAccess(in.operand(2)); break;
      case spv::OpStore: recordAccess(in.operand(0)); break;
      case spv::OpCopyMemory:
        recordAccess(in.operand(0));
        recordAccess(in.operand(1));
        break;
      case spv::OpExtInst:
        if (in.operand(2) == glslExt_ && in.wc > 6 && (in.w[4] == GLSLstd450Modf || in.w[4] == GLSLstd450Frexp))
          recordAccess(in.w[6]);
        break;
      default: break;
    }
  }
  if (!returned) fail("incomplete direct pixel interlock region");

  // Metal orders every access through an annotated argument, so a buffer cannot straddle the region.
  for (uint32_t var : rasterOrderedBuffers_)
    if (buffersOutsideRegion.count(var)) fail("storage buffer accessed both inside and outside pixel interlock");
}

void Translator::checkEntryFence(size_t index, const std::vector<uint32_t>& root) {
  if (variablePointers_ || localSize_ != std::array<uint32_t, 3>{1, 1, 1} ||
      index < functionBegin_ + 3 || index >= functionEnd_) return;
  const Inst& control = insts_[index - 1];
  const Inst& fence = insts_[index];
  if (control.op != spv::OpControlBarrier || control.wc != 4 || fence.wc != 3) return;

  const uint32_t scope = constU32(fence.operand(0));
  const uint32_t semantics = constU32(fence.operand(1));
  if ((scope != spv::ScopeDevice && scope != spv::ScopeWorkgroup) ||
      (semantics & kWorkgroupFence) != kWorkgroupFence || (semantics & ~kGLSLFenceSemantics) ||
      constU32(control.operand(0)) != spv::ScopeWorkgroup ||
      constU32(control.operand(1)) != spv::ScopeWorkgroup ||
      constU32(control.operand(2)) != kWorkgroupFence) return;

  // A workgroup-local initialization before the first barrier produces no device-memory
  // effects to publish. With one invocation per workgroup and no atomic or coherent
  // accesses, the following fence cannot synchronize with another invocation.
  for (const Inst& in : insts_) {
    if (isAtomicOp(in.op)) return;
    if ((in.op == spv::OpLoad && in.wc > 4 && (in.operand(3) & spv::MemoryAccessVolatileMask)) ||
        (in.op == spv::OpStore && in.wc > 3 && (in.operand(2) & spv::MemoryAccessVolatileMask))) return;
    if (in.op == spv::OpCopyMemory && in.wc > 3) {
      const auto [target, source] = copyMemoryMasks(in, words_[1]);
      if ((target | source) & spv::MemoryAccessVolatileMask) return;
    }
    if (in.op == spv::OpDecorate || in.op == spv::OpMemberDecorate) {
      const auto decoration = in.operand(in.op == spv::OpDecorate ? 1 : 2);
      if (decoration == spv::DecorationCoherent || decoration == spv::DecorationVolatile) return;
    }
  }
  bool sawLabel = false;
  for (size_t i = functionBegin_ + 1; i + 1 < index; ++i) {
    const Inst& in = insts_[i];
    switch (in.op) {
      case spv::OpLabel:
        if (sawLabel) return;
        sawLabel = true;
        break;
      case spv::OpVariable: case spv::OpAccessChain: case spv::OpInBoundsAccessChain:
      case spv::OpNop: case spv::OpLine: case spv::OpNoLine:
        break;
      case spv::OpStore: {
        if (in.wc != 3) return;
        uint32_t pointer = in.operand(0);
        if (pointer >= root.size()) return;
        if (root[pointer] != kNone) pointer = root[pointer];
        if (pointer >= varType_.size() || varType_[pointer] == kNone) return;
        const auto storage = type(varType_[pointer]).storage;
        if (storage != spv::StorageClassWorkgroup && storage != spv::StorageClassFunction &&
            storage != spv::StorageClassPrivate) return;
        break;
      }
      default: return;
    }
  }
  if (sawLabel) redundantEntryFence_ = fence.w;
}

// AIR boolean vectors work in SSA. Threadgroup memory needs addressable lanes,
// which Apple emits as i16. Use the same width for pointers into those vectors.
Type* Translator::workgroupStorageType(Type* valueType) {
  if (valueType == i1_) return i16_;
  if (valueType->kind == Type::Vector && valueType->elem == i1_)
    return m_.vecTy(i16_, valueType->n);
  if (valueType->kind == Type::Array)
    return m_.arrayTy(workgroupStorageType(valueType->elem), valueType->n);
  if (valueType->kind == Type::Struct) {
    std::vector<Type*> members;
    members.reserve(valueType->elems.size());
    for (Type* member : valueType->elems) members.push_back(workgroupStorageType(member));
    return m_.literalStructTy(std::move(members), valueType->packed);
  }
  return valueType;
}

void Translator::declareType(const Inst& in) {
  uint32_t id = in.operand(0);
  SType& t = types_[id];
  t.op = in.op;
  switch (in.op) {
    case spv::OpTypeVoid: t.llvm = m_.voidTy(); break;
    case spv::OpTypeBool: t.llvm = i1_; break;
    case spv::OpTypeInt:
      t.count = in.operand(1);
      t.isSigned = in.operand(2) != 0;
      if (t.count != 8 && t.count != 16 && t.count != 32) fail("int width " + std::to_string(t.count));
      t.llvm = m_.intTy(t.count);
      break;
    case spv::OpTypeFloat:
      t.count = in.operand(1);
      if (t.count != 16 && t.count != 32) fail("float width " + std::to_string(t.count));
      t.llvm = t.count == 16 ? f16_ : f32_;
      break;
    case spv::OpTypeVector:
      t.elem = in.operand(1);
      t.count = in.operand(2);
      t.llvm = m_.vecTy(llvmType(t.elem), t.count);
      break;
    case spv::OpTypeMatrix:
      t.elem = in.operand(1);
      t.count = in.operand(2);
      t.llvm = m_.arrayTy(llvmType(t.elem), t.count);
      break;
    case spv::OpTypeArray:
      t.elem = in.operand(1);
      t.count = constU32(in.operand(2));
      if (Type* e = type(t.elem).llvm) t.llvm = m_.arrayTy(e, t.count);
      break;
    case spv::OpTypeRuntimeArray: t.elem = in.operand(1); break;
    case spv::OpTypeStruct: {
      std::vector<Type*> elems;
      bool representable = true;
      for (unsigned w = 2; w < in.wc; ++w) {
        t.members.push_back(in.w[w]);
        Type* e = type(in.w[w]).llvm;
        representable = representable && e;
        elems.push_back(e);
      }
      if (representable) t.llvm = m_.literalStructTy(elems);
      break;
    }
    case spv::OpTypePointer:
      t.storage = in.operand(1);
      t.elem = in.operand(2);
      if (variablePointers_) {
        switch (t.storage) {
          case spv::StorageClassStorageBuffer:
            t.llvm = m_.ptrTy(i8_, 1);
            break;
          case spv::StorageClassWorkgroup:
          case spv::StorageClassPrivate:
          case spv::StorageClassFunction:
          case spv::StorageClassInput:
            if (Type* pointee = type(t.elem).llvm)
              t.llvm = t.storage == spv::StorageClassWorkgroup ? m_.ptrTy(workgroupStorageType(pointee), 3)
                                                               : m_.ptrTy(pointee, 0);
            break;
        }
      }
      break;
    case spv::OpTypeFunction: break;
    case spv::OpTypeImage: {
      t.elem = in.operand(1);
      t.dim = spv::Dim(in.operand(2));
      t.imageFormat = spv::ImageFormat(in.operand(7));
      t.imageDepth = uint8_t(in.operand(3));
      t.imageSampled = uint8_t(in.operand(6));
      t.depth = t.imageDepth == 1 && t.imageFormat == spv::ImageFormatUnknown;
      t.arrayed = in.operand(4) != 0;
      t.multisampled = in.operand(5) != 0;
      t.storageImage = t.imageSampled == 2 && t.dim != spv::DimSubpassData;
      break;
    }
    case spv::OpTypeSampler: break;
    case spv::OpTypeSampledImage: t.elem = in.operand(1); break;
  }
}

void Translator::validateImageType(const SType& t) {
  const auto& texel = type(t.elem);
  if (texel.count != 32) fail("non-32-bit image component type");
  const auto component = texel.op;
  const bool direct = directResources();
  if (t.dim == spv::DimSubpassData) {
    if (t.arrayed || t.imageDepth != 0 ||
        t.imageSampled != 2 || t.imageFormat != spv::ImageFormatUnknown)
      fail("input attachment must be non-arrayed SubpassData");
    if (model_ != spv::ExecutionModelFragment) fail("input attachments require the fragment stage");
    if (component != spv::OpTypeFloat && (!direct || component != spv::OpTypeInt))
      fail("input attachment component type");
    return;
  }
  if (t.dim == spv::DimBuffer) {
    if (!direct || t.depth ||
        t.arrayed || t.multisampled || (t.imageSampled != 1 && !t.storageImage))
      fail("texel buffers require direct bindings and a non-arrayed Buffer image");
    hasPackedStorageTexelBuffers_ |= t.storageImage;
    if (t.storageImage && t.imageFormat == spv::ImageFormatUnknown)
      fail("storage texel buffer requires a declared format");
    if (component != spv::OpTypeFloat && component != spv::OpTypeInt)
      fail("texel buffer component type");
    return;
  }
  if (t.storageImage) {
    if (!direct) fail("storage images require direct Metal bindings");
    const bool supportedDimension = t.dim == spv::Dim2D || t.dim == spv::DimCube ||
        (!t.arrayed && (t.dim == spv::Dim1D || t.dim == spv::Dim3D));
    if (t.imageDepth == 1 || !supportedDimension || (t.multisampled && (t.dim != spv::Dim2D || t.arrayed)))
      fail("unsupported storage image dimension, depth or sample count");
    if (component != spv::OpTypeFloat && component != spv::OpTypeInt)
      fail("storage image component type");
    return;
  }
  if (t.depth) {
    if (!direct ||
        (t.dim != spv::Dim2D && t.dim != spv::DimCube) || t.multisampled || t.imageSampled != 1 ||
        component != spv::OpTypeFloat)
      fail("depth sampling requires a directly bound, non-multisampled 2D or cube float image");
    return;
  }
  if (t.multisampled) {
    if (!direct || t.dim != spv::Dim2D || t.arrayed || t.imageSampled != 1)
      fail("multisampled images require a directly bound, non-arrayed sampled 2D image");
    if (component != spv::OpTypeFloat && component != spv::OpTypeInt) fail("image sampled type");
    return;
  }
  if (component != spv::OpTypeFloat && (!direct || component != spv::OpTypeInt))
    fail("non-float image");
  if (direct && t.imageSampled != 1)
    fail("unsupported sampled image");
  if (t.dim != spv::Dim2D && t.dim != spv::DimCube &&
      !((t.dim == spv::Dim3D || (direct && t.dim == spv::Dim1D)) && !t.arrayed))
    fail("image dimension " + std::to_string(t.dim) + (t.arrayed ? " arrayed" : ""));
}

void Translator::declareConstant(const Inst& in) {
  uint32_t ty = in.operand(0), id = in.operand(1);
  Type* t = llvmType(ty);
  Constant* c = nullptr;
  switch (in.op) {
    case spv::OpConstant:
      c = t->kind == Type::Int ? m_.constInt(t, int32_t(in.operand(2)))
                              : m_.constFPBits(t, t == f16_ ? uint16_t(in.operand(2)) : in.operand(2));
      break;
    case spv::OpConstantTrue: c = m_.constInt(i1_, 1); break;
    case spv::OpConstantFalse: c = m_.constInt(i1_, 0); break;
    case spv::OpConstantNull:
      c = m_.constNull(t);
      if (type(ty).op == spv::OpTypePointer) varType_[id] = ty;
      break;
    case spv::OpConstantCompositeReplicateEXT:
    case spv::OpSpecConstantCompositeReplicateEXT: {
      // Older SPIRV-Tools freezes the scalar operand without converting the replicated composite.
      if (!isConstant(in.operand(2))) fail("replicated composite constant operand");
      const size_t elements = t->kind == Type::Struct ? t->elems.size() : t->n;
      c = m_.constAggregate(t, std::vector<Constant*>(elements, consts_[in.operand(2)]));
      break;
    }
    case spv::OpConstantComposite: {
      std::vector<Constant*> ops;
      for (unsigned w = 3; w < in.wc; ++w) {
        if (!isConstant(in.w[w])) fail("composite constant operand");
        ops.push_back(consts_[in.w[w]]);
      }
      c = m_.constAggregate(t, ops);
      break;
    }
  }
  consts_[id] = c;
  vals_[id] = c;
}

// ---------------------------------------------------------------- signature

unsigned Translator::addArg(Type* t, std::vector<Metadata*> md) {
  argTypes_.push_back(t);
  argMD_.push_back(std::move(md));
  return unsigned(argTypes_.size() - 1);
}

void Translator::flattenVarying(StageVaryings& varyings, uint32_t variable, uint32_t typeId, uint32_t& location,
                                std::vector<uint32_t>& indices, const Decorations& qualifiers) {
  const SType& t = type(typeId);
  if (t.op == spv::OpTypeStruct) {
    const auto layout = memberDecor_.find(typeId);
    for (uint32_t i = 0; i < t.members.size(); ++i) {
      Decorations member = qualifiers;
      uint32_t explicitLocation = kNone;
      if (layout != memberDecor_.end()) {
        const auto& annotations = layout->second;
        if (i < annotations.builtin.size() && annotations.builtin[i] != kNone)
          fail("built-in member in a user interface block");
        if (const auto it = annotations.varyings.find(i); it != annotations.varyings.end()) {
          explicitLocation = it->second.location;
          member.component = it->second.component;
          member.flat |= it->second.flat;
          member.noperspective |= it->second.noperspective;
          member.centroid |= it->second.centroid;
          member.sample |= it->second.sample;
        }
      }
      indices.push_back(i);
      // Block members with their own Location each start at that location. A Location on the variable
      // assigns consecutive locations in declaration order instead.
      if (explicitLocation != kNone)
        flattenVarying(varyings, variable, t.members[i], explicitLocation, indices, member);
      else
        flattenVarying(varyings, variable, t.members[i], location, indices, member);
      indices.pop_back();
    }
    return;
  }
  if (t.op == spv::OpTypeArray || t.op == spv::OpTypeMatrix) {
    if (t.count > 32) fail("interface array exceeds 32 elements");
    for (uint32_t i = 0; i < t.count; ++i) {
      indices.push_back(i);
      flattenVarying(varyings, variable, t.elem, location, indices, qualifiers);
      indices.pop_back();
    }
    return;
  }
  if (location == kNone) fail("interface varying without Location");
  addVarying(varyings, location++, {variable, typeId, indices, qualifiers});
}

void Translator::addVaryings(StageVaryings& varyings, uint32_t variable, bool flatten) {
  const Decorations& qualifiers = decor_[variable];
  const SType& pointer = type(varType_[variable]);
  const uint32_t typeId = pointer.elem;
  if (flatten) {
    const uint16_t op = type(typeId).op;
    if (pointer.storage == spv::StorageClassInput &&
        (op == spv::OpTypeStruct || op == spv::OpTypeArray || op == spv::OpTypeMatrix))
      compositeInputArgs_.try_emplace(variable);
    auto location = qualifiers.location;
    std::vector<uint32_t> indices;
    flattenVarying(varyings, variable, typeId, location, indices, qualifiers);
  } else {
    addVarying(varyings, qualifiers.location, {variable, typeId, {}, qualifiers});
  }
}

void Translator::addVarying(StageVaryings& varyings, uint32_t location, StageVarying varying) {
  Type* t = llvmType(varying.type);
  if (!isFloatVector(t) && !isIntVector(t)) fail("interface varying type");
  const unsigned component = varying.qualifiers.component;
  const unsigned width = varyingWidth(t);
  if (component >= 4 || width > 4 - component) fail("interface component exceeds Location");
  auto& list = varyings[location];
  auto next = std::lower_bound(list.begin(), list.end(), component, [](const StageVarying& other, unsigned value) {
    return other.qualifiers.component < value;
  });
  if (next != list.end() && component + width > next->qualifiers.component)
    fail("overlapping interface components");
  if (next != list.begin()) {
    const auto& previous = *std::prev(next);
    if (previous.qualifiers.component + varyingWidth(llvmType(previous.type)) > component)
      fail("overlapping interface components");
  }
  list.insert(next, std::move(varying));
}

Type* Translator::packedVaryingType(const std::vector<StageVarying>& varyings) {
  const auto& first = varyings.front();
  if (varyings.size() == 1 && first.qualifiers.component == 0) return llvmType(first.type);
  const auto scalarName = varyingTypeName(first.type, 1);
  for (const auto& varying : varyings)
    if (varyingTypeName(varying.type, 1) != scalarName) fail("incompatible component types at one Metal location");
  const auto& last = varyings.back();
  return m_.vecTy(scalarType(llvmType(first.type)), last.qualifiers.component + varyingWidth(llvmType(last.type)));
}

bool Translator::writesVertexPosition() const {
  // Each entry points either to Position itself or to a block member carrying Position.
  std::map<uint32_t, uint32_t> pointers;
  for (uint32_t var : globals_) {
    const auto& ptr = type(varType_[var]);
    if (ptr.storage != spv::StorageClassOutput) continue;
    if (decor_[var].builtin == spv::BuiltInPosition) {
      pointers.emplace(var, kNone);
    } else if (const auto layout = memberDecor_.find(ptr.elem); layout != memberDecor_.end()) {
      const auto& builtins = layout->second.builtin;
      const auto position = std::find(builtins.begin(), builtins.end(), spv::BuiltInPosition);
      if (position == builtins.end()) continue;
      pointers.emplace(var, uint32_t(position - builtins.begin()));
    } else {
      continue;
    }
    if (varInit_.count(var)) return true;
  }
  if (pointers.empty()) return false;
  for (const auto& in : insts_) {
    switch (in.op) {
      case spv::OpCopyObject:
      case spv::OpCopyLogical:
      case spv::OpAccessChain:
      case spv::OpInBoundsAccessChain: {
        const auto source = pointers.find(in.operand(2));
        if (source == pointers.end()) break;
        const bool chain = in.op == spv::OpAccessChain || in.op == spv::OpInBoundsAccessChain;
        if (!chain || in.wc == 4 || source->second == kNone)
          pointers.emplace(in.operand(1), source->second);
        else if (source->second == constU32(in.operand(3)))
          pointers.emplace(in.operand(1), kNone);
        break;
      }
      case spv::OpStore:
      case spv::OpCopyMemory:
        if (pointers.count(in.operand(0))) return true;
        break;
      case spv::OpExtInst:
        if (in.wc > 6 && glslExt_ != kNone && in.operand(2) == glslExt_ &&
            (in.operand(3) == GLSLstd450Modf || in.operand(3) == GLSLstd450Frexp) &&
            pointers.count(in.operand(5))) return true;
        break;
      default:
        break;
    }
  }
  return false;
}

unsigned Translator::clipDistanceCount(uint32_t typeId) const {
  const auto& distances = type(typeId);
  if (distances.op != spv::OpTypeArray || llvmType(distances.elem) != f32_ ||
      distances.count == 0 || distances.count > 8)
    fail("ClipDistance must be an array of one to eight floats");
  return distances.count;
}

std::string clipVaryingName(unsigned index) {
  return "user(clip" + std::to_string(index) + ")";
}

void Translator::buildSignature() {
  if (compute()) return buildComputeSignature();
  auto S = [&](const std::string& s) { return m_.mdString(s); };
  auto I = [&](int64_t v) { return m_.mdValue(m_.constInt(i32_, v)); };
  bool vertex = model_ != spv::ExecutionModelFragment;  // vertex or post-tessellation vertex
  if (model_ == spv::ExecutionModelVertex && directGraphics() && !writesVertexPosition())
    fail("Metal vertex shaders must write Position");

  // Classify the module-scope variables.
  bool needsFragmentPosition = false;
  StageVaryings inputs, outputs, secondaryOutputs;
  uint32_t vertexIndex = kNone, primitiveId = kNone, fragCoord = kNone, frontFacing = kNone, perVertex = kNone,
           positionOutput = kNone, clipOutput = kNone, pointSizeOutput = kNone, baseVertex = kNone,
           fragDepth = kNone, fragStencil = kNone, sampleMask = kNone, sampleMaskIn = kNone, sampleId = kNone,
           samplePosition = kNone, zpdCounter = kNone,
           linearBarycentric = kNone, rasterOrdered = kNone;
  bool hasClipInput = false;
  auto addClipInputs = [&](uint32_t var, uint32_t typeId, std::vector<uint32_t> indices) {
    if (hasClipInput) fail("multiple fragment ClipDistance inputs");
    hasClipInput = true;
    const unsigned count = clipDistanceCount(typeId);
    auto& args = compositeInputArgs_[var];
    indices.push_back(0);
    for (unsigned i = 0; i < count; ++i) {
      indices.back() = i;
      const unsigned arg = addArg(f32_, {S("air.fragment_input"), S(clipVaryingName(i)),
          S("air.center"), S("air.perspective"), S("air.arg_type_name"), S("float"),
          S("air.arg_name"), S("clip" + std::to_string(i))});
      args.push_back({arg, indices});
    }
  };
  for (uint32_t var : globals_) {
    const SType& pt = type(varType_[var]);
    const Decorations& d = decor_[var];
    std::string what = "variable %" + std::to_string(var);
    switch (pt.storage) {
      case spv::StorageClassInput:
        if (d.builtin == spv::BuiltInDeviceIndex || d.builtin == spv::BuiltInViewIndex) break;
        if (!vertex && directGraphics() && d.builtin == spv::BuiltInClipDistance) {
          addClipInputs(var, pt.elem, {});
          break;
        }
        if (!vertex && directGraphics() && d.builtin == kNone) {
          const auto layout = memberDecor_.find(pt.elem);
          if (layout != memberDecor_.end() && type(pt.elem).members.size() == 1 &&
              layout->second.builtin.size() == 1 && layout->second.builtin.front() == spv::BuiltInClipDistance) {
            addClipInputs(var, type(pt.elem).members.front(), {0});
            break;
          }
        }
        if (vertex && !tese() && d.builtin == spv::BuiltInVertexIndex) vertexIndex = var;
        else if (vertex && !tese() && d.builtin == spv::BuiltInBaseVertex) {
          if (llvmType(pt.elem) != i32_) fail("invalid BaseVertex input type");
          baseVertex = var;
        } else if (vertex && !tese() && d.builtin == spv::BuiltInBaseInstance) {
          if (llvmType(pt.elem) != i32_) fail("invalid BaseInstance input type");
          argOfInput_[var] = int(addArg(i32_, {S("air.base_instance"), S("air.arg_type_name"), S("uint"),
                                              S("air.arg_name"), S("base_instance")}));
        } else if (tese() && d.builtin == spv::BuiltInTessCoord) tessCoord_ = var;
        else if (tese() && d.builtin == spv::BuiltInPrimitiveId) primitiveId = var;
        else if (tese() && d.builtin == kNone && d.location != kNone && controlPointInput_ == kNone)
          controlPointInput_ = var;
        // A Sample-decorated gl_FragCoord is a plain position: Metal's [[position]] has no sample variant.
        else if (!vertex && d.builtin == spv::BuiltInFragCoord) fragCoord = var;
        else if (!vertex && d.builtin == spv::BuiltInSampleMask)
          sampleMaskIn = var;
        else if (!vertex && d.builtin == spv::BuiltInSampleId)
          sampleId = var;
        else if (!vertex && d.builtin == spv::BuiltInSamplePosition)
          samplePosition = var;
        else if (!vertex && d.builtin == spv::BuiltInFrontFacing) frontFacing = var;
        else if (!vertex && subgroupInput(d.builtin)) {
          if (llvmType(pt.elem) != i32_) fail("invalid subgroup input type");
          argOfInput_[var] = int(addArg(i32_, {S(subgroupInput(d.builtin)), S("air.arg_type_name"),
                                              S("uint"), S("air.arg_name"), S(what)}));
        }
        else if (!vertex && d.builtin == spv::BuiltInBaryCoordKHR)
          fail("perspective barycentric input is not supported");
        else if (!vertex && d.builtin == spv::BuiltInBaryCoordNoPerspKHR)
          linearBarycentric = var;
        else if (vertex && !tese() && d.builtin == spv::BuiltInInstanceIndex) {
          if (llvmType(pt.elem) != i32_) fail("invalid InstanceIndex input type");
          argOfInput_[var] = int(addArg(i32_, {S("air.instance_id"), S("air.arg_type_name"), S("uint"),
                                                S("air.arg_name"), S("instance_id")}));
        } else if ((!vertex || (directGraphics() && !tese())) && d.builtin == kNone &&
                 (d.location != kNone || (directGraphics() && type(pt.elem).op == spv::OpTypeStruct)))
          addVaryings(inputs, var, directGraphics());
        else fail("input " + what);
        break;
      case spv::StorageClassOutput: {
        const bool isStruct = type(pt.elem).op == spv::OpTypeStruct;
        const auto layout = memberDecor_.find(pt.elem);
        const bool hasBuiltins = layout != memberDecor_.end() &&
            std::any_of(layout->second.builtin.begin(), layout->second.builtin.end(),
                        [](uint32_t builtin) { return builtin != kNone; });
        if (vertex && isStruct && (!directGraphics() || hasBuiltins)) {
          if (directGraphics() && perVertex != kNone) fail("multiple vertex built-in blocks");
          perVertex = var;
        }
        else if (vertex && d.builtin == spv::BuiltInPosition) {
          if (positionOutput != kNone || llvmType(pt.elem) != v4f32_) fail("invalid vertex Position output");
          positionOutput = var;
        } else if (vertex && d.builtin == spv::BuiltInPointSize) {
          if (pointSizeOutput != kNone || llvmType(pt.elem) != f32_) fail("invalid vertex PointSize output");
          pointSizeOutput = var;
        } else if (vertex && d.builtin == spv::BuiltInClipDistance) {
          if (clipOutput != kNone) fail("multiple vertex ClipDistance outputs");
          clipOutput = var;
        } else if (!vertex && d.builtin == spv::BuiltInFragDepth) fragDepth = var;
        else if (!vertex && d.builtin == spv::BuiltInFragStencilRefEXT) fragStencil = var;
        else if (!vertex && d.builtin == spv::BuiltInSampleMask) sampleMask = var;
        else if (d.builtin == kNone && (d.location != kNone || (directGraphics() && isStruct))) {
          if (d.colorIndex > 1 || (d.colorIndex && (vertex || d.location != 0 || isStruct)))
            fail("unsupported dual-source fragment output");
          addVaryings(d.colorIndex ? secondaryOutputs : outputs, var, directGraphics());
        }
        else fail("output " + what);
        break;
      }
      case spv::StorageClassUniform:
        if (directResources()) {
          const auto& resource = type(pt.elem);
          const bool storage = decor_[resource.op == spv::OpTypeArray ? resource.elem : pt.elem].bufferBlock;
          addDirectBuffer(var, binding(var).buffer, storage ? 1 : 2, !storage || d.nonWritable);
          break;
        }
        if (type(pt.elem).op != spv::OpTypeStruct) fail("buffer descriptor array");
        if (isFunctionConstant(var)) {
          const SType& block = type(pt.elem);
          if (block.op != spv::OpTypeStruct || block.members.size() != 1 ||
              type(block.members[0]).op != spv::OpTypeVector || type(block.members[0]).llvm != m_.vecTy(i32_, 4))
            fail("function constant block of " + what + " is not a struct of one uint4");
          if (d.binding > 0xFFFF) fail("function constant index of " + what);
          break;
        }
        if (d.set != options_.graphics.constantsSet || d.binding >= options_.graphics.constantBufferCount) fail("uniform " + what);
        break;
      case spv::StorageClassStorageBuffer:
        if (directResources()) {
          addDirectBuffer(var, binding(var).buffer, 1, d.nonWritable);
          break;
        }
        if (type(pt.elem).op != spv::OpTypeStruct) fail("buffer descriptor array requires direct bindings");
        if (!vertex && options_.graphics.occlusionCounterBuffer >= 0 &&
            d.set == options_.graphics.occlusionCounterSet && d.binding == options_.graphics.occlusionCounterBinding &&
            zpdCounter == kNone)
          zpdCounter = var;
        else if (!vertex && options_.graphics.rasterOrderedBuffer >= 0 &&
                 d.set == options_.graphics.rasterOrderedSet && d.binding == options_.graphics.rasterOrderedBinding &&
                 rasterOrdered == kNone)
          rasterOrdered = var;
        else if (storageSlot(d) >= 0) {
        } else if (d.set != options_.graphics.sharedMemorySet || d.binding != options_.graphics.sharedMemoryBinding)
          fail("storage buffer " + what);
        break;
      case spv::StorageClassPushConstant:
        if (!directResources()) fail("push constants require direct graphics bindings");
        if (options_.pushConstantBuffer < 0) fail("push constants without Options::pushConstantBuffer");
        addDirectBuffer(var, unsigned(options_.pushConstantBuffer), 2, true);
        break;
      case spv::StorageClassUniformConstant: {
        const bool inputAttachment = type(pt.elem).op == spv::OpTypeImage && type(pt.elem).dim == spv::DimSubpassData;
        if (directResources()) {
          needsFragmentPosition |= inputAttachment;
          addDirectResource(var);
          break;
        }
        if (inputAttachment) {
          if (d.attachment >= 8 || !(options_.graphics.framebufferFetchMask & (1u << d.attachment)))
            fail("input attachment requires explicit framebufferFetchMask mapping");
          for (auto& entry : attachmentArgs_)
            if (decor_[entry.first].attachment == d.attachment) fail("duplicate input attachment");
          attachmentArgs_[var] = 0;
          break;
        }
        if (d.set != (vertex ? options_.graphics.vertexTexturesSet : options_.graphics.fragmentTexturesSet)) fail("resource set of " + what);
        uint16_t op = type(pt.elem).op;
        if (op == spv::OpTypeSampler) usesSamplers_ = true;
        else if (op == spv::OpTypeImage) usesTextures_ = true;
        else fail("resource " + what);
        break;
      }
      case spv::StorageClassPrivate:
        break;
      default: fail("storage class " + std::to_string(pt.storage) + " of " + what);
    }
  }

  // Arguments: stage inputs, then the argument buffer and heaps.
  if (vertexIndex != kNone) {
    argVertexId_ = int(addArg(i32_, {S("air.vertex_id"), S("air.arg_type_name"), S("uint"), S("air.arg_name"),
                                     S("vertex_id")}));
    argOfInput_[vertexIndex] = -1;  // See inputValue for the selected vertex index convention.
  }
  if (baseVertex != kNone || (vertexIndex != kNone && options_.vertexIndexRelativeToBase)) {
    argBaseVertex_ = int(addArg(i32_, {S("air.base_vertex"), S("air.arg_type_name"), S("uint"),
                                      S("air.arg_name"), S("base_vertex")}));
    if (baseVertex != kNone) argOfInput_[baseVertex] = argBaseVertex_;
  }
  if (tese()) {
    bool quad = patchDomain_ == PatchDomain::Quad;
    argPatchId_ =
        int(addArg(i32_, {S("air.patch_id"), S("air.arg_type_name"), S("uint"), S("air.arg_name"), S("patch_id")}));
    int position = int(addArg(m_.vecTy(f32_, quad ? 2 : 3),
                              {S("air.position_in_patch"), S("air.arg_type_name"), S(quad ? "float2" : "float3"),
                               S("air.arg_name"), S("position_in_patch")}));
    if (tessCoord_ != kNone) argOfInput_[tessCoord_] = position;
    if (primitiveId != kNone) argOfInput_[primitiveId] = argPatchId_;
    if (controlPointInput_ != kNone) {
      const int slot = options_.graphics.controlPointBuffer;
      if (slot < 0) fail("control point input without GraphicsBindings::controlPointBuffer");
      if (unsigned(slot) >= kBufferSlots) fail("control point buffer exceeds Metal buffer slots");
      if (directBuffers_[slot].variable) fail("control point buffer shares a Metal buffer slot with a direct resource");
      Type* t = llvmType(type(varType_[controlPointInput_]).elem);
      if (t->kind != Type::Array || t->elem != f32_) fail("control point input type");
      controlPoints_ = t->n;
      argControlPoints_ = int(addArg(
          m_.ptrTy(f32_, 1), {S("air.buffer"), S("air.location_index"), I(slot), I(1), S("air.read"),
                              S("air.address_space"), I(1), S("air.arg_type_size"), I(4), S("air.arg_type_align_size"),
                              I(4), S("air.arg_type_name"), S("float"), S("air.arg_name"), S("control_points")}));
    }
  }
  // InterpolateAt* reads a location input. A flat one has the same value everywhere and stays a plain input.
  for (auto it = pulled_.begin(); it != pulled_.end();) {
    const Decorations& d = decor_[it->first];
    if (vertex || varType_[it->first] == kNone || type(varType_[it->first]).storage != spv::StorageClassInput ||
        d.builtin != kNone || d.location == kNone)
      fail("InterpolateAt* operand is not a fragment input");
    if (d.sample) fail("InterpolateAt* operand with Sample interpolation");
    it = d.flat ? pulled_.erase(it) : std::next(it);
  }
  if (vertex) vertexAttributeNames_.reserve(inputs.size());
  for (const auto& [location, varyings] : inputs) {
    if (vertex) {
      if (location >= 31) fail("vertex attribute index");
      const uint32_t typeId = varyings.front().type;
      Type* t = packedVaryingType(varyings);
      const unsigned components = varyingWidth(t);
      const auto& firstType = type(typeId);
      const SType& scalar = firstType.op == spv::OpTypeVector ? type(firstType.elem) : firstType;
      // VATY encodes Metal MTLDataType values.
      unsigned baseType;
      if (isFloatVector(t)) baseType = scalar.count == 16 ? 16 : 3;
      else if (scalar.count == 8) baseType = scalar.isSigned ? 45 : 49;
      else if (scalar.count == 16) baseType = scalar.isSigned ? 37 : 41;
      else baseType = scalar.isSigned ? 29 : 33;
      const uint8_t dataType = uint8_t(baseType + components - 1);
      const std::string& name = vertexAttributeNames_.emplace_back("attribute" + std::to_string(location));
      vertexAttributes_.push_back({name, uint16_t(location), true, dataType});
      const unsigned arg = addArg(t, {S("air.vertex_input"), S("air.location_index"), I(location), I(1),
                                      S("generated(__air_placeholder__)"), S("air.arg_type_name"),
                                      S(varyingTypeName(typeId, components)), S("air.arg_name"), S(name)});
      for (const auto& input : varyings) {
        Type* inputType = llvmType(input.type);
        const unsigned component = input.qualifiers.component;
        if (input.indices.empty() && inputType == t && component == 0)
          argOfInput_[input.variable] = int(arg);
        else
          compositeInputArgs_[input.variable].push_back({arg, input.indices, inputType, component});
      }
      continue;
    }
    for (const auto& input : varyings) {
      const uint32_t var = input.variable;
      const uint32_t typeId = input.type;
      const auto& d = input.qualifiers;
      Type* t = llvmType(typeId);
      // Metal gives unqualified integer stage inputs flat interpolation in the direct graphics ABI.
      const bool implicitFlat = directGraphics() && isIntVector(t) &&
                                !d.sample && !d.centroid && !d.noperspective && !pulled_.count(var);
      const bool flat = d.flat || implicitFlat;
      if (isIntVector(t) && !flat) fail("integer fragment input without Flat at location " + std::to_string(location));
      const std::string name = varyingName(location, d.component);
      if (pulled_.count(var)) {
        if (!input.indices.empty()) fail("InterpolateAt* on a composite fragment input");
        if (scalarType(t) == f16_) fail("InterpolateAt* on a half fragment input");
        // A pull-model interpolant, as MSL's interpolant<T, interpolation::...>. Plain loads read it at the center or
        // the centroid (inputValue).
        if (!interpolantTy_) interpolantTy_ = m_.structTy("struct._interpolant_t");
        argOfInput_[var] =
            int(addArg(m_.ptrTy(interpolantTy_, 1),
                       {S("air.fragment_input"), S("user(" + name + ")"), S("air.interpolation_function"),
                        S(d.noperspective ? "air.no_perspective" : "air.perspective"), S("air.arg_type_name"),
                        S(varyingTypeName(typeId)), S("air.arg_name"), S(name)}));
        continue;
      }
      // Flat is the single air.flat qualifier in place of the sampling and perspective pair.
      std::vector<Metadata*> md = {S("air.fragment_input"), S("user(" + name + ")")};
      if (flat) {
        md.push_back(S("air.flat"));
      } else {
        md.push_back(S(d.sample ? "air.sample" : d.centroid ? "air.centroid" : "air.center"));
        md.push_back(S(d.noperspective ? "air.no_perspective" : "air.perspective"));
      }
      md.insert(md.end(), {S("air.arg_type_name"), S(varyingTypeName(typeId)), S("air.arg_name"), S(name)});
      unsigned arg = addArg(t, std::move(md));
      if (input.indices.empty()) argOfInput_[var] = int(arg);
      else compositeInputArgs_[var].push_back({arg, input.indices});
    }
  }
  if (needsFragmentPosition || needsFineDerivatives_ || fragCoord != kNone) {
    argFragmentPosition_ = int(addArg(v4f32_, {S("air.position"), S("air.center"), S("air.no_perspective"),
                                              S("air.arg_type_name"), S("float4"), S("air.arg_name"), S("position")}));
    if (fragCoord != kNone) argOfInput_[fragCoord] = argFragmentPosition_;
  }
  if (frontFacing != kNone)
    argOfInput_[frontFacing] = int(addArg(i1_, {S("air.front_facing"), S("air.arg_type_name"), S("bool"),
                                                S("air.arg_name"), S("front_facing")}));
  if (linearBarycentric != kNone) {
    const Decorations& d = decor_[linearBarycentric];
    if (llvmType(type(varType_[linearBarycentric]).elem) != m_.vecTy(f32_, 3))
      fail("barycentric input must be float3");
    if (d.centroid || d.sample || d.flat) fail("barycentric input requires center sampling");
    argOfInput_[linearBarycentric] = int(addArg(m_.vecTy(f32_, 3),
        {S("air.barycentric_coord"), S("air.center"), S("air.no_perspective"),
         S("air.arg_type_name"), S("float3"), S("air.arg_name"), S("linear_barycentrics")}));
  }
  addSampleInputs(sampleId, sampleMaskIn, samplePosition);
  for (auto& [var, arg] : attachmentArgs_) {
    const auto& d = decor_[var];
    if (!outputs.count(d.attachment)) fail("input attachment requires matching color output");
    if (type(type(varType_[var]).elem).multisampled && sampleId == kNone)
      fail("multisampled input attachment requires SampleId");
    arg = addArg(m_.vecTy(f32_, 4), {S("air.render_target"), I(d.attachment),
        S("air.raster_order_group"), I(0), S("air.arg_type_name"), S("float4"),
        S("air.arg_name"), S("previous" + std::to_string(d.attachment))});
  }
  auto indirect = [&](int location, const char* typeName) -> std::vector<Metadata*> {
    return {S("air.indirect_buffer"), S("air.location_index"), I(location), I(1), S("air.read"),
            S("air.address_space"), I(2), S("air.struct_type_info"), m_.mdNode({}), S("air.arg_type_name"),
            S(typeName), S("air.arg_name"), S(typeName)};
  };
  if (!directResources())
    argTlab_ = int(addArg(m_.ptrTy(tlabTy_, 2), indirect(options_.graphics.argumentBuffer, "struct.ArgumentBuffer")));
  if (usesTextures_)
    argResHeap_ =
        int(addArg(m_.ptrTy(resHeapTy_, 2), indirect(options_.graphics.resourceHeapBuffer, "struct.ResourceHeap")));
  if (usesSamplers_)
    argSmpHeap_ =
        int(addArg(m_.ptrTy(smpHeapTy_, 2), indirect(options_.graphics.samplerHeapBuffer, "struct.SamplerHeap")));
  if (zpdCounter != kNone)
    argOfInput_[zpdCounter] = int(addArg(
        m_.ptrTy(i8_, 1), {S("air.buffer"), S("air.location_index"), I(options_.graphics.occlusionCounterBuffer), I(1), S("air.read_write"),
                           S("air.address_space"), I(1), S("air.arg_type_size"), I(1), S("air.arg_type_align_size"),
                           I(1), S("air.arg_type_name"), S("uchar"), S("air.arg_name"), S("zpd_counter")}));
  if (rasterOrdered != kNone)
    argOfInput_[rasterOrdered] = int(addArg(
        m_.ptrTy(i8_, 1), {S("air.buffer"), S("air.location_index"), I(options_.graphics.rasterOrderedBuffer), I(1),
                           S("air.read_write"), S("air.address_space"), I(1), S("air.raster_order_group"), I(0),
                           S("air.arg_type_size"), I(1), S("air.arg_type_align_size"), I(1), S("air.arg_type_name"),
                           S("uchar"), S("air.arg_name"), S("raster_ordered")}));

  // Outputs: varyings or colour targets in Location order, then position / depth / coverage. Unwritten
  // builtins are dropped when the module does not write them.
  std::vector<Type*> retTypes;
  auto addOutput = [&](uint32_t var, std::vector<uint32_t> indices, Type* t, std::vector<Metadata*> md,
                       bool position, int cullMember = -1) {
    outputs_.push_back({t, std::move(md), var, std::move(indices), position, cullMember, {}});
    retTypes.push_back(t);
  };
  auto addPointSizeOutput = [&](uint32_t var, std::vector<uint32_t> indices) {
    addOutput(var, std::move(indices), f32_,
              {S("air.point_size"), S("air.arg_type_name"), S("float"), S("air.arg_name"), S("point_size")}, false);
  };
  auto addClipOutputs = [&](uint32_t var, uint32_t typeId, std::vector<uint32_t> indices) {
    const unsigned count = clipDistanceCount(typeId);
    std::vector<Metadata*> md{S("air.clip_distance")};
    if (!legacyAir()) md.insert(md.end(), {S("air.clip_distance_array_size"), I(count)});
    md.insert(md.end(), {S("air.arg_type_name"), S("float"), S("air.arg_name"), S("clip_planes")});
    addOutput(var, indices, llvmType(typeId), std::move(md), false);
    if (!directGraphics()) return;
    // The rasterizer consumes the built-in array. Fragment shaders read the same values as user varyings.
    indices.push_back(0);
    for (unsigned i = 0; i < count; ++i) {
      indices.back() = i;
      addOutput(var, indices, f32_, {S("air.vertex_output"), S(clipVaryingName(i)),
          S("air.arg_type_name"), S("float"), S("air.arg_name"), S("clip" + std::to_string(i))}, false);
    }
  };
  auto addColorOutput = [&](uint32_t location, uint32_t colorIndex, const std::vector<StageVarying>& varyings) {
    Type* t = packedVaryingType(varyings);
    const auto& output = varyings.front();
    std::vector<Metadata*> md = {S("air.render_target"), I(location), I(colorIndex)};
    for (auto& entry : attachmentArgs_) {
      if (colorIndex || decor_[entry.first].attachment != location) continue;
      if (t != m_.vecTy(f32_, 4)) fail("framebuffer feedback output must be float4");
      md.insert(md.end(), {S("air.raster_order_group"), I(0)});
    }
    const std::string name = "rt" + std::to_string(location) + (colorIndex ? "_secondary" : "");
    md.insert(md.end(), {S("air.arg_type_name"), S(varyingTypeName(output.type, varyingWidth(t))),
                        S("air.arg_name"), S(name)});
    addOutput(output.variable, output.indices, t, std::move(md), false);
    if (varyings.size() > 1 || output.qualifiers.component) outputs_.back().packed = varyings;
  };
  for (const auto& [location, varyings] : outputs) {
    const std::string index = std::to_string(location);
    if (vertex) {
      for (const auto& output : varyings) {
        std::vector<Metadata*> md = {S("air.vertex_output"),
            S("user(" + varyingName(location, output.qualifiers.component) + ")")};
        // Apple Metal 2.1 retains Flat on the vertex output as well as the fragment input.
        if (output.qualifiers.flat && airVersion_ < mtlb::Version{2, 2}) md.push_back(S("air.flat"));
        md.insert(md.end(), {S("air.arg_type_name"), S(varyingTypeName(output.type)),
                            S("air.arg_name"), S("texcoord" + index)});
        addOutput(output.variable, output.indices, llvmType(output.type), std::move(md), false);
      }
    } else {
      addColorOutput(location, 0, varyings);
    }
  }
  for (const auto& [location, varyings] : secondaryOutputs) addColorOutput(location, 1, varyings);
  if (perVertex != kNone) {
    uint32_t block = type(varType_[perVertex]).elem;
    const MemberDecorations& md = memberDecor_[block];
    int position = -1, clip = -1, cull = -1, pointSize = -1;
    std::set<uint32_t> accessedMembers;
    if (directGraphics()) {
      // glslang declares all of gl_PerVertex even when the shader only accesses Position.
      std::vector<uint32_t> aliases;
      auto wholeBlock = [&](uint32_t id) {
        return id == perVertex || std::find(aliases.begin(), aliases.end(), id) != aliases.end();
      };
      for (const auto& in : insts_) {
        switch (in.op) {
          case spv::OpAccessChain:
          case spv::OpInBoundsAccessChain:
            if (wholeBlock(in.operand(2))) {
              if (in.wc == 4) aliases.push_back(in.operand(1));
              else accessedMembers.insert(constU32(in.operand(3)));
            }
            break;
          case spv::OpCopyObject:
          case spv::OpCopyLogical:
            if (wholeBlock(in.operand(2))) aliases.push_back(in.operand(1));
            break;
          case spv::OpCopyMemory:
            if (wholeBlock(in.operand(0)) || wholeBlock(in.operand(1))) fail("whole gl_PerVertex copy");
            break;
          case spv::OpStore:
          case spv::OpLoad:
            if (wholeBlock(in.operand(in.op == spv::OpStore ? 0 : 2))) fail("whole gl_PerVertex access");
            break;
        }
      }
    }
    for (size_t i = 0; i < md.builtin.size(); ++i) {
      if (md.builtin[i] == spv::BuiltInPosition) position = int(i);
      else if (md.builtin[i] == spv::BuiltInPointSize) pointSize = int(i);
      else if (directGraphics() && !accessedMembers.count(uint32_t(i))) continue;
      else if (md.builtin[i] == spv::BuiltInClipDistance) clip = int(i);
      else if (md.builtin[i] == spv::BuiltInCullDistance)
        cull = int(i);
      else if (md.builtin[i] != kNone) fail("vertex output builtin " + std::to_string(md.builtin[i]));
    }
    if (position < 0 || positionOutput != kNone ||
        (!directGraphics() && type(block).members.size() != 1u + (clip >= 0) + (cull >= 0) + (pointSize >= 0)))
      fail("gl_PerVertex layout");
    if (directGraphics() && cull >= 0)
      fail("CullDistance in a direct-binding shader");
    std::vector<Metadata*> m = {S("air.position")};
    const auto member = md.varyings.find(uint32_t(position));
    if (decor_[perVertex].invariant || (member != md.varyings.end() && member->second.invariant))
      m.push_back(S("air.invariant"));
    m.insert(m.end(), {S("air.arg_type_name"), S("float4"), S("air.arg_name"), S("position")});
    addOutput(perVertex, {uint32_t(position)}, v4f32_, m, true);
    if (pointSize >= 0) {
      if (pointSizeOutput != kNone || llvmType(type(block).members[pointSize]) != f32_)
        fail("invalid vertex PointSize output");
      addPointSizeOutput(perVertex, {uint32_t(pointSize)});
    }
    if (clipOutput != kNone && (clip >= 0 || cull >= 0)) fail("multiple vertex ClipDistance outputs");
    if (directGraphics() && clip >= 0) {
      addClipOutputs(perVertex, type(block).members[clip], {uint32_t(clip)});
    } else if (clip >= 0 || cull >= 0) {
      // Clip distances are one [N x float] air.clip_distance output (Apple's compiler writes this member for an MSL
      // `float x [[clip_distance]][N]`, N at most 8, with no companion varyings). Metal has no cull-distance
      // attribute; cull distances are the tail of the same array, see clipAndCullDistances.
      unsigned nClip = clip >= 0 ? llvmType(type(block).members[clip])->n : 0;
      unsigned nCull = cull >= 0 ? llvmType(type(block).members[cull])->n : 0;
      if (nClip + nCull > 8) fail("more than 8 clip and cull distances");
      addOutput(perVertex, clip < 0 ? std::vector<uint32_t>{} : std::vector<uint32_t>{uint32_t(clip)}, m_.arrayTy(f32_, nClip + nCull),
                {S("air.clip_distance"), S("air.clip_distance_array_size"), I(nClip + nCull), S("air.arg_type_name"),
                 S("float"), S("air.arg_name"), S("clip_planes")},
                false, cull);
    }
  }
  if (positionOutput != kNone) {
    std::vector<Metadata*> m = {S("air.position")};
    if (decor_[positionOutput].invariant) m.push_back(S("air.invariant"));
    m.insert(m.end(), {S("air.arg_type_name"), S("float4"), S("air.arg_name"), S("position")});
    addOutput(positionOutput, {}, v4f32_, std::move(m), true);
  }
  if (pointSizeOutput != kNone) addPointSizeOutput(pointSizeOutput, {});
  if (clipOutput != kNone) addClipOutputs(clipOutput, type(varType_[clipOutput]).elem, {});
  if (vertex && directGraphics() &&
      perVertex == kNone && positionOutput == kNone)
    fail("missing vertex position");
  if (fragDepth != kNone && stored_[fragDepth])
    addOutput(fragDepth, {}, f32_,
              {S("air.depth"), S("air.depth_qualifier"), S(depthQualifier_), S("air.arg_type_name"), S("float"),
               S("air.arg_name"), S("depth")},
              false);
  if (fragStencil != kNone && stored_[fragStencil]) {
    if (!stencilRefReplacing_) fail("FragStencilRefEXT requires StencilRefReplacingEXT");
    if (llvmType(type(varType_[fragStencil]).elem) != i32_) fail("gl_FragStencilRefEXT type");
    addOutput(fragStencil, {}, i32_,
              {S("air.stencil"), S("air.arg_type_name"), S("uint"), S("air.arg_name"), S("stencil")}, false);
  }
  if (sampleMask != kNone && stored_[sampleMask])
    addOutput(sampleMask, {0}, i32_, {S("air.sample_mask"), S("air.arg_type_name"), S("uint"), S("air.arg_name"),
                                    S("sample_mask")}, false);

  if (legacyAir() && !retTypes.empty()) {
    retTy_ = !vertex && retTypes.size() == 1 ? retTypes.front() : m_.literalStructTy(retTypes, true);
  } else if (!retTypes.empty()) {
    retTy_ = m_.structTy("ret_main_ty");
    m_.setBody(retTy_, retTypes);
  }
  addBufferSizeTable();
  main_ = m_.addFunction("main", m_.fnTy(retTy_ ? retTy_ : m_.voidTy(), argTypes_));
  main_->unnamedAddr = 2;
  if (!argAttributes_.empty()) main_->attrs = m_.attrList({}, {}, argAttributes_);
}

// ---------------------------------------------------------------- sample rate

// Metal's sample index makes the fragment function run once per sample. SamplePosition
// needs this argument even when the SPIR-V entry point does not declare SampleId.
void Translator::addSampleInputs(uint32_t sampleId, uint32_t sampleMaskIn, uint32_t samplePosition) {
  auto S = [&](const std::string& s) { return m_.mdString(s); };
  if (sampleId != kNone || samplePosition != kNone) {
    const int arg = int(addArg(i32_, {S("air.sample_id"), S("air.arg_type_name"), S("uint"),
                                    S("air.arg_name"), S("sample_id")}));
    if (sampleId != kNone) {
      if (llvmType(type(varType_[sampleId]).elem) != i32_) fail("gl_SampleID type");
      argOfInput_[sampleId] = arg;
    }
    if (samplePosition != kNone) {
      if (llvmType(type(varType_[samplePosition]).elem) != m_.vecTy(f32_, 2)) fail("gl_SamplePosition type");
      argOfInput_[samplePosition] = arg;
      argSamplePositionIndex_ = arg;
    }
  }
  if (sampleMaskIn != kNone) {
    Type* t = llvmType(type(varType_[sampleMaskIn]).elem);
    if (t->kind != Type::Array || t->n != 1 || t->elem != i32_) fail("gl_SampleMaskIn type");
    argOfInput_[sampleMaskIn] = int(
        addArg(i32_, {S("air.sample_mask_in"), S("air.arg_type_name"), S("uint"), S("air.arg_name"), S("mask_in")}));
  }
}

// ---------------------------------------------------------------- compute

const ResourceBinding& Translator::binding(uint32_t var) const {
  const Decorations& d = decor_[var];
  for (const ResourceBinding& b : options_.bindings)
    if (b.set == d.set && b.binding == d.binding) return b;
  fail("no binding for descriptor set " + std::to_string(d.set) + " binding " + std::to_string(d.binding));
}

bool Translator::sameDescriptor(uint32_t lhs, uint32_t rhs) const {
  const auto& a = decor_[lhs];
  const auto& b = decor_[rhs];
  return a.set != kNone && a.set == b.set && a.binding != kNone && a.binding == b.binding;
}

void Translator::addDirectBuffer(uint32_t var, unsigned index, unsigned addrSpace, bool readOnly) {
  const SType& resource = type(type(varType_[var]).elem);
  unsigned count = 1;
  if (resource.op != spv::OpTypeStruct) {
    if (resource.op != spv::OpTypeArray || type(resource.elem).op != spv::OpTypeStruct)
      fail("buffer descriptor array must be a fixed array of blocks");
    count = resource.count;
  }
  if (!count || index >= kBufferSlots || count > kBufferSlots - index) fail("buffer binding exceeds Metal buffer slots");
  const uint32_t block = resource.op == spv::OpTypeArray ? resource.elem : type(varType_[var]).elem;
  readOnly |= memberDecor_[block].nonWritableMembers.size() == type(block).members.size();
  auto S = [&](const std::string& s) { return m_.mdString(s); };
  auto I = [&](int64_t v) { return m_.mdValue(m_.constInt(i32_, v)); };
  for (unsigned i = 0; i < count; ++i) {
    const unsigned slot = index + i;
    auto& existing = directBuffers_[slot];
    if (existing.variable) {
      if (!sameDescriptor(existing.variable, var) || argTypes_[existing.arg]->n != addrSpace)
        fail("incompatible descriptors share a Metal buffer slot");
      if (rasterOrderedBuffers_.count(existing.variable) != rasterOrderedBuffers_.count(var))
        fail("pixel interlock aliases an unordered buffer binding");
      if (!readOnly) argMD_[existing.arg][4] = S("air.read_write");
      continue;
    }
    std::vector<Metadata*> md = {
        S("air.buffer"), S("air.location_index"), I(slot), I(1), S(readOnly ? "air.read" : "air.read_write")};
    if (!(airVersion_ < mtlb::Version{2, 6})) md.insert(md.end(), {S("air.address_space"), I(addrSpace)});
    if (rasterOrderedBuffers_.count(var)) md.insert(md.end(), {S("air.raster_order_group"), I(0)});
    md.insert(md.end(), {S("air.arg_type_size"), I(1), S("air.arg_type_align_size"), I(1),
                         S("air.arg_type_name"), S("uchar"), S("air.arg_name"), S("buffer" + std::to_string(slot))});
    existing = {var, addArg(m_.ptrTy(i8_, addrSpace), std::move(md))};
  }
  argOfInput_[var] = int(directBuffers_[index].arg);
}

void Translator::initDirectBuffer(Pointer& pointer, uint32_t var) {
  pointer.kind = type(pointer.type).op == spv::OpTypeArray ? Pointer::BufferArray : Pointer::Buffer;
  pointer.ptr = main_->args[argOfInput_.at(var)];
  pointer.addrSpace = pointer.ptr->type->n;
  pointer.offset = m_.constInt(i64_, 0);
  if (argBufferSizes_ >= 0 && pointer.addrSpace == 1)
    pointer.bufferSlot = cint(binding(var).buffer);
}

void Translator::addBufferSizeTable() {
  if (!usesArrayLength_) return;
  if (!directResources()) fail("OpArrayLength requires direct buffer bindings");
  unsigned slot = 0;
  while (slot < kBufferSlots &&
         (directBuffers_[slot].variable ||
          (argControlPoints_ >= 0 && slot == unsigned(options_.graphics.controlPointBuffer))))
    ++slot;
  if (slot == kBufferSlots) fail("OpArrayLength requires a free Metal buffer slot");
  bufferSizeSlot_ = int(slot);
  auto S = [&](const std::string& s) { return m_.mdString(s); };
  auto I = [&](int64_t v) { return m_.mdValue(m_.constInt(i32_, v)); };
  std::vector<Metadata*> md = {S("air.buffer"), S("air.location_index"), I(slot), I(1),
                                S("air.read")};
  if (!(airVersion_ < mtlb::Version{2, 6})) md.insert(md.end(), {S("air.address_space"), I(2)});
  md.insert(md.end(), {S("air.arg_type_size"), I(8), S("air.arg_type_align_size"), I(8),
                       S("air.arg_type_name"), S("uint2"), S("air.arg_name"), S("bufferSizes")});
  argBufferSizes_ = int(addArg(m_.ptrTy(m_.vecTy(i32_, 2), 2), std::move(md)));
}

ImageAccess Translator::storageImageAccess(uint32_t var, const SType& image) const {
  const auto& d = decor_[var];
  // Queries are valid even when the declaration disallows both reads and writes.
  if (image.multisampled) return d.nonReadable ? ImageAccess::Write : ImageAccess::Read;
  if (d.nonReadable && d.nonWritable) fail("storage image is neither readable nor writable");
  // Read-only array elements use the portable direct texture ABI. Writes are rejected by storageImageOp.
  if (type(type(varType_[var]).elem).op == spv::OpTypeArray) {
    if (d.nonReadable) fail("write-only storage image descriptor array");
    return ImageAccess::Read;
  }
  if (var == volatileImage_) return ImageAccess::Read;
  const auto shared = storageAliasUse_.find({d.set, d.binding});
  if (shared != storageAliasUse_.end() && shared->second)
    return static_cast<ImageAccess>(shared->second);
  if (d.nonWritable) return ImageAccess::Read;
  if (d.nonReadable) return ImageAccess::Write;
  if (image.dim == spv::DimBuffer) {
    const auto access = packedImageAccess_.find(var);
    return access == packedImageAccess_.end() ? ImageAccess::Read : static_cast<ImageAccess>(access->second);
  }
  return ImageAccess::ReadWrite;
}

void Translator::analyzeImageResources() {
  if (!directResources()) return;
  if (functions_.size() == 1) {
    std::set<std::pair<uint32_t, uint32_t>> storageBindings;
    for (uint32_t var : globals_) {
      const auto& pointer = type(varType_[var]);
      if (pointer.storage != spv::StorageClassUniformConstant) continue;
      const auto& image = type(pointer.elem);
      if (image.op != spv::OpTypeImage || !image.storageImage || image.multisampled || image.dim != spv::Dim2D)
        continue;
      const auto& d = decor_[var];
      const auto key = std::make_pair(d.set, d.binding);
      if (!storageBindings.insert(key).second) storageAliasUse_.try_emplace(key, 0);
    }
  }
  if (depthComparisons_.empty() && !hasPackedStorageTexelBuffers_ && storageAliasUse_.empty()) return;
  // An image can be paired with a regular sampler or a comparison sampler. Track each sampler's origin separately.
  struct Origins { uint32_t image = 0, sampler = 0; };
  std::vector<Origins> origins(types_.size());
  for (uint32_t var : globals_) {
    const auto& ptr = type(varType_[var]);
    if (ptr.storage != spv::StorageClassUniformConstant) continue;
    const auto& resource = type(ptr.elem);
    const auto op = resource.op == spv::OpTypeArray ? type(resource.elem).op : resource.op;
    if (op == spv::OpTypeImage || op == spv::OpTypeSampledImage) origins[var].image = var;
    if (op == spv::OpTypeSampler || op == spv::OpTypeSampledImage) origins[var].sampler = var;
  }
  for (const auto& in : insts_) {
    switch (in.op) {
      case spv::OpAccessChain:
      case spv::OpInBoundsAccessChain:
      case spv::OpLoad:
      case spv::OpCopyLogical:
      case spv::OpCopyObject:
      case spv::OpImage:
        origins[in.operand(1)] = origins[in.operand(2)];
        break;
      case spv::OpSampledImage:
        origins[in.operand(1)] = {origins[in.operand(2)].image, origins[in.operand(3)].sampler};
        break;
      case spv::OpImageRead: case spv::OpImageWrite: {
        if (!hasPackedStorageTexelBuffers_ && storageAliasUse_.empty()) break;
        const bool write = in.op == spv::OpImageWrite;
        const uint32_t var = origins[in.operand(write ? 0 : 2)].image;
        if (!var) break;
        const auto& root = type(type(varType_[var]).elem);
        const auto& image = root.op == spv::OpTypeArray ? type(root.elem) : root;
        const unsigned access = unsigned(write ? ImageAccess::Write : ImageAccess::Read);
        if (image.dim == spv::DimBuffer) packedImageAccess_[var] |= access;
        if (image.storageImage && !image.multisampled && image.dim == spv::Dim2D) {
          const auto& d = decor_[var];
          auto shared = storageAliasUse_.find({d.set, d.binding});
          if (shared != storageAliasUse_.end()) {
            if (write ? d.nonWritable : d.nonReadable)
              fail("storage image operation conflicts with access qualifiers");
            shared->second |= access;
          }
        }
        break;
      }
      default:
        break;
    }
  }
  for (uint32_t id : depthComparisons_) {
    const auto [image, sampler] = origins[id];
    if (functions_.size() > 1 && (!image || !sampler))
      fail("unresolved depth comparison resource in a retained function");
    if (image) {
      const auto& binding = decor_[image];
      depthTextureBindings_.emplace(binding.set, binding.binding);
    }
  }
}

bool Translator::isDepthTexture(const SType& image, const Value* texture) const {
  return image.depth || std::any_of(depthTextureTypes_.begin(), depthTextureTypes_.end(),
                                [&](const auto& entry) { return entry.second == texture->type->elem; });
}

void Translator::addDirectResource(uint32_t var) {
  auto S = [&](const std::string& s) { return m_.mdString(s); };
  auto I = [&](int64_t v) { return m_.mdValue(m_.constInt(i32_, v)); };
  const ResourceBinding& slots = binding(var);
  const uint32_t rootType = type(varType_[var]).elem;
  const SType& root = type(rootType);
  const bool array = root.op == spv::OpTypeArray;
  const unsigned count = array ? root.count : 1;
  const uint32_t resourceType = array ? root.elem : rootType;
  const SType& resource = type(resourceType);
  const bool samplerOnly = resource.op == spv::OpTypeSampler;
  const bool combined = resource.op == spv::OpTypeSampledImage;
  if (!samplerOnly && !combined && resource.op != spv::OpTypeImage)
    fail("texture or sampler descriptor array must be fixed and one-dimensional");

  const uint32_t imageType = combined ? resource.elem : resourceType;
  const bool hasSampler = samplerOnly || (combined && type(imageType).dim != spv::DimBuffer);
  const auto fits = [](unsigned base, unsigned elements, unsigned limit) {
    return elements && base < limit && elements <= limit - base;
  };
  if (hasSampler && !fits(slots.sampler, count, kSamplerSlots)) fail("sampler binding exceeds Metal sampler slots");
  if (!samplerOnly && !fits(slots.texture, count, kTextureSlots)) fail("texture binding exceeds Metal texture slots");

  const bool nativeTextureArray = array && !samplerOnly && !combined && !resource.multisampled &&
                                  !resource.storageImage && resource.dim != spv::DimBuffer &&
                                  resource.dim != spv::DimSubpassData;
  auto& args = directResourceArgs_[var];
  if (!nativeTextureArray) args.resize(count);
  if (hasSampler) {
    for (unsigned i = 0; i < count; ++i) {
      const unsigned slot = slots.sampler + i;
      const auto [entry, inserted] = directSamplers_.try_emplace(slot, var, -1);
      auto& [owner, arg] = entry->second;
      if (!inserted && !sameDescriptor(owner, var)) fail("incompatible descriptors share a Metal sampler slot");
      if (inserted) {
        arg = int(addArg(m_.ptrTy(samplerTy_, 2),
            {S("air.sampler"), S("air.location_index"), I(slot), I(1),
             S("air.arg_type_name"), S("sampler"), S("air.arg_name"), S("sampler" + std::to_string(slot))}));
      }
      if (samplerOnly) args[i].primary = arg;
      else args[i].sampler = arg;
    }
  }
  if (samplerOnly) return;
  const SType& image = type(imageType);
  if (image.op != spv::OpTypeImage) fail("unsupported direct texture");
  if (image.dim == spv::DimSubpassData) {
    if (array) fail("input attachment descriptor array");
    if (decor_[var].attachment == kNone) fail("input attachment requires InputAttachmentIndex");
  }
  const SType& texel = type(image.elem);
  const char* component = texel.op == spv::OpTypeFloat ? "float" : texel.isSigned ? "int" : "uint";
  const ImageAccess access = image.multisampled ? ImageAccess::Read
                            : image.storageImage ? storageImageAccess(var, image)
                            : ImageAccess::Sample;
  const auto& d = decor_[var];
  const bool depth = image.depth || depthTextureBindings_.count({d.set, d.binding});
  if (depth) {
    if ((image.dim != spv::Dim2D && image.dim != spv::DimCube) || image.multisampled ||
        image.storageImage || image.imageFormat != spv::ImageFormatUnknown || texel.op != spv::OpTypeFloat)
      fail("depth sampling requires a non-multisampled 2D or cube float image");
  }
  static constexpr const char* accessNames[] = {"sample", "read", "write", "read_write"};
  const char* accessName = accessNames[static_cast<unsigned>(access)];
  const std::string dimension = imageDimension(image);
  const std::string name = (depth ? "depth" : "texture") + dimension;
  Type* texturePointer = texturePointerType(image, depth);
  const std::string textureType = name + "<" + component + ", " + accessName + ">";
  if (nativeTextureArray) {
    if (const auto entry = directTextures_.find(slots.texture); entry != directTextures_.end()) {
      const auto& texture = entry->second;
      const auto existing = directTextureArrayArgs_.find(texture.variable);
      if (!sameDescriptor(texture.variable, var) || texture.type != imageType ||
          existing == directTextureArrayArgs_.end() || type(type(varType_[texture.variable]).elem).count != count)
        fail("overlapping Metal texture array slots");
      directTextureArrayArgs_[var] = existing->second;
      return;
    }
    // A by-value texture array preserves the shader's full Metal slot range in one argument.
    for (unsigned i = 0; i < count; ++i) {
      if (!directTextures_.try_emplace(slots.texture + i, DirectTexture{var, imageType, access, -1}).second)
        fail("overlapping Metal texture array slots");
    }
    Type* arrayType = m_.arrayTy(texturePointer, count);
    const unsigned arg = addArg(m_.ptrTy(arrayType, 0),
        {S("air.texture"), S("air.location_index"), I(slots.texture), I(count),
         S("air.sample"), S("air.arg_type_name"),
         S("array<" + textureType + ", " + std::to_string(count) + ">"),
         S("air.arg_name"), S("texture" + std::to_string(slots.texture))});
    argAttributes_.resize(argTypes_.size());
    Attr byValue = Attr::typed("byval", arrayType);
    // Legacy AIR decodes byval from the typed argument pointer rather than a type-bearing attribute record.
    if (legacyAir()) {
      byValue.cls = Attr::Enum;
      byValue.type = nullptr;
    }
    argAttributes_[arg] = {Attr::get("nocapture"), Attr::get("readonly"), byValue};
    directTextureArrayArgs_[var] = arg;
    return;
  }
  for (unsigned i = 0; i < count; ++i) {
    const unsigned slot = slots.texture + i;
    const auto [entry, inserted] = directTextures_.try_emplace(slot, DirectTexture{var, imageType, access, -1});
    auto& texture = entry->second;
    if (inserted) {
      texture.arg = int(addArg(texturePointer,
          {S("air.texture"), S("air.location_index"), I(slot), I(1), S(std::string("air.") + accessName),
           S("air.arg_type_name"), S(textureType),
           S("air.arg_name"), S("texture" + std::to_string(slot))}));
    } else if (texture.arg < 0 || !sameDescriptor(texture.variable, var) ||
               texture.type != imageType || texture.access != access ||
               (image.dim == spv::DimSubpassData && decor_[texture.variable].attachment != d.attachment)) {
      fail("incompatible descriptors share a Metal texture slot");
    }
    args[i].primary = texture.arg;
  }
}

void Translator::initDirectResource(Pointer& pointer, uint32_t var) {
  if (const auto array = directTextureArrayArgs_.find(var); array != directTextureArrayArgs_.end()) {
    pointer.ptr = main_->args[array->second];
    return;
  }
  const auto& first = directResourceArgs_.at(var).front();
  pointer.ptr = main_->args[first.primary];
  if (first.sampler >= 0) pointer.sampler = main_->args[first.sampler];
}

// The arguments of the kernel: one per resource and builtin, with the metadata MSL gives a plain
// `device uchar*` / `constant uchar*` / `texture2d<T, access>` / `uint3 [[builtin]]` argument.
const char* Translator::subgroupInput(uint32_t builtin) const {
  if (builtin == spv::BuiltInSubgroupSize) return "air.threads_per_simdgroup";
  if (builtin == spv::BuiltInSubgroupLocalInvocationId) return "air.thread_index_in_simdgroup";
  if (compute() && builtin == spv::BuiltInSubgroupId) return "air.simdgroup_index_in_threadgroup";
  return nullptr;
}

void Translator::buildComputeSignature() {
  auto S = [&](const std::string& s) { return m_.mdString(s); };
  for (uint32_t var : globals_) {
    const SType& pt = type(varType_[var]);
    const Decorations& d = decor_[var];
    std::string what = "variable %" + std::to_string(var);
    switch (pt.storage) {
      case spv::StorageClassInput: {
        if (d.builtin == spv::BuiltInDeviceIndex) break;
        const char* air = nullptr;
        bool scalar = false;
        switch (d.builtin) {
          case spv::BuiltInGlobalInvocationId:
            air = "air.thread_position_in_grid";
            break;
          case spv::BuiltInLocalInvocationId:
            air = "air.thread_position_in_threadgroup";
            break;
          case spv::BuiltInWorkgroupId:
            air = "air.threadgroup_position_in_grid";
            break;
          case spv::BuiltInNumWorkgroups:
            air = "air.threadgroups_per_grid";
            break;
          case spv::BuiltInLocalInvocationIndex:
            air = "air.thread_index_in_threadgroup";
            scalar = true;
            break;
          default:
            break;
        }
        if (!air) {
          air = subgroupInput(d.builtin);
          if (!air) fail("input " + what);
          scalar = true;
        }
        Type* t = llvmType(pt.elem);
        if (t != (scalar ? i32_ : m_.vecTy(i32_, 3))) fail("type of builtin " + what);
        argOfInput_[var] = int(addArg(t, {S(air), S("air.arg_type_name"), S(scalar ? "uint" : "uint3"),
                                          S("air.arg_name"), S(std::string(air).substr(4))}));
        break;
      }
      case spv::StorageClassStorageBuffer:
        addDirectBuffer(var, binding(var).buffer, 1, d.nonWritable);
        break;
      case spv::StorageClassUniform: {
        // BufferBlock is the SPIR-V 1.0 spelling of a StorageBuffer block; a plain Block is a uniform buffer.
        const auto& resource = type(pt.elem);
        if (decor_[resource.op == spv::OpTypeArray ? resource.elem : pt.elem].bufferBlock)
          addDirectBuffer(var, binding(var).buffer, 1, d.nonWritable);
        else
          addDirectBuffer(var, binding(var).buffer, 2, true);
        break;
      }
      case spv::StorageClassPushConstant:
        if (options_.pushConstantBuffer < 0) fail("push constants without Options::pushConstantBuffer");
        addDirectBuffer(var, uint32_t(options_.pushConstantBuffer), 2, true);
        break;
      case spv::StorageClassUniformConstant:
        addDirectResource(var);
        break;
      case spv::StorageClassWorkgroup:
      case spv::StorageClassPrivate:
        break;
      default:
        fail("storage class " + std::to_string(pt.storage) + " of " + what);
    }
  }
  addBufferSizeTable();
  main_ = m_.addFunction("main", m_.fnTy(m_.voidTy(), argTypes_));
  main_->attrs = m_.attrList({Attr::get("nounwind"), Attr::str("frame-pointer", "all"), Attr::str("no-builtins")},
                            {}, argAttributes_);
}

void Translator::buildComputeEntry() {
  entry_ = m_.addBlock(main_, "entry");
  exit_ = m_.addBlock(main_, "exit");
  entryB_ = std::make_unique<Builder>(m_, entry_);
  b_ = std::make_unique<Builder>(m_, entry_);
  loadScalarFunctionConstants();
  for (uint32_t var : globals_) {
    const SType& pt = type(varType_[var]);
    Pointer& p = ptrs_[var];
    p.type = pt.elem;
    p.variable = var;
    switch (pt.storage) {
      case spv::StorageClassStorageBuffer:
      case spv::StorageClassUniform:
      case spv::StorageClassPushConstant:
        initDirectBuffer(p, var);
        break;
      case spv::StorageClassUniformConstant:
        p.kind = Pointer::Resource;
        initDirectResource(p, var);
        break;
      case spv::StorageClassWorkgroup: {
        // Threadgroup memory: an internal module global, no argument.
        Type* t = workgroupStorageType(llvmType(pt.elem));
        p.kind = Pointer::Private;
        p.addrSpace = 3;
        p.ptr = m_.addGlobal("wg" + std::to_string(var), t, 3, m_.constUndef(t), 16);
        break;
      }
      case spv::StorageClassPrivate:
      case spv::StorageClassInput: {
        Type* t = llvmType(pt.elem);
        p.kind = Pointer::Private;
        if (pt.storage == spv::StorageClassPrivate && varInit_.count(var) &&
            readOnlyTable(var, val(varInit_.at(var)), p))
          break;
        p.ptr = entryB_->allocaInst(t, 16);
        Value* init = pt.storage == spv::StorageClassInput ? inputValue(var, t)
                      : varInit_.count(var)                ? val(varInit_.at(var))
                                                           : m_.constNull(t);
        entryB_->store(init, p.ptr, 4);
        break;
      }
    }
  }
}

// ---------------------------------------------------------------- entry and exit

Value* Translator::tlabSlot(uint32_t offset, Type* pointee) {
  Value* bytes = entryB_->cast(BitCast, main_->args[argTlab_], m_.ptrTy(i8_, 2));
  Value* slot = offset ? entryB_->gep(i8_, bytes, {m_.constInt(i64_, offset)}, true) : bytes;
  slot = entryB_->cast(BitCast, slot, m_.ptrTy(pointee, 2));
  return entryB_->load(pointee, slot, 8);
}

void Translator::buildEntry() {
  if (compute()) return buildComputeEntry();
  bool vertex = model_ != spv::ExecutionModelFragment;  // vertex or post-tessellation vertex
  entry_ = m_.addBlock(main_, "entry");
  exit_ = m_.addBlock(main_, "exit");
  entryB_ = std::make_unique<Builder>(m_, entry_);
  b_ = std::make_unique<Builder>(m_, entry_);
  loadScalarFunctionConstants();
  for (uint32_t var : globals_) {
    const SType& pt = type(varType_[var]);
    Pointer& p = ptrs_[var];
    p.type = pt.elem;
    p.variable = var;
    switch (pt.storage) {
      case spv::StorageClassUniform:
        if (directResources()) {
          initDirectBuffer(p, var);
          break;
        }
        if (isFunctionConstant(var)) {
          p.kind = Pointer::FunctionConstant;
          break;
        }
        p.kind = Pointer::Buffer;
        p.addrSpace = 2;
        p.ptr = tlabSlot(options_.graphics.constantBaseOffset + options_.graphics.constantStride * decor_[var].binding, m_.ptrTy(i8_, 2));
        p.offset = m_.constInt(i64_, 0);
        break;
      case spv::StorageClassStorageBuffer: {
        if (directResources()) {
          initDirectBuffer(p, var);
          break;
        }
        bool readOnly = memberDecor_[pt.elem].nonWritable;
        p.kind = Pointer::Buffer;
        p.addrSpace = 1;
        auto zpd = argOfInput_.find(var);
        int slot = storageSlot(decor_[var]);
        p.ptr = slot >= 0 ? tlabSlot(options_.graphics.storageBuffers[slot].argumentBufferOffset, m_.ptrTy(i8_, 1))
                : zpd != argOfInput_.end() ? main_->args[zpd->second]
                                           : tlabSlot(readOnly ? options_.graphics.sharedMemoryReadOffset
                                                               : options_.graphics.sharedMemoryWriteOffset,
                                                      m_.ptrTy(i8_, 1));
        p.offset = m_.constInt(i64_, 0);
        break;
      }
      case spv::StorageClassPushConstant:
        initDirectBuffer(p, var);
        break;
      case spv::StorageClassUniformConstant:
        p.kind = attachmentArgs_.count(var) ? Pointer::Attachment : Pointer::Resource;
        if (directResources()) initDirectResource(p, var);
        break;
      case spv::StorageClassPrivate:
      case spv::StorageClassInput:
      case spv::StorageClassOutput: {
        Type* t = llvmType(pt.elem);
        p.kind = Pointer::Private;
        const auto init = varInit_.find(var);
        if (pt.storage == spv::StorageClassPrivate && init != varInit_.end() &&
            readOnlyTable(var, val(init->second), p))
          break;
        p.ptr = entryB_->allocaInst(t, 16);
        if (pt.storage == spv::StorageClassInput) {
          entryB_->store(inputValue(var, t), p.ptr, 4);
        } else if (pt.storage == spv::StorageClassOutput && init == varInit_.end()) {
          Value* initial = m_.constNull(t);
          if (vertex && decor_[var].builtin == spv::BuiltInPointSize) {
            initial = m_.constFloat(1);
          } else if (vertex) {
            if (auto layout = memberDecor_.find(pt.elem); layout != memberDecor_.end()) {
              const auto& builtins = layout->second.builtin;
              const auto size = std::find(builtins.begin(), builtins.end(), spv::BuiltInPointSize);
              if (size != builtins.end())
                initial = entryB_->insertValue(initial, m_.constFloat(1), {uint32_t(size - builtins.begin())});
            }
          }
          entryB_->store(initial, p.ptr, 16);
        } else {
          entryB_->store(init == varInit_.end() ? m_.constNull(t) : val(init->second),
                         p.ptr, pt.storage == spv::StorageClassOutput ? 16 : 4);
        }
        break;
      }
    }
  }
  if (usesTextures_ || usesSamplers_)
    textureIndices_ = tlabSlot(vertex ? options_.graphics.vertexTextureIndicesOffset : options_.graphics.fragmentTextureIndicesOffset, m_.ptrTy(i8_, 1));
}

// The value an input variable starts with.
Value* Translator::inputValue(uint32_t var, Type* t) {
  if (decor_[var].builtin == spv::BuiltInDeviceIndex) {
    if (t != i32_) fail("invalid DeviceIndex input type");
    return m_.constInt(i32_, 0);
  }
  if (decor_[var].builtin == spv::BuiltInViewIndex) {
    if (t != i32_) fail("invalid ViewIndex input type");
    return m_.constInt(i32_, 0);
  }
  Builder& b = *entryB_;
  if (var == controlPointInput_) {
    // Control point k of patch p is element p * N + k of the control-point buffer.
    Value* first = b.binop(Mul, main_->args[argPatchId_], cint(int(controlPoints_)));
    Value* v = m_.constUndef(t);
    for (unsigned k = 0; k < controlPoints_; ++k) {
      Value* index = b.cast(ZExt, k ? b.binop(Add, first, cint(int(k))) : first, i64_);
      v = b.insertValue(v, b.load(f32_, b.gep(f32_, main_->args[argControlPoints_], {index}, true), 4), {k});
    }
    return v;
  }
  if (auto it = pulled_.find(var); it != pulled_.end())
    return it->second ? interpolate(b, var, decor_[var].centroid ? "centroid" : "center", nullptr) : m_.constUndef(t);
  if (auto it = compositeInputArgs_.find(var); it != compositeInputArgs_.end()) {
    Value* result = m_.constUndef(t);
    for (const auto& element : it->second) {
      Value* v = main_->args[element.argument];
      if (element.type && element.type != v->type) {
        if (element.type->kind != Type::Vector) {
          v = b.extractElement(v, cint(element.component));
        } else {
          std::vector<Constant*> lanes;
          for (unsigned i = 0; i < element.type->n; ++i)
            lanes.push_back(m_.constInt(i32_, element.component + i));
          v = b.shuffleVector(v, v, m_.constAggregate(m_.vecTy(i32_, element.type->n), lanes));
        }
      }
      result = element.indices.empty() ? v : b.insertValue(result, v, element.indices);
    }
    return result;
  }
  int arg = argOfInput_.at(var);
  if (arg < 0) {
    if (options_.vertexIndexRelativeToBase) return b.binop(Sub, main_->args[argVertexId_], main_->args[argBaseVertex_]);
    return main_->args[argVertexId_];
  }
  Value* v = main_->args[arg];
  const auto builtin = decor_[var].builtin;
  if (argSamplePositionIndex_ >= 0 && (builtin == spv::BuiltInSamplePosition || builtin == spv::BuiltInFragCoord)) {
    Type* vec2 = m_.vecTy(f32_, 2);
    ValueList args{main_->args[argSamplePositionIndex_], cint(0)};
    Value* position = b.call(intrinsicDecl("air.get_sample_position.v2f32", vec2, args, AttrClass::Pure), args);
    if (builtin == spv::BuiltInSamplePosition) return position;
    // Metal reports the pixel center. Adjust it to the sample location for this per-sample input.
    for (unsigned axis = 0; axis < 2; ++axis) {
      Value* coordinate = b.extractElement(v, cint(axis));
      Value* delta = b.binop(FSub, b.extractElement(position, cint(axis)), m_.constFloat(0.5f));
      v = b.insertElement(v, b.binop(FAdd, coordinate, delta), cint(axis));
    }
  }
  if (t->kind == Type::Array) return b.insertValue(m_.constUndef(t), v, {0});  // gl_SampleMaskIn[1]
  if (var == tessCoord_ && patchDomain_ == PatchDomain::Quad) {
    // Vulkan's TessCoord for quads is (u, v, 0).
    Constant* mask =
        m_.constAggregate(m_.vecTy(i32_, 3), {m_.constInt(i32_, 0), m_.constInt(i32_, 1), m_.constInt(i32_, 2)});
    v = b.shuffleVector(v, m_.constNull(v->type), mask);
  }
  return v;
}

void Translator::buildExit() {
  b_->setInsertBlock(exit_);
  if (!retTy_) {
    b_->retVoid();
    return;
  }
  Value* agg = m_.constUndef(retTy_);
  auto loadOutput = [&](uint32_t variable, const std::vector<uint32_t>& indices, Type* t) {
    const Pointer& p = ptrs_[variable];
    Value* ptr = p.ptr;
    if (!indices.empty()) {
      ValueList offsets{cint(0)};
      for (auto index : indices) offsets.push_back(cint(index));
      ptr = b_->gep(llvmType(p.type), ptr, offsets, true);
    }
    return b_->load(t, ptr, 4);
  };
  for (size_t i = 0; i < outputs_.size(); ++i) {
    const auto& output = outputs_[i];
    const Pointer& p = ptrs_[output.variable];
    Value* v;
    if (output.cullMember >= 0) {
      const int clipMember = output.indices.empty() ? -1 : int(output.indices.front());
      v = clipAndCullDistances(p, clipMember, output.cullMember, output.type);
      agg = b_->insertValue(agg, v, {uint32_t(i)});
      continue;
    }
    if (output.packed.empty()) {
      v = loadOutput(output.variable, output.indices, output.type);
    } else {
      v = m_.constNull(output.type);
      for (const auto& varying : output.packed) {
        Type* t = llvmType(varying.type);
        Value* part = loadOutput(varying.variable, varying.indices, t);
        for (unsigned i = 0; i < varyingWidth(t); ++i) {
          Value* lane = t->kind == Type::Vector ? b_->extractElement(part, cint(i)) : part;
          v = b_->insertElement(v, lane, cint(varying.qualifiers.component + i));
        }
      }
    }
    if (output.position && options_.flipVertexY)
      v = b_->insertElement(v, negate(b_->extractElement(v, cint(1))), cint(1));
    if (output.position && options_.convertClipDepth) {
      Value* depth = b_->binop(FAdd, b_->extractElement(v, cint(2)), b_->extractElement(v, cint(3)));
      v = b_->insertElement(v, b_->binop(FMul, depth, m_.constFloat(0.5f)), cint(2));
    }
    if (output.position && options_.positionInfToNan) {
      // positionInfToNan: an infinite x, y or z becomes NaN, so every non-finite coordinate culls the primitive (see
      // docs/bindings.md, "Non-finite positions"); w is left alone.
      for (unsigned c = 0; c < 3; ++c) {
        Value* bits = b_->cast(BitCast, b_->extractElement(v, cint(c)), i32_);
        Value* inf = b_->icmp(I_EQ, b_->binop(And, bits, cint(0x7F800000)), cint(0x7F800000));
        Value* fixed = b_->cast(BitCast, b_->select(inf, cint(0x7FC00000), bits), f32_);
        v = b_->insertElement(v, fixed, cint(c));
      }
    }
    if (retTy_->kind != Type::Struct) {
      b_->ret(v);
      return;
    }
    agg = b_->insertValue(agg, v, {uint32_t(i)});
  }
  b_->ret(agg);
}

// Metal has clip distances only. A cull distance culls a primitive whose vertices are all negative and leaves
// every other primitive whole, which a clip distance cannot express directly (it would cut straddling primitives
// at the zero crossing), and a vertex function sees one vertex. What it can do is move the zero crossing next to
// the vertices that are negative: the distance becomes -1 where the cull distance is negative and 2^30 elsewhere.
// The interpolated value is negative only within about 2^-30 (relative to the primitive) of the negative vertices:
// a primitive with all of them negative is clipped completely, any other keeps all its area but a sliver far below
// the rasteriser's own precision. The distances follow the real clip distances in air.clip_distance.
Value* Translator::clipAndCullDistances(const Pointer& p, int clipMember, int cullMember, Type* result) {
  Value* r = m_.constUndef(result);
  unsigned k = 0;
  auto member = [&](int m) {
    Value* ptr = b_->gep(llvmType(p.type), p.ptr, {cint(0), cint(m)}, true);
    return b_->load(llvmType(type(p.type).members[m]), ptr, 4);
  };
  if (clipMember >= 0) {
    Value* clip = member(clipMember);
    for (unsigned e = 0; e < clip->type->n; ++e) r = b_->insertValue(r, b_->extractValue(clip, {e}), {k++});
  }
  Value* cull = member(cullMember);
  Value* negative = m_.constFPBits(f32_, 0xBF800000);  // -1
  Value* positive = m_.constFPBits(f32_, 0x4E800000);  // 2^30
  for (unsigned e = 0; e < cull->type->n; ++e) {
    Value* d = b_->extractValue(cull, {e});
    r = b_->insertValue(r, b_->select(b_->fcmp(F_OLT, d, m_.constFPBits(f32_, 0)), negative, positive), {k++});
  }
  return r;
}

void Translator::finalizeMetadata() {
  auto S = [&](const std::string& s) { return m_.mdString(s); };
  auto I = [&](int64_t v) { return m_.mdValue(m_.constInt(i32_, v)); };
  auto N = [&](std::vector<Metadata*> ops) { return m_.mdNode(std::move(ops)); };
  auto flag = [&](int b, const char* k, int v) { return N({I(b), S(k), I(v)}); };
  std::vector<Metadata*> flags = {flag(1, "wchar_size", 4)};
  if (!legacyAir()) {
    flags.insert(flags.end(), {flag(7, "air.max_device_buffers", 31),
                              flag(7, "air.max_constant_buffers", 31), flag(7, "air.max_threadgroup_buffers", 31),
                              flag(7, "air.max_textures", kTextureSlots), flag(7, "air.max_read_write_textures", 8),
                              flag(7, "air.max_samplers", kSamplerSlots)});
  }
  m_.addNamedMD("llvm.module.flags", std::move(flags));
  const auto language = languageVersion();
  std::vector<Metadata*> args, outs;
  for (size_t i = 0; i < argMD_.size(); ++i) {
    std::vector<Metadata*> ops = {I(int64_t(i))};
    ops.insert(ops.end(), argMD_[i].begin(), argMD_[i].end());
    args.push_back(N(ops));
  }
  const bool framebufferFetch = !attachmentArgs_.empty() ||
      (legacyAir() ? platform_ != mtlb::Platform::MacOS : compute());
  if (legacyAir() || compute() || explicitFloatMode_) {
    m_.addNamedMD("air.compile_options",
                  {N({S("air.compile.denorms_disable")}), N({S("air.compile.fast_math_disable")}),
                   N({S(framebufferFetch ? "air.compile.framebuffer_fetch_enable"
                                         : "air.compile.framebuffer_fetch_disable")})});
  } else if (framebufferFetch) {
    m_.addNamedMD("air.compile_options", {N({S("air.compile.framebuffer_fetch_enable")})});
  }
  if (compute()) {
    // The maximum workgroup size lets the compiler budget registers for the declared dimensions.
    m_.addNamedMD("air.kernel",
                  {N({m_.mdValue(main_), N({}), N(args),
                      N({S("air.max_work_group_size"), I(int64_t(localSize_[0]) * localSize_[1] * localSize_[2])})})});
    writeFunctionConstantMetadata();
    m_.addNamedMD("llvm.ident", {N({S("spirv2air")})});
    m_.addNamedMD("air.version", {N({I(airVersion_.major), I(airVersion_.minor), I(0)})});
    m_.addNamedMD("air.language_version", {N({S("Metal"), I(language.major), I(language.minor), I(0)})});
    return;
  }
  for (const Output& o : outputs_) outs.push_back(N(o.md));
  bool vertex = model_ != spv::ExecutionModelFragment;  // vertex or post-tessellation vertex
  std::vector<Metadata*> fn = {m_.mdValue(main_), N(outs), N(args)};
  if (!vertex && earlyFragmentTests_) fn.push_back(S("early_fragment_tests"));
  if (tese())
    fn.push_back(N({S("air.patch"), S(patchDomain_ == PatchDomain::Quad ? "quad" : "triangle"),
                    S("air.patch_control_point"), I(controlPoints_)}));
  m_.addNamedMD(vertex ? "air.vertex" : "air.fragment", {N(fn)});
  writeFunctionConstantMetadata();
  m_.addNamedMD("llvm.ident", {N({S("spirv2air")})});
  m_.addNamedMD("air.version", {N({I(airVersion_.major), I(airVersion_.minor), I(0)})});
  m_.addNamedMD("air.language_version", {N({S("Metal"), I(language.major), I(language.minor), I(0)})});
}

void Translator::writeFunctionConstantMetadata() {
  if (emittedFunctionConstants_.empty()) return;
  // Match Apple's metallib output by recording only constants still loaded after optimization.
  std::set<const Value*> read;
  for (const Function* function : m_.functions)
    for (const BasicBlock* block : function->blocks)
      for (const Instruction* instruction : block->insts)
        if (instruction->op == Op::Load) read.insert(instruction->ops[0]);

  std::vector<Metadata*> entries;
  for (const auto& [index, constant] : emittedFunctionConstants_) {
    if (!read.count(constant.global)) {
      m_.globals.erase(std::find(m_.globals.begin(), m_.globals.end(), constant.global));
      continue;
    }
    entries.push_back(m_.mdNode({m_.mdValue(constant.global), m_.mdString(constant.typeName),
                                m_.mdString(constant.name), m_.mdValue(m_.constInt(i32_, index)),
                                m_.mdValue(m_.constInt(i1_, 1))}));
    fcEntries_.push_back({constant.name, constant.metalType, uint16_t(index), 1});
    if (constant.specialization) reflectedFunctionConstants_.push_back(*constant.specialization);
  }
  if (!entries.empty()) m_.addNamedMD("air.function_constants", entries);
}

// ---------------------------------------------------------------- body

Value* Translator::val(uint32_t id) const {
  if (id >= vals_.size() || !vals_[id]) fail("value %" + std::to_string(id) + " used before definition");
  return vals_[id];
}

BasicBlock* Translator::block(uint32_t label) {
  if (label >= vals_.size()) fail("label %" + std::to_string(label) + " out of range");
  // A block made for an id no OpLabel defines would stay empty, without the terminator every pass relies on.
  if (!labels_[label]) fail("label %" + std::to_string(label) + " is not defined in the function");
  if (blocks_.empty()) blocks_.resize(vals_.size());
  BasicBlock*& bb = blocks_[label];
  if (!bb) bb = m_.addBlock(bodyFunction_);
  return bb;
}

void Translator::translateFunction(size_t begin, size_t end) {
  firstLabel_ = kNone;
  phis_.clear();
  for (size_t i = begin + 1; i < end; ++i) {
    const Inst& in = insts_[i];
    switch (in.op) {
      case spv::OpLabel:
        if (firstLabel_ == kNone) firstLabel_ = in.operand(0);
        b_->setInsertBlock(block(in.operand(0)));
        keepBranch_ = false;
        break;
      case spv::OpVariable: {
        const SType& pt = type(in.operand(0));
        if (pt.storage != spv::StorageClassFunction) fail("function variable storage class");
        Pointer& p = ptrs_[in.operand(1)];
        p.kind = Pointer::Private;
        p.type = pt.elem;
        p.variable = in.operand(1);
        if (in.wc > 4 && readOnlyTable(in.operand(1), val(in.operand(3)), p)) break;
        p.ptr = entryB_->allocaInst(llvmType(pt.elem), 16);
        if (in.wc > 4) entryB_->store(val(in.operand(3)), p.ptr, 4);
        break;
      }
      case spv::OpFunctionParameter:
        if (bodyFunction_ == main_) fail("entry point function parameters");
        break;
      default: translate(in);
    }
  }
  entryB_->br(block(firstLabel_));
  // glslang writes only the blocks reachable from the entry (and dead merge and continue targets) but keeps the phi
  // entries that name the blocks it left out; xenia's guest shaders have them (spirv-val rejects such a module). No
  // edge comes from a block that does not exist, so the entry is dropped before its value, which may have been
  // defined only in that block, is read.
  for (auto& [phi, in] : phis_) {
    for (unsigned w = 3; w + 1 < in.wc; w += 2) {
      if (in.w[w + 1] < labels_.size() && !labels_[in.w[w + 1]]) continue;
      BasicBlock* predecessor = block(in.w[w + 1]);
      Value* incoming;
      if (phi->type->kind == Type::Pointer) {
        Builder edge(m_, predecessor);
        const size_t end = predecessor->insts.size();
        if (!end) fail("empty pointer phi predecessor");
        incoming = pointerValue(in.w[w], edge);
        // Address arithmetic for a phi operand belongs before the predecessor's terminator.
        std::rotate(predecessor->insts.begin() + end - 1, predecessor->insts.begin() + end, predecessor->insts.end());
      } else {
        incoming = val(in.w[w]);
      }
      phi->ops.push_back(incoming);
      phi->bbs.push_back(predecessor);
    }
  }
}

Type* Translator::texturePointerType(const SType& image, bool depth) {
  const auto dim = image.dim == spv::DimSubpassData || image.dim == spv::DimBuffer ? spv::Dim2D : image.dim;
  const unsigned key = dim | (image.arrayed ? kArrayedKey : 0) | (image.multisampled ? kMultisampledKey : 0);
  Type* handle = (depth ? depthTextureTypes_ : textureTypes_).at(key);
  return m_.ptrTy(handle, 1);
}

Type* Translator::resourceParameterType(uint32_t typeId) {
  const auto& resource = type(typeId);
  if (resource.op == spv::OpTypeSampler) return m_.ptrTy(samplerTy_, 2);
  const auto& image = resource.op == spv::OpTypeSampledImage ? type(resource.elem) : resource;
  if (image.op != spv::OpTypeImage || image.storageImage || image.dim == spv::DimSubpassData)
    fail("unsupported retained function resource parameter");
  return texturePointerType(image, image.depth);
}

void Translator::appendParameterTypes(uint32_t typeId, std::vector<Type*>& types) {
  const auto& parameter = type(typeId);
  const bool resourcePointer = parameter.op == spv::OpTypePointer &&
                               parameter.storage == spv::StorageClassUniformConstant;
  const uint32_t resourceTypeId = resourcePointer ? parameter.elem : typeId;
  const auto& resource = type(resourceTypeId);
  if (resourcePointer || resource.op == spv::OpTypeImage || resource.op == spv::OpTypeSampler ||
      resource.op == spv::OpTypeSampledImage) {
    types.push_back(resourceParameterType(resourceTypeId));
    if (resource.op == spv::OpTypeSampledImage && type(resource.elem).dim != spv::DimBuffer)
      types.push_back(m_.ptrTy(samplerTy_, 2));
    return;
  }
  if (parameter.op != spv::OpTypePointer) {
    types.push_back(llvmType(typeId));
    return;
  }
  switch (parameter.storage) {
    case spv::StorageClassPrivate:
    case spv::StorageClassFunction:
      types.push_back(m_.ptrTy(llvmType(parameter.elem)));
      return;
    case spv::StorageClassWorkgroup:
      types.push_back(m_.ptrTy(workgroupStorageType(llvmType(parameter.elem)), 3));
      return;
    default: fail("unsupported retained function pointer storage class");
  }
}

void Translator::bindParameter(const Inst& parameter, Function* function, size_t& index) {
  const uint32_t typeId = parameter.operand(0), id = parameter.operand(1);
  const auto& t = type(typeId);
  Value* value = function->args.at(index++);
  if (t.op == spv::OpTypePointer) {
    Pointer p;
    p.variable = id;
    p.type = t.elem;
    p.ptr = value;
    p.addrSpace = value->type->n;
    if (t.storage == spv::StorageClassUniformConstant) {
      p.kind = Pointer::Resource;
      const auto& resource = type(t.elem);
      if (resource.op == spv::OpTypeSampledImage && type(resource.elem).dim != spv::DimBuffer)
        p.sampler = function->args.at(index++);
    } else {
      p.kind = Pointer::Private;
    }
    ptrs_[id] = p;
    varType_[id] = typeId;
  } else if (t.op == spv::OpTypeSampledImage) {
    Value* sampler = type(t.elem).dim == spv::DimBuffer ? nullptr : function->args.at(index++);
    sampledImages_[id] = {value, sampler};
    sampledImageType_[id] = t.elem;
  } else {
    vals_[id] = value;
    if (t.op == spv::OpTypeImage) loadedImages_[id] = {typeId, ImageAccess::Sample};
  }
}

void Translator::captureEntryValues(FunctionBody& body, const std::unordered_set<Value*>& entryValues) {
  // Append entry-point arguments and local state as implicit parameters when a helper uses them or passes them to a callee.
  std::unordered_map<Value*, size_t> indices;
  std::vector<std::pair<Instruction*, unsigned>> uses;
  std::vector<Type*> types;
  for (BasicBlock* block : body.function->blocks) {
    for (Instruction* instruction : block->insts) {
      for (unsigned i = 0; i < instruction->ops.size(); ++i) {
        Value* value = instruction->ops[i];
        if (!entryValues.count(value)) continue;
        if (indices.try_emplace(value, types.size()).second) {
          body.captures.push_back(value);
          types.push_back(value->type);
        }
        uses.emplace_back(instruction, i);
      }
    }
  }
  const size_t first = body.function->args.size();
  m_.appendFunctionArguments(body.function, types);
  for (auto [instruction, i] : uses)
    instruction->ops[i] = body.function->args[first + indices.at(instruction->ops[i])];
}

void Translator::translateHelper(uint32_t id, FunctionBody& body,
                                 const std::unordered_set<Value*>& entryValues) {
  const uint32_t returnType = insts_[body.begin].operand(0);
  if (type(returnType).op == spv::OpTypePointer)
    fail("retained functions returning pointers are unsupported");
  std::vector<Type*> parameters;
  size_t end = body.begin + 1;
  for (; end < body.end && insts_[end].op == spv::OpFunctionParameter; ++end)
    appendParameterTypes(insts_[end].operand(0), parameters);
  body.function = m_.addFunction("spirv_fn_" + std::to_string(id), m_.fnTy(llvmType(returnType), parameters));
  body.function->linkage = Link_Internal;
  body.function->callingConv = Call_Fast;
  body.function->attrs = m_.attrList({Attr::get("nounwind"), Attr::str("frame-pointer", "all"),
                                      Attr::str("no-builtins")});
  size_t parameter = 0;
  for (size_t i = body.begin + 1; i < end; ++i)
    bindParameter(insts_[i], body.function, parameter);
  bodyFunction_ = body.function;
  auto* entry = m_.addBlock(body.function, "entry");
  entryB_ = std::make_unique<Builder>(m_, entry);
  b_ = std::make_unique<Builder>(m_, entry);
  translateFunction(end - 1, body.end);
  captureEntryValues(body, entryValues);
  helpers_.push_back(body.function);
}

void Translator::translateHelpers() {
  std::unordered_set<Value*> entryValues(main_->args.begin(), main_->args.end());
  entryValues.insert(entry_->insts.begin(), entry_->insts.end());
  auto entryBuilder = std::move(entryB_);
  auto bodyBuilder = std::move(b_);
  std::unordered_set<uint32_t> visiting;
  std::function<void(uint32_t)> lower = [&](uint32_t id) {
    auto found = functions_.find(id);
    if (found == functions_.end()) fail("call to an undefined SPIR-V function");
    auto& body = found->second;
    if (body.function) return;
    if (!visiting.insert(id).second) fail("recursive SPIR-V function call");
    for (size_t i = body.begin + 1; i < body.end; ++i)
      if (insts_[i].op == spv::OpFunctionCall) lower(insts_[i].operand(2));
    if (id != entryId_) translateHelper(id, body, entryValues);
    visiting.erase(id);
  };
  lower(entryId_);
  entryB_ = std::move(entryBuilder);
  b_ = std::move(bodyBuilder);
}

Value* Translator::functionCall(const Inst& in) {
  const auto found = functions_.find(in.operand(2));
  if (found == functions_.end() || !found->second.function)
    fail("call to an unlowered SPIR-V function");
  const auto& body = found->second;
  ValueList args;
  size_t parameter = body.begin + 1;
  for (unsigned w = 4; w < in.wc; ++w, ++parameter) {
    if (parameter >= body.end || insts_[parameter].op != spv::OpFunctionParameter)
      fail("too many SPIR-V function arguments");
    const uint32_t id = in.w[w];
    const auto& t = type(insts_[parameter].operand(0));
    if (t.op == spv::OpTypePointer) {
      const Pointer& p = ptrs_.at(id);
      if (t.storage == spv::StorageClassUniformConstant) {
        if (p.kind != Pointer::Resource) fail("invalid retained function resource pointer");
        const auto& resource = type(t.elem);
        args.push_back(loadResource(p));
        if (resource.op == spv::OpTypeSampledImage && type(resource.elem).dim != spv::DimBuffer)
          args.push_back(p.sampler);
      } else {
        if (p.kind != Pointer::Private || !p.ptr) fail("invalid retained function pointer");
        args.push_back(p.ptr);
      }
    } else if (t.op == spv::OpTypeSampledImage) {
      const auto sampled = sampledImages_.find(id);
      if (sampled == sampledImages_.end()) fail("invalid retained function sampled image");
      args.push_back(sampled->second.first);
      if (type(t.elem).dim != spv::DimBuffer) args.push_back(sampled->second.second);
    } else {
      args.push_back(val(id));
    }
  }
  args.insert(args.end(), body.captures.begin(), body.captures.end());
  const auto& types = body.function->fty->elems;
  if (args.size() != types.size()) fail("wrong number of SPIR-V function arguments");
  for (size_t i = 0; i < args.size(); ++i)
    if (!args[i] || args[i]->type != types[i]) fail("unsupported retained function argument type");
  return b_->call(body.function, args);
}

// ---------------------------------------------------------------- memory

Value* Translator::addOffset(Value* offset, Value* add) {
  auto* a = static_cast<Constant*>(offset);
  auto* b = static_cast<Constant*>(add);
  if (offset->vk == Value::Const && add->vk == Value::Const) return m_.constInt(i64_, int64_t(a->bits + b->bits));
  return b_->binop(Add, offset, add);
}

Value* Translator::byteAddress(const Pointer& p, Builder& builder) {
  const bool zero = p.offset->vk == Value::Const && static_cast<Constant*>(p.offset)->bits == 0;
  return zero ? p.ptr : builder.gep(i8_, p.ptr, {p.offset}, false);
}

Value* Translator::bufferAddress(const Pointer& p, Type* elem) {
  return b_->cast(BitCast, byteAddress(p, *b_), m_.ptrTy(elem, p.addrSpace));
}

Value* Translator::pointerValue(uint32_t id, Builder& builder, bool addressOnly) {
  const auto& p = ptrs_.at(id);
  const uint32_t pointerType = varType_.at(id);
  if (pointerType == kNone) fail("expected a pointer value");
  Type* t = llvmType(pointerType);
  if (p.kind == Pointer::Buffer && p.addrSpace == 1) {
    // An address is enough for a comparison. A pointer used for loads/stores also needs its layout.
    if (!addressOnly && p.matrix.stride) {
      const SType* pointee = &type(p.type);
      while (pointee->op == spv::OpTypeArray || pointee->op == spv::OpTypeRuntimeArray)
        pointee = &type(pointee->elem);
      if (pointee->op == spv::OpTypeMatrix || (pointee->op == spv::OpTypeVector && p.vectorStride))
        fail("variable buffer pointer with a strided matrix layout");
    }
    return byteAddress(p, builder);
  }
  if (p.kind == Pointer::Private && p.ptr->type == t) return p.ptr;
  if (p.kind == Pointer::Invalid) return val(id);  // Null and undefined pointers.
  fail("unsupported variable pointer address space");
}

Pointer Translator::pointerFromValue(const SType& t, Value* value) {
  Pointer p;
  p.type = t.elem;
  p.ptr = value;
  p.addrSpace = value->type->n;
  if (t.storage == spv::StorageClassStorageBuffer) {
    p.kind = Pointer::Buffer;
    p.offset = m_.constInt(i64_, 0);
  } else {
    p.kind = Pointer::Private;
  }
  return p;
}

uint32_t Translator::pointerStride(uint32_t id) const {
  const uint32_t typeId = varType_.at(id);
  if (typeId == kNone) fail("expected a pointer with an element stride");
  const uint32_t stride = decor_[typeId].stride;
  // Older modules can omit ArrayStride on a pointer whose access chain already supplies it.
  if (!stride && !ptrs_[id].elementStride) fail("buffer pointer without an element stride");
  return stride ? stride : ptrs_[id].elementStride;
}

Pointer Translator::pointerAccessChain(const Inst& in) {
  const uint32_t base = in.operand(2);
  const uint32_t element = in.operand(3);
  Pointer p = ptrs_[base];
  if (p.kind == Pointer::Buffer && p.addrSpace == 1) {
    if (!isConstant(element) || constU32(element) != 0) {
      Value* index = b_->cast(SExt, val(element), i64_);
      const auto stride = pointerStride(base);
      p.offset = addOffset(p.offset, b_->binop(Mul, index, m_.constInt(i64_, stride)));
      p.elementStride = stride;
    }
  } else if (p.kind == Pointer::Private && p.addrSpace == 3) {
    p.ptr = b_->gep(p.ptr->type->elem, p.ptr, {val(element)}, in.op == spv::OpInBoundsPtrAccessChain);
  } else {
    fail("OpPtrAccessChain requires a storage buffer or workgroup pointer");
  }
  return in.wc == 5 ? p : accessChain(p, in.w + 5, in.wc - 5);
}

Value* Translator::pointerDifference(const Inst& in) {
  const uint32_t lhs = in.operand(2), rhs = in.operand(3);
  Value* a = pointerValue(lhs, *b_, true);
  Value* b = pointerValue(rhs, *b_, true);
  if (a->type != b->type) fail("incompatible pointer types");
  Value* stride;
  if (a->type->n == 1) {
    stride = m_.constInt(i64_, pointerStride(lhs));
  } else if (a->type->n == 3) {
    auto* next = m_.constGEP(a->type->elem, m_.constNull(a->type), {m_.constInt(i64_, 1)}, false);
    stride = m_.constCast(PtrToInt, next, i64_);
  } else {
    fail("OpPtrDiff requires a storage buffer or workgroup pointer");
  }
  Value* bytes = b_->binop(Sub, b_->cast(PtrToInt, a, i64_), b_->cast(PtrToInt, b, i64_));
  Value* elements = b_->binop(SDiv, bytes, stride);
  return b_->cast(Trunc, elements, llvmType(in.operand(0)));
}

std::pair<Pointer, uint32_t> Translator::bufferElementLayout(Pointer p) {
  const SType& aggregate = type(p.type);
  uint32_t stride = decor_[p.type].stride;
  if (aggregate.op == spv::OpTypeMatrix) {
    if (!p.matrix.stride) fail("matrix without MatrixStride");
    const auto scalarBytes = type(type(aggregate.elem).elem).count / 8;
    stride = p.matrix.rowMajor ? scalarBytes : p.matrix.stride;
    p.vectorStride = p.matrix.rowMajor ? p.matrix.stride : 0;
  } else if (!stride) {
    fail("array without ArrayStride");
  }
  p.type = aggregate.elem;
  return {p, stride};
}

Pointer Translator::bufferMember(Pointer p, uint32_t index) {
  const auto& layout = memberDecor_.at(p.type);
  if (layout.offset.at(index) == kNone) fail("buffer member without Offset");
  p.offset = addOffset(p.offset, m_.constInt(i64_, layout.offset[index]));
  p.matrix = layout.matrices.at(index);
  p.vectorStride = 0;
  p.type = type(p.type).members.at(index);
  return p;
}

Value* Translator::loadBuffer(Pointer p, bool isVolatile) {
  const SType& t = type(p.type);
  switch (t.op) {
    case spv::OpTypeInt: case spv::OpTypeFloat:
      return b_->load(t.llvm, bufferAddress(p, t.llvm), t.count / 8, "", isVolatile);
    case spv::OpTypeVector: {
      const auto scalarBytes = type(t.elem).count / 8;
      if (!p.vectorStride || p.vectorStride == scalarBytes)
        return b_->load(t.llvm, bufferAddress(p, t.llvm), scalarBytes, "", isVolatile);
      Value* vector = m_.constUndef(t.llvm);
      Pointer lane = p;
      lane.type = t.elem;
      for (uint32_t i = 0; i < t.count; ++i) {
        lane.offset = addOffset(p.offset, m_.constInt(i64_, int64_t(i) * p.vectorStride));
        vector = b_->insertElement(vector, loadBuffer(lane, isVolatile), cint(i));
      }
      return vector;
    }
    case spv::OpTypeArray: case spv::OpTypeMatrix: {
      auto [element, stride] = bufferElementLayout(p);
      Value* agg = m_.constUndef(llvmType(p.type));
      for (uint32_t i = 0; i < t.count; ++i) {
        element.offset = addOffset(p.offset, m_.constInt(i64_, int64_t(i) * stride));
        agg = b_->insertValue(agg, loadBuffer(element, isVolatile), {i});
      }
      return agg;
    }
    case spv::OpTypeStruct: {
      Value* agg = m_.constUndef(llvmType(p.type));
      for (uint32_t i = 0; i < t.members.size(); ++i)
        agg = b_->insertValue(agg, loadBuffer(bufferMember(p, i), isVolatile), {i});
      return agg;
    }
    default: fail("buffer load of type op " + std::to_string(t.op));
  }
}

void Translator::storeBuffer(Pointer p, Value* value, bool isVolatile) {
  const SType& t = type(p.type);
  switch (t.op) {
    case spv::OpTypeInt: case spv::OpTypeFloat:
      b_->store(value, bufferAddress(p, t.llvm), t.count / 8, isVolatile);
      return;
    case spv::OpTypeVector: {
      const auto scalarBytes = type(t.elem).count / 8;
      if (!p.vectorStride || p.vectorStride == scalarBytes) {
        b_->store(value, bufferAddress(p, t.llvm), scalarBytes, isVolatile);
        return;
      }
      Pointer lane = p;
      lane.type = t.elem;
      for (uint32_t i = 0; i < t.count; ++i) {
        lane.offset = addOffset(p.offset, m_.constInt(i64_, int64_t(i) * p.vectorStride));
        storeBuffer(lane, b_->extractElement(value, cint(i)), isVolatile);
      }
      return;
    }
    case spv::OpTypeArray: case spv::OpTypeMatrix: {
      auto [element, stride] = bufferElementLayout(p);
      for (uint32_t i = 0; i < t.count; ++i) {
        element.offset = addOffset(p.offset, m_.constInt(i64_, int64_t(i) * stride));
        storeBuffer(element, b_->extractValue(value, {i}), isVolatile);
      }
      return;
    }
    case spv::OpTypeStruct:
      for (uint32_t i = 0; i < t.members.size(); ++i)
        storeBuffer(bufferMember(p, i), b_->extractValue(value, {i}), isVolatile);
      return;
    default: fail("buffer store of type op " + std::to_string(t.op));
  }
}

// A variable that is only ever read keeps its initializer in a constant address space global: a private copy would
// be stored to every invocation's stack before a dynamically indexed read (a lookup table) could load from it.
bool Translator::readOnlyTable(uint32_t var, Value* init, Pointer& p) {
  if (stored_[var] || init->vk != Value::Const) return false;
  p.addrSpace = 2;
  p.ptr = m_.addGlobal("table" + std::to_string(var), llvmType(p.type), 2, static_cast<Constant*>(init), 16,
                       airbc::Link_Internal, 1, true);
  return true;
}

bool Translator::isFunctionConstant(uint32_t var) const {
  return options_.graphics.functionConstantSet >= 0 &&
         decor_[var].set == uint32_t(options_.graphics.functionConstantSet);
}

GlobalVariable* Translator::addFunctionConstant(uint32_t index, Type* type, unsigned align, const char* typeName,
                                                const char* mangledType, uint8_t metalType,
                                                std::optional<FunctionConstant> specialization) {
  if (index > UINT16_MAX) fail("Metal function constant index exceeds 65535");
  const auto existing = emittedFunctionConstants_.find(index);
  if (existing != emittedFunctionConstants_.end()) {
    if (existing->second.metalType != metalType) fail("Metal function constant index collision " + std::to_string(index));
    return existing->second.global;
  }

  std::string name = "spirv2air_fc_" + std::to_string(index);
  auto* global = m_.addGlobal("_Z" + std::to_string(name.size()) + name + ".MTL_FC_INIT_" +
                              std::to_string(index) + "_" + mangledType,
                              type, 2, m_.constUndef(type), align, Link_Internal, 1, true);
  global->externallyInitialized = true;
  global->section = "air.fc_initializer";
  emittedFunctionConstants_.emplace(index, EmittedFunctionConstant{
      global, std::move(name), typeName, metalType, specialization});
  return global;
}

void Translator::loadScalarFunctionConstants() {
  for (const auto& [id, scalar] : scalarFunctionConstants_) {
    const bool isBool = scalar.kind == FunctionConstantType::Bool;
    // Metal stores bool function constants as i8, while SPIR-V boolean values use i1 in AIR.
    Type* type = isBool ? m_.intTy(8) : scalar.type;
    const unsigned align = isBool ? 1 : 4;
    const uint32_t bits = scalar.constant.bits;
    FunctionConstant constant{scalar.constant.specId, scalar.kind, {}};
    GlobalVariable* global = nullptr;
    switch (scalar.kind) {
      case FunctionConstantType::Bool:
        constant.defaultValue.boolean = bits != 0;
        global = addFunctionConstant(constant.specId, type, align, "bool", "b", 53, constant);
        break;
      case FunctionConstantType::Int32:
        constant.defaultValue.i32 = 0;
        std::memcpy(&constant.defaultValue.i32, &bits, sizeof(bits));
        global = addFunctionConstant(constant.specId, type, align, "int", "i", 29, constant);
        break;
      case FunctionConstantType::UInt32:
        constant.defaultValue.u32 = bits;
        global = addFunctionConstant(constant.specId, type, align, "uint", "j", 33, constant);
        break;
      case FunctionConstantType::Float32:
        constant.defaultValue.f32 = 0.0f;
        std::memcpy(&constant.defaultValue.f32, &bits, sizeof(bits));
        global = addFunctionConstant(constant.specId, type, align, "float", "f", 3, constant);
        break;
    }
    Value* value = b_->load(type, global, align);
    vals_[id] = isBool ? b_->cast(Trunc, value, i1_) : value;
  }
}

// The value of function constant `binding`. Apple's compiler reads a `constant uint4 x [[function_constant(N)]]`
// through an internal global that a static initializer fills from an "air.fc_initializer" constant, which Metal
// replaces with the value given at specialization. Here the shader reads that constant directly.
Value* Translator::functionConstant(uint32_t binding) {
  if (auto baked = options_.graphics.functionConstantValues.find(binding);
      baked != options_.graphics.functionConstantValues.end()) {
    std::vector<Constant*> lanes;
    for (uint32_t lane : baked->second) lanes.push_back(m_.constInt(i32_, int64_t(int32_t(lane))));
    return m_.constAggregate(m_.vecTy(i32_, 4), lanes);
  }
  Type* type = m_.vecTy(i32_, 4);
  auto* global = addFunctionConstant(binding, type, 16, "uint4", "Dv4_j", 36);
  return b_->load(type, global, 16);
}

// Private and threadgroup pointers follow the LLVM layout of their value type.
unsigned localAlignment(const Type* t) {
  if (t->kind == Type::Half) return 2;
  if (t->kind == Type::Int) return std::min(4u, (t->n + 7) / 8);
  if (t->kind == Type::Array || t->kind == Type::Vector) return localAlignment(t->elem);
  if (t->kind == Type::Struct) {
    unsigned alignment = 1;
    for (const Type* member : t->elems) alignment = std::max(alignment, localAlignment(member));
    return alignment;
  }
  return 4;
}

Value* Translator::convertWorkgroupValue(Value* value, Type* target) {
  if (value->type == target) return value;
  if (target->kind == Type::Int || target->kind == Type::Vector)
    return b_->cast(scalarType(value->type) == i1_ ? ZExt : Trunc, value, target);
  Value* converted = m_.constUndef(target);
  const bool structure = target->kind == Type::Struct;
  const unsigned count = structure ? target->elems.size() : target->n;
  for (unsigned i = 0; i < count; ++i) {
    Type* element = structure ? target->elems[i] : target->elem;
    Value* part = convertWorkgroupValue(b_->extractValue(value, {i}), element);
    converted = b_->insertValue(converted, part, {i});
  }
  return converted;
}

Value* Translator::load(const Pointer& p, bool isVolatile) {
  if (isVolatile && p.kind != Pointer::Buffer) fail("volatile load requires a buffer pointer");
  switch (p.kind) {
    case Pointer::Private: {
      Type* t = llvmType(p.type);
      Type* memoryType = p.boolVectorIndex || p.addrSpace == 3 ? p.ptr->type->elem : t;
      Value* value = b_->load(memoryType, p.ptr, localAlignment(memoryType));
      if (p.boolVectorIndex) value = b_->extractElement(value, p.boolVectorIndex);
      return convertWorkgroupValue(value, t);
    }
    case Pointer::Buffer: return loadBuffer(p, isVolatile);
    case Pointer::Resource: return loadResource(p);
    case Pointer::Attachment: return main_->args[attachmentArgs_.at(p.variable)];
    case Pointer::FunctionConstant: {
      Value* v = functionConstant(decor_[p.variable].binding);
      const SType& t = type(p.type);
      if (t.op == spv::OpTypeStruct) return b_->insertValue(m_.constUndef(llvmType(p.type)), v, {0});
      if (t.op == spv::OpTypeVector) return v;
      return b_->extractElement(v, p.fcIndex ? p.fcIndex : cint(p.fcComponent));
    }
    default: fail("load through an unknown pointer");
  }
}

void Translator::store(const Pointer& p, Value* v, bool isVolatile) {
  if (isVolatile && p.kind != Pointer::Buffer) fail("volatile store requires a buffer pointer");
  switch (p.kind) {
    case Pointer::Private:
      if (p.addrSpace == 3) v = convertWorkgroupValue(v, p.ptr->type->elem);
      if (p.boolVectorIndex) {
        Type* t = p.ptr->type->elem;
        Value* vector = b_->load(t, p.ptr, localAlignment(t));
        v = b_->insertElement(vector, v, p.boolVectorIndex);
      }
      b_->store(v, p.ptr, localAlignment(v->type));
      return;
    case Pointer::Buffer: storeBuffer(p, v, isVolatile); return;
    default: fail("store through this pointer");
  }
}

Pointer Translator::accessChain(const Pointer& base, const uint32_t* idx, unsigned n) {
  Pointer r = base;
  const bool resourceArray = base.kind == Pointer::Resource && type(base.type).op == spv::OpTypeArray;
  if (n && (base.kind == Pointer::BufferArray || resourceArray)) {
    const auto& descriptors = type(base.type);
    if (resourceArray && !directResources())
      fail("descriptor arrays require direct resource bindings");
    if (resourceArray && directTextureArrayArgs_.count(base.variable)) {
      if (n != 1) fail("access chain into an opaque resource");
      if (isConstant(idx[0]) && constU32(idx[0]) >= descriptors.count)
        fail("descriptor array index out of range");
      Type* arrayType = base.ptr->type->elem;
      Value* index = val(idx[0]);
      Value* element = b_->gep(arrayType, base.ptr, {cint(0), index}, true);
      r.ptr = b_->load(arrayType->elem, element, 8);
      r.type = descriptors.elem;
      return r;
    }
    const auto* resource = resourceArray ? &directResourceArgs_.at(base.variable) : nullptr;
    const unsigned count = resource ? unsigned(resource->size()) : descriptors.count;
    const unsigned firstSlot = resource ? 0 : binding(base.variable).buffer;
    const auto setElement = [&](unsigned i, Value* condition) {
      const auto select = [&](Value* element, Value* previous) {
        return condition ? b_->select(condition, element, previous) : element;
      };
      const unsigned arg = resource ? (*resource)[i].primary : directBuffers_[firstSlot + i].arg;
      r.ptr = select(main_->args[arg], r.ptr);
      if (r.sampler) r.sampler = select(main_->args[(*resource)[i].sampler], r.sampler);
      if (r.bufferSlot) r.bufferSlot = select(cint(firstSlot + i), r.bufferSlot);
    };
    if (isConstant(idx[0])) {
      const uint32_t element = constU32(idx[0]);
      if (element >= descriptors.count) fail("descriptor array index out of range");
      setElement(element, nullptr);
    } else {
      Value* index = val(idx[0]);
      for (unsigned i = 1; i < count; ++i)
        setElement(i, b_->icmp(I_EQ, index, m_.constInt(index->type, i)));
    }
    r.type = descriptors.elem;
    if (resourceArray) {
      if (n != 1) fail("access chain into an opaque resource");
      return r;
    }
    r.kind = Pointer::Buffer;
    return accessChain(r, idx + 1, n - 1);
  }
  uint32_t t = base.type;
  if (base.kind == Pointer::Private) {
    ValueList gidx{cint(0)};
    for (unsigned k = 0; k < n; ++k) {
      const SType& st = type(t);
      if (st.op == spv::OpTypeStruct) {
        uint32_t m = constU32(idx[k]);
        gidx.push_back(cint(m));
        t = st.members.at(m);
      } else if (st.op == spv::OpTypeArray || st.op == spv::OpTypeVector || st.op == spv::OpTypeMatrix) {
        Value* index = val(idx[k]);
        if (base.addrSpace != 3 && st.op == spv::OpTypeVector && st.llvm->elem == i1_)
          r.boolVectorIndex = index;
        else
          gidx.push_back(index);
        t = st.elem;
      } else {
        fail("access chain into type op " + std::to_string(st.op));
      }
    }
    if (!r.boolVectorIndex || gidx.size() > 1)
      r.ptr = b_->gep(base.ptr->type->elem, base.ptr, gidx, true);
  } else if (base.kind == Pointer::Buffer) {
    Value* off = base.offset;
    for (unsigned k = 0; k < n; ++k) {
      const SType& st = type(t);
      if (st.op == spv::OpTypeStruct) {
        uint32_t m = constU32(idx[k]);
        const auto& md = memberDecor_.at(t);
        if (md.offset.at(m) == kNone) fail("buffer member without Offset");
        off = addOffset(off, m_.constInt(i64_, md.offset[m]));
        r.matrix = md.matrices.at(m);
        r.vectorStride = 0;
        r.elementStride = 0;
        t = st.members.at(m);
        continue;
      }
      uint32_t stride;
      if (st.op == spv::OpTypeArray || st.op == spv::OpTypeRuntimeArray) stride = decor_[t].stride;
      else if (st.op == spv::OpTypeVector)
        stride = r.vectorStride ? r.vectorStride : type(st.elem).count / 8;
      else if (st.op == spv::OpTypeMatrix) {
        if (!r.matrix.stride) fail("matrix without MatrixStride");
        const auto scalarBytes = type(type(st.elem).elem).count / 8;
        stride = r.matrix.rowMajor ? scalarBytes : r.matrix.stride;
        r.vectorStride = r.matrix.rowMajor ? r.matrix.stride : 0;
      }
      else fail("access chain into type op " + std::to_string(st.op));
      if (!stride) fail("array without ArrayStride");
      r.elementStride = stride;
      if (isConstant(idx[k])) {
        off = addOffset(off, m_.constInt(i64_, int64_t(constU32(idx[k])) * stride));
      } else {
        Value* i = b_->cast(ZExt, val(idx[k]), i64_);
        if (stride != 1) i = b_->binop(Mul, i, m_.constInt(i64_, stride));
        off = addOffset(off, i);
      }
      t = st.elem;
    }
    r.offset = off;
  } else if (base.kind == Pointer::FunctionConstant) {
    // Block member 0, then at most one component of the uint4.
    for (unsigned k = 0; k < n; ++k) {
      const SType& st = type(t);
      if (st.op == spv::OpTypeStruct) {
        if (!isConstant(idx[k]) || constU32(idx[k]) != 0) fail("function constant block member other than 0");
        t = st.members[0];
      } else if (st.op == spv::OpTypeVector) {
        if (isConstant(idx[k])) {
          if (constU32(idx[k]) >= st.count) fail("function constant component out of range");
          r.fcComponent = int(constU32(idx[k]));
        } else {
          r.fcIndex = b_->binop(And, val(idx[k]), cint(int(st.count) - 1));
        }
        t = st.elem;
      } else {
        fail("access chain into type op " + std::to_string(st.op) + " of a function constant");
      }
    }
  } else {
    fail("access chain into a resource");
  }
  r.type = t;
  return r;
}

Value* Translator::arrayLength(const Pointer& p, uint32_t member) {
  if (p.kind != Pointer::Buffer || !p.bufferSlot) fail("OpArrayLength requires a direct storage block pointer");
  const auto& block = type(p.type);
  if (block.op != spv::OpTypeStruct || uint64_t(member) + 1 != block.members.size() ||
      type(block.members[member]).op != spv::OpTypeRuntimeArray)
    fail("OpArrayLength requires the last member of a storage block to be a runtime array");
  const uint32_t memberOffset = memberDecor_.at(p.type).offset.at(member);
  const uint32_t stride = decor_[block.members[member]].stride;
  if (memberOffset == kNone || !stride) fail("OpArrayLength requires Offset and ArrayStride decorations");

  Value* table = main_->args[argBufferSizes_];
  Type* entryType = m_.vecTy(i32_, 2);
  Value* address = b_->gep(entryType, table, {p.bufferSlot}, true);
  Value* size = b_->cast(BitCast, b_->load(entryType, address, 8), i64_);
  Value* offset = addOffset(p.offset, m_.constInt(i64_, memberOffset));
  Value* bytes = b_->select(b_->icmp(I_UGT, size, offset), b_->binop(Sub, size, offset), m_.constInt(i64_, 0));
  return b_->cast(Trunc, b_->binop(UDiv, bytes, m_.constInt(i64_, stride)), i32_);
}

Value* Translator::loadResource(const Pointer& p) {
  if (p.ptr || directResources()) return p.ptr;
  const Decorations& d = decor_[p.variable];
  const SType& t = type(p.type);
  bool sampler = t.op == spv::OpTypeSampler;
  // The stage's index buffer holds one {texture heap index, sampler heap index} pair per binding.
  Value* slot = b_->gep(i8_, textureIndices_, {m_.constInt(i64_, options_.graphics.textureIndexStride * d.binding +
                                  (sampler ? options_.graphics.samplerIndexOffset : options_.graphics.textureIndexOffset))}, true);
  Value* index = b_->load(i32_, b_->cast(BitCast, slot, m_.ptrTy(i32_, 1)), 4);
  Value* heap = b_->cast(BitCast, main_->args[sampler ? argSmpHeap_ : argResHeap_], m_.ptrTy(i8_, 2));
  Value* entry = b_->gep(i8_, heap, {b_->cast(SExt, b_->binop(Mul, index, cint(options_.graphics.descriptorStride)), i64_)}, true);
  uint32_t handleOffset = sampler ? options_.graphics.samplerHandleOffset : options_.graphics.textureHandleOffset;
  if (handleOffset) entry = b_->gep(i8_, entry, {m_.constInt(i64_, handleOffset)}, true);
  Type* handle = sampler ? m_.ptrTy(samplerTy_, 2) : texturePointerType(t, false);
  return b_->load(handle, b_->cast(BitCast, entry, m_.ptrTy(handle, 2)), 8);
}

// ---------------------------------------------------------------- arithmetic helpers

Value* Translator::splat(Value* s, unsigned n) {
  Type* vt = m_.vecTy(s->type, n);
  Value* v = b_->insertElement(m_.constUndef(vt), s, cint(0));
  std::vector<Constant*> zeros(n, m_.constInt(i32_, 0));
  return b_->shuffleVector(v, m_.constUndef(vt), m_.constAggregate(m_.vecTy(i32_, n), zeros));
}

Value* Translator::leadingComponents(Value* value, unsigned count) {
  if (value->type->kind != Type::Vector || value->type->n == count) return value;
  if (count == 1) return b_->extractElement(value, cint(0));
  std::vector<Constant*> lanes;
  for (unsigned i = 0; i < count; ++i) lanes.push_back(m_.constInt(i32_, i));
  return b_->shuffleVector(value, value, m_.constAggregate(m_.vecTy(i32_, count), lanes));
}

Value* Translator::dot(Value* lhs, Value* rhs) {
  Value* result = nullptr;
  for (unsigned i = 0; i < lhs->type->n; ++i) {
    Value* product = b_->binop(FMul, b_->extractElement(lhs, cint(i)), b_->extractElement(rhs, cint(i)));
    result = result ? b_->binop(FAdd, result, product) : product;
  }
  return result;
}

Value* Translator::matrixTimesVector(Value* matrix, Value* vector) {
  Value* result = nullptr;
  for (unsigned i = 0; i < matrix->type->n; ++i) {
    Value* column = b_->extractValue(matrix, {i});
    Value* term = b_->binop(FMul, column, splat(b_->extractElement(vector, cint(i)), column->type->n));
    result = result ? b_->binop(FAdd, result, term) : term;
  }
  return result;
}

Value* Translator::negate(Value* value) {
  if (!legacyAir()) return b_->fneg(value);
  Type* scalar = scalarType(value->type);
  Constant* negativeZero = m_.constFPBits(scalar, scalar == f16_ ? 0x8000 : 0x80000000);
  if (value->type->kind == Type::Vector)
    negativeZero = m_.constAggregate(value->type, std::vector<Constant*>(value->type->n, negativeZero));
  return b_->binop(FSub, negativeZero, value);
}

template <class F> Value* Translator::perComponent(ValueRef ops, F&& f) {
  Type* t = ops[0]->type;
  ValueList s;
  if (t->kind != Type::Vector) {
    for (Value* o : ops) s.push_back(o);
    return f(s);
  }
  Value* r = nullptr;
  for (unsigned c = 0; c < t->n; ++c) {
    s.clear();
    for (Value* o : ops) s.push_back(o->type->kind == Type::Vector ? b_->extractElement(o, cint(c)) : o);
    Value* e = f(s);
    if (!r) r = m_.constUndef(m_.vecTy(e->type, t->n));
    r = b_->insertElement(r, e, cint(c));
  }
  return r;
}

Function* Translator::declare(const std::string& name, Type* ret, const std::vector<Type*>& params,
                              AttrClass cls) {
  Function*& f = decls_[name];
  if (f) return f;
  const AttrList*& list = classAttrs_[int(cls)];
  if (!list) {
    std::vector<Attr> a;
    // The attribute sets Apple's compiler writes on the declarations of these intrinsics for MSL (clean Q30): ALU, math,
    // bit and convert intrinsics are pure; derivatives, SIMD and barrier operations are convergent; implicit-LOD
    // samples and LOD queries are convergent reads of their arguments, while explicit-gradient samples, reads and
    // gathers are not convergent; atomics and discard only promise progress.
    if (legacyAir()) {
      a = {Attr::get("nounwind")};
      if (cls == AttrClass::Texture || cls == AttrClass::TextureRead || cls == AttrClass::TextureWrite)
        a.push_back(Attr::get("argmemonly"));
      if (cls == AttrClass::Texture || cls == AttrClass::TextureRead)
        a.push_back(Attr::get("readonly"));
      if (cls == AttrClass::Texture || cls == AttrClass::Derivative || cls == AttrClass::Barrier)
        a.push_back(Attr::get("convergent"));
      if (cls == AttrClass::Pure) a.push_back(Attr::get("readnone"));
    } else switch (cls) {
      case AttrClass::Pure:
      case AttrClass::Bits:
        a = {Attr::get("mustprogress"), Attr::get("nofree"),   Attr::get("nosync"),
             Attr::get("nounwind"),     Attr::get("readnone"), Attr::get("willreturn")};
        break;
      case AttrClass::Texture:
        a = {Attr::get("argmemonly"), Attr::get("convergent"), Attr::get("mustprogress"), Attr::get("nofree"),
             Attr::get("nounwind"),   Attr::get("readonly"),   Attr::get("willreturn")};
        break;
      case AttrClass::TextureRead:
        a = {Attr::get("argmemonly"), Attr::get("mustprogress"), Attr::get("nofree"),
             Attr::get("nounwind"),   Attr::get("readonly"),     Attr::get("willreturn")};
        break;
      case AttrClass::TextureWrite:
        a = {Attr::get("argmemonly"), Attr::get("mustprogress"), Attr::get("nounwind"), Attr::get("willreturn")};
        break;
      case AttrClass::Derivative:
      case AttrClass::Barrier:
        a = {Attr::get("convergent"), Attr::get("mustprogress"), Attr::get("nounwind"), Attr::get("willreturn")};
        break;
      case AttrClass::Discard:
      case AttrClass::TextureFence:
      case AttrClass::Atomic:
        a = {Attr::get("mustprogress"), Attr::get("nounwind"), Attr::get("willreturn")};
        break;
      case AttrClass::Count:
        fail("invalid AIR intrinsic attributes");
    }
    list = m_.attrList(a);
  }
  f = m_.addFunction(name, m_.fnTy(ret, params));
  f->attrs = list;
  f->unnamedAddr = 2;
  return f;
}

Function* Translator::intrinsicDecl(const std::string& name, Type* ret, ValueRef args,
                                    AttrClass cls) {
  if (legacyAir() && !(name.compare(0, 9, "air.simd_") == 0 && name != "air.simd_is_helper_thread" &&
                       !(airVersion_ < mtlb::Version{2, 2})) &&
      name.compare(0, 19, "air.sample_texture_") != 0 &&
      name.compare(0, 17, "air.sample_depth_") != 0 && name.compare(0, 17, "air.gather_depth_") != 0 &&
      name.compare(0, 19, "air.gather_texture_") != 0 &&
      name.compare(0, 25, "air.gather_compare_depth_") != 0 &&
      name.compare(0, 15, "air.read_depth_") != 0 &&
      name.compare(0, 17, "air.read_texture_") != 0 && name.compare(0, 18, "air.write_texture_") != 0 &&
      name.compare(0, 18, "air.fence_texture_") != 0 && name.compare(0, 8, "air.get_") != 0 &&
      name.compare(0, 13, "llvm.fmuladd.") != 0) {
    // These signatures match the output of the Apple compiler targeting Metal 2.1.
    static constexpr const char* legacyIntrinsics[] = {
        "air.atomic.global.add.u.i32", "air.atomic.global.load.i32", "air.atomic.global.store.i32",
        "air.atomic.global.and.u.i32", "air.atomic.global.max.s.i32", "air.atomic.global.max.u.i32",
        "air.atomic.global.min.s.i32", "air.atomic.global.min.u.i32", "air.atomic.global.or.u.i32",
        "air.atomic.global.xor.u.i32",
        "air.atomic.global.sub.u.i32",
        "air.atomic.global.xchg.i32", "air.atomic.local.xchg.i32",
        "air.atomic.local.load.i32", "air.atomic.local.store.i32",
        "air.atomic.local.add.u.i32", "air.atomic.local.and.u.i32", "air.atomic.local.max.s.i32",
        "air.atomic.local.max.u.i32", "air.atomic.local.min.s.i32", "air.atomic.local.min.u.i32",
        "air.atomic.local.or.u.i32", "air.atomic.local.xor.u.i32",
        "air.abs_diff.s.i32", "air.abs_diff.u.i32", "air.add_sat.s.i32", "air.add_sat.u.i32",
        "air.clz.i32", "air.ctz.i32", "air.hadd.s.i32", "air.hadd.u.i32",
        "air.rhadd.s.i32", "air.rhadd.u.i32", "air.sub_sat.s.i32", "air.sub_sat.u.i32",
        "air.convert.f.f32.s.i32", "air.convert.f.f32.u.i1", "air.convert.s.i32.f.f32",
        "air.convert.u.i32.f.f32", "air.convert.u.v2i32.f.v2f32", "air.discard_fragment", "air.dot.v2f32", "air.dot.v3f32",
        "air.dot.v4f32", "air.extract_bits.s.i32", "air.extract_bits.u.i32",
        "air.fast_acos.f32", "air.fast_atan2.f32", "air.fast_ceil.f32",
        "air.fast_clamp.f32", "air.fast_cos.f32", "air.fast_exp.f32", "air.fast_fabs.f32",
        "air.fast_floor.f32", "air.fast_fmax.f32", "air.fast_fmin.f32", "air.fast_pow.f32",
        "air.fast_acosh.f32", "air.fast_asinh.f32", "air.fast_atanh.f32", "air.fast_cosh.f32",
        "air.fast_round.f32", "air.fast_sinh.f32", "air.fast_tanh.f32",
        "air.fma.f32",
        "air.acos.f32", "air.asin.f32", "air.atan.f32", "air.cos.f32", "air.exp.f32", "air.exp2.f32",
        "air.fabs.f32", "air.log.f32", "air.log2.f32", "air.pow.f32", "air.rsqrt.f32", "air.sin.f32", "air.sqrt.f32", "air.tan.f32",
        "air.acosh.f32", "air.asinh.f32", "air.atan2.f32", "air.atanh.f32", "air.ceil.f32",
        "air.clamp.f32", "air.cosh.f32", "air.fmax.f32", "air.fmin.f32", "air.fmod.f32", "air.rint.f32",
        "air.round.f32", "air.sinh.f32", "air.tanh.f32",
        "air.acos.f16", "air.acosh.f16", "air.asin.f16", "air.asinh.f16", "air.atan.f16",
        "air.atan2.f16", "air.atanh.f16", "air.ceil.f16", "air.clamp.f16", "air.cos.f16",
        "air.cosh.f16", "air.exp.f16", "air.exp2.f16", "air.fabs.f16", "air.floor.f16",
        "air.fma.f16", "air.fmax.f16", "air.fmin.f16", "air.fmod.f16", "air.log.f16", "air.log2.f16",
        "air.pow.f16", "air.rint.f16", "air.rsqrt.f16", "air.sin.f16", "air.sinh.f16",
        "air.sqrt.f16", "air.tan.f16", "air.tanh.f16",
        "air.fast_rint.f32", "air.fast_rsqrt.f32", "air.fast_sin.f32", "air.fast_sqrt.f32",
        "air.get_sample_position.v2f32", "air.dfdx.f32", "air.dfdy.f32", "air.floor.f32", "air.fwidth.f32", "air.fwidth.v2f32",
        "air.fwidth.v3f32", "air.fwidth.v4f32", "air.quad_shuffle.f32",
        "air.insert_bits.u.i32", "air.max.s.i32", "air.max.u.i32", "air.min.s.i32",
        "air.mul_hi.s.i32", "air.mul_hi.u.i32",
        "air.min.u.i32", "air.mix.f32", "air.popcount.i32", "air.reverse_bits.i32",
        "air.pack.snorm2x16.v2f32", "air.pack.snorm4x8.v4f32", "air.pack.unorm2x16.v2f32",
        "air.pack.unorm4x8.v4f32", "air.unpack.snorm2x16.v2f32", "air.unpack.snorm4x8.v4f32",
        "air.unpack.unorm2x16.v2f32", "air.unpack.unorm4x8.v4f32",
        "air.sample_compare_depth_2d.f32",
        "air.sample_compare_depth_2d_array.f32", "air.sample_compare_depth_2d_array_grad.f32",
        "air.sample_compare_depth_cube.f32",
        "air.sample_compare_depth_cube_array.f32", "air.trunc.f32", "air.wg.barrier",
    };
    const bool narrowConversion = name.compare(0, 12, "air.convert.") == 0 &&
                                  (name.find("f16") != std::string::npos || name.find("i16") != std::string::npos);
    if (!narrowConversion &&
        std::find(std::begin(legacyIntrinsics), std::end(legacyIntrinsics), name) == std::end(legacyIntrinsics))
      fail("intrinsic outside the legacy AIR subset: " + name);
  }
  if (auto it = decls_.find(name); it != decls_.end()) return it->second;
  std::vector<Type*> params;
  for (Value* v : args) params.push_back(v->type);
  return declare(name, ret, params, cls);
}

Value* Translator::intrinsic(const std::string& name, Type* ret, ValueRef args, AttrClass cls,
                             uint8_t fmf) {
  return b_->call(intrinsicDecl(name, ret, args, cls), args, nullptr, "", fmf);
}

Value* Translator::fast(const char* op, ValueRef args) {
  // Use precise AIR intrinsics for compute shaders and explicit floating-point execution modes.
  return perComponent(args, [&](const ValueList& s) -> Value* {
    if (s[0]->type == f16_) {
      if (!explicitFloatMode_)
        return intrinsic(std::string("air.") + op + ".f16", f16_, s, AttrClass::Pure);
      // Some native half intrinsics discard the sign of zero even with fast math off.
      ValueList wide;
      for (Value* value : s) wide.push_back(b_->cast(FPExt, value, f32_));
      Value* result = intrinsic(std::string("air.") + op + ".f32", f32_, wide, AttrClass::Pure);
      return b_->cast(FPTrunc, result, f16_);
    }
    // Cache one FP32 declaration per operation for the current translation.
    Function* f = nullptr;
    for (const auto& [name, decl] : fastDecls_)
      if (name == op) f = decl;
    if (!f) {
      f = intrinsicDecl(std::string(compute() || explicitFloatMode_ ? "air." : "air.fast_") + op + ".f32",
                        f32_, s, AttrClass::Pure);
      fastDecls_.push_back({op, f});
    }
    return b_->call(f, s, nullptr, "", 0);
  });
}

// Nir shift semantics: the amount is taken modulo the bit width (LLVM would make an oversized shift poison).
Value* Translator::shiftAmount(Value* v, Type* base) {
  const unsigned mask = scalarType(base)->n - 1;
  if (v->vk == Value::Const && v->type->kind == Type::Int) {
    auto* c = static_cast<Constant*>(v);
    if (c->ck == Constant::Int || c->ck == Constant::Null) return m_.constInt(base, c->bits & mask);
  }
  if (v->type != base)
    v = b_->cast(scalarType(v->type)->n < scalarType(base)->n ? ZExt : Trunc, v, base);
  auto* limit = m_.constInt(scalarType(base), mask);
  if (base->kind == Type::Vector)
    limit = m_.constAggregate(base, std::vector<Constant*>(base->n, limit));
  return b_->binop(And, v, limit);
}

Value* Translator::convertNumeric(Value* value, Type* result, char resultKind, char sourceKind) {
  const auto name = std::string("air.convert.") + resultKind + "." + numericTypeName(result) +
                    "." + sourceKind + "." + numericTypeName(value->type);
  return intrinsic(name, result, {value}, AttrClass::Pure);
}

// Guard the operands before division: a select after an invalid LLVM divide would still produce poison.
// SPIR-V leaves zero divisors and INT_MIN/-1 open. Use all-ones quotients for zero, the dividend for zero
// remainders, and INT_MIN and 0 as the quotient and remainder of INT_MIN/-1.
Value* Translator::integerDivide(Value* x, Value* y, uint16_t op) {
  return perComponent({x, y}, [&](const ValueList& s) {
    Type* type = s[0]->type;
    const auto integer = [&](int64_t n) { return m_.constInt(type, n); };
    bool sign = op == spv::OpSDiv || op == spv::OpSRem || op == spv::OpSMod;
    bool rem = op != spv::OpUDiv && op != spv::OpSDiv;
    Value* zero = b_->icmp(I_EQ, s[1], integer(0));
    Value* bad = zero;
    Value* overflow = nullptr;
    if (sign) {
      overflow = b_->binop(And, b_->icmp(I_EQ, s[0], integer(-(int64_t(1) << (type->n - 1)))), b_->icmp(I_EQ, s[1], integer(-1)));
      bad = b_->binop(Or, bad, overflow);
    }
    Value* divisor = b_->select(bad, integer(1), s[1]);
    Value* r = b_->binop(rem ? (sign ? SRem : URem) : (sign ? SDiv : UDiv), s[0], divisor);
    if (sign && rem) r = b_->select(overflow, integer(0), r);
    if (op == spv::OpSMod) {
      Value* differentSign = b_->icmp(I_SLT, b_->binop(Xor, s[0], s[1]), integer(0));
      Value* adjust = b_->binop(And, differentSign, b_->icmp(I_NE, r, integer(0)));
      r = b_->select(adjust, b_->binop(Add, r, s[1]), r);
    }
    return b_->select(zero, rem ? s[0] : integer(-1), r);
  });
}

Value* Translator::extendedInteger(const Inst& in) {
  Value *x = val(in.operand(2)), *y = val(in.operand(3));
  if (scalarType(x->type) != i32_) fail("non-32-bit extended integer arithmetic");
  Value* lo = perComponent({x, y}, [&](const ValueList& s) -> Value* {
    return b_->binop(in.op == spv::OpIAddCarry ? Add : in.op == spv::OpISubBorrow ? Sub : Mul, s[0], s[1]);
  });
  Value* hi = perComponent({x, y}, [&](const ValueList& s) -> Value* {
    if (in.op == spv::OpIAddCarry) return b_->cast(ZExt, b_->icmp(I_ULT, b_->binop(Add, s[0], s[1]), s[0]), i32_);
    if (in.op == spv::OpISubBorrow) return b_->cast(ZExt, b_->icmp(I_ULT, s[0], s[1]), i32_);
    const char* name = in.op == spv::OpSMulExtended ? "air.mul_hi.s.i32" : "air.mul_hi.u.i32";
    return intrinsic(name, i32_, s, AttrClass::Pure);
  });
  Value* r = b_->insertValue(m_.constUndef(llvmType(in.operand(0))), lo, {0});
  return b_->insertValue(r, hi, {1});
}

Value* Translator::scalarCast(CastOpc opc, Value* v, Type* to) { return b_->cast(opc, v, to); }

// ---------------------------------------------------------------- instructions

void Translator::translate(const Inst& in) {
  auto res = [&]() { return in.operand(1); };
  auto setPointer = [&](Pointer p) {
    ptrs_[res()] = p;
    varType_[res()] = in.operand(0);
  };
  auto set = [&](Value* v) {
    vals_[res()] = v;
    const auto& t = type(in.operand(0));
    if (t.op == spv::OpTypePointer) {
      if (v->type != t.llvm) fail("incompatible pointer value type");
      setPointer(pointerFromValue(t, v));
    }
  };
  auto op = [&](unsigned i) { return val(in.operand(i)); };
  auto rt = [&]() { return llvmType(in.operand(0)); };
  auto bin = [&](BinOpc opc) { set(b_->binop(opc, op(2), op(3))); };
  auto icmp = [&](uint8_t pred) { set(b_->icmp(pred, op(2), op(3))); };
  auto fcmp = [&](uint8_t pred) { set(b_->fcmp(pred, op(2), op(3))); };
  auto cast = [&](CastOpc opc) { set(b_->cast(opc, op(2), rt())); };
  auto allOnes = [&](Type* t, int64_t v) -> Value* {
    if (t->kind != Type::Vector) return m_.constInt(t, v);
    std::vector<Constant*> e(t->n, m_.constInt(t->elem, v));
    return m_.constAggregate(t, e);
  };
  auto reduce = [&](BinOpc opc) {
    Value* v = op(2);
    if (v->type->kind != Type::Vector) return set(v);
    Value* r = b_->extractElement(v, cint(0));
    for (unsigned c = 1; c < v->type->n; ++c) r = b_->binop(opc, r, b_->extractElement(v, cint(c)));
    set(r);
  };
  switch (in.op) {
    case spv::OpNop: case spv::OpLine: case spv::OpNoLine: case spv::OpSelectionMerge: case spv::OpLoopMerge:
      break;
    // Raster order group annotations carry the ordering for the interlocked buffers.
    case spv::OpBeginInvocationInterlockEXT: case spv::OpEndInvocationInterlockEXT:
      if (directGraphics() && !directPixelInterlock_)
        fail("direct bindings require ordered pixel interlock");
      break;
    case spv::OpUndef: set(m_.constUndef(rt())); break;
    // These hints do not affect the result when the assumption holds.
    case spv::OpAssumeTrueKHR: break;
    case spv::OpExpectKHR: set(op(2)); break;

    // ---- memory
    case spv::OpLoad: {
      const Pointer& ptr = ptrs_[in.operand(2)];
      const bool isVolatile = hasVolatileAccess(in, 4, "OpLoad");
      if (isVolatile && ptr.kind != Pointer::Buffer) fail("volatile load requires a buffer pointer");
      if (ptr.kind == Pointer::Resource && type(ptr.type).op == spv::OpTypeSampledImage) {
        const uint32_t image = type(ptr.type).elem;
        sampledImages_[res()] = {ptr.ptr, ptr.sampler};
        sampledImageType_[res()] = image;
        break;
      }
      set(load(ptr, isVolatile));
      if ((ptr.kind == Pointer::Resource || ptr.kind == Pointer::Attachment) && type(ptr.type).op == spv::OpTypeImage) {
        const auto& image = type(ptr.type);
        loadedImages_[res()] = {ptr.type, image.storageImage ? storageImageAccess(ptr.variable, image)
                                                              : ImageAccess::Sample};
      }
      if (ptrs_[in.operand(2)].variable != kNone &&
          decor_[ptrs_[in.operand(2)].variable].builtin == spv::BuiltInSampleId) sampleIdLoads_.insert(res());
      break;
    }
    case spv::OpStore: {
      const uint32_t object = in.operand(1);
      const bool isVolatile = hasVolatileAccess(in, 3, "OpStore");
      store(ptrs_[in.operand(0)], varType_[object] == kNone ? op(1) : pointerValue(object, *b_), isVolatile);
      break;
    }
    case spv::OpCopyMemory: {
      const auto [targetMask, sourceMask] = copyMemoryMasks(in, words_[1]);
      const Pointer& target = ptrs_[in.operand(0)];
      const Pointer& source = ptrs_[in.operand(1)];
      const auto functionLocal = [&](const Pointer& p) {
        return p.kind == Pointer::Private && p.variable != kNone &&
               type(varType_[p.variable]).storage == spv::StorageClassFunction;
      };
      const bool writableTarget = (functionLocal(target) && target.addrSpace == 0) ||
                                  (target.kind == Pointer::Buffer && target.addrSpace == 1);
      if (!writableTarget || (!functionLocal(source) && source.kind != Pointer::Buffer) ||
          target.type != source.type || !type(target.type).llvm)
        fail("OpCopyMemory requires matching fixed-size function-local or buffer data");
      // Read the complete value before writing, including when the two views overlap.
      Value* value = load(source, (sourceMask & spv::MemoryAccessVolatileMask) != 0);
      store(target, value, (targetMask & spv::MemoryAccessVolatileMask) != 0);
      break;
    }
    case spv::OpAccessChain:
    case spv::OpInBoundsAccessChain:
      setPointer(accessChain(ptrs_[in.operand(2)], in.w + 4, in.wc - 4u));
      break;
    case spv::OpPtrAccessChain:
    case spv::OpInBoundsPtrAccessChain:
      setPointer(pointerAccessChain(in));
      break;
    case spv::OpPtrEqual:
    case spv::OpPtrNotEqual: {
      Value* lhs = pointerValue(in.operand(2), *b_, true);
      Value* rhs = pointerValue(in.operand(3), *b_, true);
      if (lhs->type != rhs->type) fail("incompatible pointer types");
      set(b_->icmp(in.op == spv::OpPtrEqual ? I_EQ : I_NE, lhs, rhs));
      break;
    }
    case spv::OpPtrDiff:
      set(pointerDifference(in));
      break;
    case spv::OpArrayLength:
      if (llvmType(in.operand(0)) != i32_) fail("OpArrayLength requires a 32-bit integer result");
      set(arrayLength(ptrs_[in.operand(2)], in.operand(3)));
      break;
    case spv::OpCopyLogical:
    case spv::OpCopyObject:
      if (ptrs_[in.operand(2)].kind != Pointer::Invalid) setPointer(ptrs_[in.operand(2)]);
      else if (auto sampled = sampledImages_.find(in.operand(2)); sampled != sampledImages_.end()) {
        sampledImages_[res()] = sampled->second;
        sampledImageType_[res()] = sampledImageType_.at(in.operand(2));
      } else {
        if (auto image = loadedImages_.find(in.operand(2)); image != loadedImages_.end())
          loadedImages_[res()] = image->second;
        if (sampleIdLoads_.count(in.operand(2))) sampleIdLoads_.insert(res());
        set(op(2));
      }
      break;

    // ---- composites
    case spv::OpCompositeExtract: {
      Value* v = op(2);
      for (unsigned w = 4; w < in.wc; ++w)
        v = v->type->kind == Type::Vector ? b_->extractElement(v, cint(in.w[w])) : b_->extractValue(v, {in.w[w]});
      set(v);
      break;
    }
    case spv::OpCompositeInsert: {
      Value* object = op(2);
      std::function<Value*(Value*, unsigned)> insert = [&](Value* agg, unsigned w) -> Value* {
        uint32_t i = in.w[w];
        bool vec = agg->type->kind == Type::Vector;
        if (w + 1 == in.wc) return vec ? b_->insertElement(agg, object, cint(i)) : b_->insertValue(agg, object, {i});
        Value* inner = vec ? b_->extractElement(agg, cint(i)) : b_->extractValue(agg, {i});
        inner = insert(inner, w + 1);
        return vec ? b_->insertElement(agg, inner, cint(i)) : b_->insertValue(agg, inner, {i});
      };
      set(insert(op(3), 5));
      break;
    }
    case spv::OpCompositeConstructReplicateEXT: {
      Type* t = rt();
      if (t->kind == Type::Vector) {
        set(splat(op(2), t->n));
      } else {
        Value* result = m_.constUndef(t);
        const size_t elements = t->kind == Type::Struct ? t->elems.size() : t->n;
        Value* value = op(2);
        for (unsigned i = 0; i < elements; ++i) result = b_->insertValue(result, value, {i});
        set(result);
      }
      break;
    }
    case spv::OpCompositeConstruct: {
      Type* t = rt();
      Value* r = m_.constUndef(t);
      if (t->kind == Type::Vector) {
        unsigned c = 0;
        for (unsigned w = 3; w < in.wc; ++w) {
          Value* part = val(in.w[w]);
          if (part->type->kind == Type::Vector) {
            for (unsigned k = 0; k < part->type->n; ++k)
              r = b_->insertElement(r, b_->extractElement(part, cint(k)), cint(c++));
          } else {
            r = b_->insertElement(r, part, cint(c++));
          }
        }
      } else {
        for (unsigned w = 3; w < in.wc; ++w) r = b_->insertValue(r, val(in.w[w]), {w - 3});
      }
      set(r);
      break;
    }
    case spv::OpVectorExtractDynamic:
    case spv::OpVectorInsertDynamic: {
      bool insert = in.op == spv::OpVectorInsertDynamic;
      Value *v = op(2), *index = op(insert ? 4 : 3);
      Value* valid = b_->icmp(I_ULT, index, m_.constInt(index->type, v->type->n));
      Value* safe = b_->select(valid, index, m_.constNull(index->type));
      // Out-of-range indices are undefined in SPIR-V; choose zero / unchanged, without LLVM poison.
      if (insert)
        set(b_->select(valid, b_->insertElement(v, op(3), safe), v));
      else
        set(b_->select(valid, b_->extractElement(v, safe), m_.constNull(rt())));
      break;
    }
    case spv::OpVectorShuffle: {
      Value *a = op(2), *b = op(3);
      unsigned na = a->type->n, n = in.wc - 5u;
      if (a->type == b->type) {
        std::vector<Constant*> mask;
        mask.reserve(n);
        for (unsigned w = 5; w < in.wc; ++w)
          mask.push_back(in.w[w] == 0xFFFFFFFFu ? m_.constUndef(i32_) : m_.constInt(i32_, in.w[w]));
        set(b_->shuffleVector(a, b, m_.constAggregate(m_.vecTy(i32_, n), mask)));
      } else {
        Value* r = m_.constUndef(rt());
        for (unsigned w = 5; w < in.wc; ++w) {
          if (in.w[w] == 0xFFFFFFFFu) continue;
          Value* e = in.w[w] < na ? b_->extractElement(a, cint(in.w[w])) : b_->extractElement(b, cint(in.w[w] - na));
          r = b_->insertElement(r, e, cint(w - 5));
        }
        set(r);
      }
      break;
    }

    // ---- arithmetic
    case spv::OpIAdd: bin(Add); break;
    case spv::OpISub: bin(Sub); break;
    case spv::OpIMul: bin(Mul); break;
    case spv::OpUDiv:
    case spv::OpUMod:
    case spv::OpSDiv:
    case spv::OpSRem:
    case spv::OpSMod:
      set(integerDivide(op(2), op(3), in.op));
      break;
    case spv::OpIAddCarry:
    case spv::OpISubBorrow:
    case spv::OpUMulExtended:
    case spv::OpSMulExtended:
      set(extendedInteger(in));
      break;
    case spv::OpFRem:
      set(perComponent({op(2), op(3)}, [&](const ValueList& s) {
        return intrinsic("air.fmod." + numericTypeName(s[0]->type), s[0]->type, s, AttrClass::Pure);
      }));
      break;
    case spv::OpFMod: {
      Value* quotient = b_->binop(FDiv, op(2), op(3));
      Value* floor = perComponent({quotient}, [&](const ValueList& s) {
        return intrinsic("air.floor." + numericTypeName(s[0]->type), s[0]->type, s, AttrClass::Pure);
      });
      set(b_->binop(FSub, op(2), b_->binop(FMul, op(3), floor)));
      break;
    }
    case spv::OpFAdd:
    case spv::OpFSub:
    case spv::OpFMul: {
      Value *x = op(2), *y = op(3);
      if (!explicitFloatMode_ && scalarType(x->type) == f32_) {
        // MSL compiled with fast math off still contracts a*b+c inside one expression into fmuladd, which is what
        // SPIRV-Cross's output (single-use temporaries are inlined) gets. Reproduce it for single-use products, in
        // every stage: SPIR-V and D3D12 allow contraction unless the operation is NoContraction (precise).
        auto fused = [&](uint32_t mulId, Value* addend, bool negAddend, bool negProduct) -> Value* {
          if (mulId >= mulOps_.size() || !mulOps_[mulId].first || uses_[mulId] != 1) return nullptr;
          Value *ma = mulOps_[mulId].first, *mb = mulOps_[mulId].second;
          if (negProduct) ma = negate(ma);
          if (negAddend) addend = negate(addend);
          return perComponent({ma, mb, addend}, [&](const ValueList& s) {
            return intrinsic("llvm.fmuladd.f32", f32_, s, AttrClass::Pure);
          });
        };
        if (in.op == spv::OpFMul) {
          // Keep explicit FPFastMathMode products separate from the legacy normalization.
          if (decor_[res()].noContraction && compute() && !decor_[res()].explicitMathMode) {
            // SPIRV-Cross spells a precise product fma(l, r, 0), which also turns -0 into +0; keep that. air.fma.f32 is
            // what Apple's compiler writes for an MSL fma() (it never emits llvm.fma; -fno-fast-math contracts a*b+c to
            // llvm.fmuladd instead).
            set(perComponent({x, y}, [&](const ValueList& s) {
              return intrinsic("air.fma.f32", f32_, {s[0], s[1], m_.constFPBits(f32_, 0)}, AttrClass::Pure);
            }));
            break;
          }
          if (!decor_[res()].noContraction) slotFor(mulOps_, res()) = {x, y};
        } else if (!decor_[res()].noContraction) {
          bool sub = in.op == spv::OpFSub;
          Value* r = fused(in.operand(2), y, sub, false);
          if (!r) r = fused(in.operand(3), x, false, sub);
          if (r) {
            set(r);
            break;
          }
        }
      }
      set(b_->binop(in.op == spv::OpFAdd ? FAdd : in.op == spv::OpFSub ? FSub : FMul, x, y));
      break;
    }
    case spv::OpFDiv: bin(FDiv); break;
    case spv::OpFNegate: set(negate(op(2))); break;
    case spv::OpSNegate: set(b_->binop(Sub, m_.constNull(rt()), op(2))); break;
    case spv::OpVectorTimesScalar: set(b_->binop(FMul, op(2), splat(op(3), rt()->n))); break;
    case spv::OpDot: set(dot(op(2), op(3))); break;
    case spv::OpMatrixTimesVector: set(matrixTimesVector(op(2), op(3))); break;
    case spv::OpVectorTimesMatrix: {
      Value* result = m_.constUndef(rt());
      for (unsigned i = 0; i < rt()->n; ++i)
        result = b_->insertElement(result, dot(op(2), b_->extractValue(op(3), {i})), cint(i));
      set(result);
      break;
    }
    case spv::OpMatrixTimesScalar: case spv::OpMatrixTimesMatrix: case spv::OpOuterProduct: {
      Value* result = m_.constUndef(rt());
      for (unsigned i = 0; i < rt()->n; ++i) {
        Value* column;
        if (in.op == spv::OpMatrixTimesMatrix) {
          column = matrixTimesVector(op(2), b_->extractValue(op(3), {i}));
        } else {
          Value* lhs = in.op == spv::OpOuterProduct ? op(2) : b_->extractValue(op(2), {i});
          Value* rhs = in.op == spv::OpOuterProduct ? b_->extractElement(op(3), cint(i)) : op(3);
          column = b_->binop(FMul, lhs, splat(rhs, lhs->type->n));
        }
        result = b_->insertValue(result, column, {i});
      }
      set(result);
      break;
    }
    case spv::OpTranspose: {
      Value* result = m_.constUndef(rt());
      Type* columnType = llvmType(type(in.operand(0)).elem);
      for (unsigned i = 0; i < rt()->n; ++i) {
        Value* column = m_.constUndef(columnType);
        for (unsigned j = 0; j < columnType->n; ++j) {
          Value* original = b_->extractValue(op(2), {j});
          column = b_->insertElement(column, b_->extractElement(original, cint(i)), cint(j));
        }
        result = b_->insertValue(result, column, {i});
      }
      set(result);
      break;
    }
    case spv::OpShiftLeftLogical: set(b_->binop(Shl, op(2), shiftAmount(op(3), op(2)->type))); break;
    case spv::OpShiftRightLogical: set(b_->binop(LShr, op(2), shiftAmount(op(3), op(2)->type))); break;
    case spv::OpShiftRightArithmetic: set(b_->binop(AShr, op(2), shiftAmount(op(3), op(2)->type))); break;
    case spv::OpBitwiseAnd: case spv::OpLogicalAnd: bin(And); break;
    case spv::OpBitwiseOr: case spv::OpLogicalOr: bin(Or); break;
    case spv::OpBitwiseXor: case spv::OpLogicalNotEqual: bin(Xor); break;
    case spv::OpNot: set(b_->binop(Xor, op(2), allOnes(rt(), -1))); break;
    case spv::OpLogicalNot: set(b_->binop(Xor, op(2), allOnes(rt(), 1))); break;
    case spv::OpLogicalEqual: icmp(I_EQ); break;
    case spv::OpBitReverse:
      if (scalarType(rt()) != i32_) fail("non-32-bit OpBitReverse");
      set(perComponent({op(2)}, [&](const ValueList& s) {
        return intrinsic("air.reverse_bits.i32", i32_, s, AttrClass::Pure);
      }));
      break;
    case spv::OpBitCount:
      if (scalarType(op(2)->type) != i32_ || scalarType(rt()) != i32_) fail("non-32-bit OpBitCount");
      set(perComponent({op(2)}, [&](const ValueList& s) {
        return intrinsic("air.popcount.i32", i32_, s, AttrClass::Pure);
      }));
      break;
    case spv::OpBitFieldInsert:
      if (scalarType(rt()) != i32_ || scalarType(op(4)->type) != i32_ || scalarType(op(5)->type) != i32_)
        fail("non-32-bit OpBitFieldInsert");
      // Count 0 leaves Base unchanged; skip the guard when Count is a known non-zero constant.
      set(perComponent({op(2), op(3), op(4), op(5)}, [&](const ValueList& s) {
        Value* r = intrinsic("air.insert_bits.u.i32", i32_, s, AttrClass::Bits);
        return countIsNonZeroConst(s[3]) ? r : b_->select(b_->icmp(I_EQ, s[3], cint(0)), s[0], r);
      }));
      break;
    case spv::OpBitFieldSExtract:
    case spv::OpBitFieldUExtract: {
      if (scalarType(rt()) != i32_ || scalarType(op(3)->type) != i32_ || scalarType(op(4)->type) != i32_)
        fail("non-32-bit bit-field extract");
      const char* name = in.op == spv::OpBitFieldSExtract ? "air.extract_bits.s.i32" : "air.extract_bits.u.i32";
      // Count 0 yields 0 (air.extract_bits leaves the result unspecified for it).
      set(perComponent({op(2), op(3), op(4)}, [&](const ValueList& s) {
        Value* r = intrinsic(name, i32_, s, AttrClass::Bits);
        return countIsNonZeroConst(s[2]) ? r : b_->select(b_->icmp(I_EQ, s[2], cint(0)), cint(0), r);
      }));
      break;
    }

    // ---- conversions
    case spv::OpConvertFToU:
    case spv::OpConvertFToS:
      set(perComponent({op(2)}, [&](const ValueList& s) {
        return convertNumeric(s[0], scalarType(rt()), in.op == spv::OpConvertFToS ? 's' : 'u', 'f');
      }));
      break;
    case spv::OpSConvert:
    case spv::OpUConvert:
      cast(scalarType(op(2)->type)->n > scalarType(rt())->n ? Trunc : in.op == spv::OpSConvert ? SExt : ZExt);
      break;
    case spv::OpFConvert:
      if (decor_[res()].unsupportedFPRounding) fail("OpFConvert rounding mode");
      if (rt()->kind == Type::Vector)
        set(convertNumeric(op(2), rt(), 'f', 'f'));
      else
        cast(rt() == f16_ ? FPTrunc : FPExt);
      break;
    case spv::OpQuantizeToF16:
      set(perComponent({op(2)}, [&](const ValueList& s) -> Value* {
        Value* rounded = b_->cast(FPExt, b_->cast(FPTrunc, s[0], f16_), f32_);
        Value* raw = b_->cast(BitCast, rounded, i32_);
        Value* magnitude = b_->binop(And, raw, cint(0x7FFFFFFF));
        Value* tiny = b_->icmp(I_ULT, magnitude, cint(0x38800000));
        return b_->cast(BitCast, b_->select(tiny, b_->binop(And, raw, cint(0x80000000)), raw), f32_);
      }));
      break;
    case spv::OpConvertSToF:
    case spv::OpConvertUToF: {
      const bool sign = in.op == spv::OpConvertSToF;
      if (scalarType(rt()) == f16_ || scalarType(op(2)->type) == i16_)
        set(convertNumeric(op(2), rt(), 'f', sign ? 's' : 'u'));
      else
        cast(sign ? SIToFP : UIToFP);
      break;
    }
    case spv::OpBitcast:
      if (op(2)->type == rt()) set(op(2));
      else cast(BitCast);
      break;

    // ---- comparisons and selection
    case spv::OpIEqual: icmp(I_EQ); break;
    case spv::OpINotEqual: icmp(I_NE); break;
    case spv::OpUGreaterThan: icmp(I_UGT); break;
    case spv::OpSGreaterThan: icmp(I_SGT); break;
    case spv::OpUGreaterThanEqual: icmp(I_UGE); break;
    case spv::OpSGreaterThanEqual: icmp(I_SGE); break;
    case spv::OpULessThan: icmp(I_ULT); break;
    case spv::OpSLessThan: icmp(I_SLT); break;
    case spv::OpULessThanEqual: icmp(I_ULE); break;
    case spv::OpSLessThanEqual: icmp(I_SLE); break;
    case spv::OpFOrdEqual:
      // Xenia's zero-multiply guard, NMin(|x|, |y|) == 0, is x == 0 || y == 0 (NMin returns the other operand when
      // one is NaN; FMin leaves that case undefined), and that compiles to less code than the minimum and its test.
      if (in.operand(2) < absMin_.size() && absMin_[in.operand(2)].first && isConstant(in.operand(3)) &&
          isFloatZero(consts_[in.operand(3)])) {
        Value* zero = op(3);
        const auto& pair = absMin_[in.operand(2)];
        set(b_->binop(Or, b_->fcmp(F_OEQ, val(pair.first), zero), b_->fcmp(F_OEQ, val(pair.second), zero)));
        break;
      }
      fcmp(F_OEQ);
      break;
    case spv::OpFOrdNotEqual: fcmp(F_ONE); break;
    case spv::OpFUnordNotEqual: fcmp(F_UNE); break;
    case spv::OpFOrdLessThan: fcmp(F_OLT); break;
    case spv::OpFOrdGreaterThan: fcmp(F_OGT); break;
    case spv::OpFOrdLessThanEqual: fcmp(F_OLE); break;
    case spv::OpFOrdGreaterThanEqual: fcmp(F_OGE); break;
    case spv::OpFUnordLessThan: fcmp(F_ULT); break;
    case spv::OpFUnordGreaterThan: fcmp(F_UGT); break;
    case spv::OpFUnordLessThanEqual: fcmp(F_ULE); break;
    case spv::OpFUnordGreaterThanEqual: fcmp(F_UGE); break;
    case spv::OpFUnordEqual: fcmp(F_UEQ); break;
    case spv::OpIsInf:
      set(perComponent({op(2)}, [&](const ValueList& s) {
        const bool half = s[0]->type == f16_;
        Type* bits = half ? i16_ : i32_;
        Value* mask = m_.constInt(bits, half ? 0x7FFF : 0x7FFFFFFF);
        Value* magnitude = b_->binop(And, b_->cast(BitCast, s[0], bits), mask);
        return b_->icmp(I_EQ, magnitude, m_.constInt(bits, half ? 0x7C00 : 0x7F800000));
      }));
      break;
    case spv::OpIsNan: set(b_->fcmp(F_UNO, op(2), op(2))); break;
    case spv::OpAny: reduce(Or); break;
    case spv::OpAll: reduce(And); break;
    case spv::OpSelect:
      if (type(in.operand(0)).op == spv::OpTypePointer) {
        Value* a = pointerValue(in.operand(3), *b_);
        Value* b = pointerValue(in.operand(4), *b_);
        if (a->type != rt() || b->type != rt()) fail("incompatible pointer types");
        set(b_->select(op(2), a, b));
      } else {
        set(b_->select(op(2), op(3), op(4)));
      }
      break;

    // ---- derivatives
    case spv::OpFwidth: {
      std::string name = "air.fwidth." + numericTypeName(rt());
      set(intrinsic(name, rt(), {op(2)}, AttrClass::Derivative));
      break;
    }
    case spv::OpFwidthCoarse: case spv::OpFwidthFine:
      set(perComponent({op(2)}, [&](const ValueList& s) {
        const bool fine = in.op == spv::OpFwidthFine;
        return b_->binop(FAdd, fast("fabs", {derivative(s[0], true, fine, !fine)}),
                              fast("fabs", {derivative(s[0], false, fine, !fine)}));
      }));
      break;
    case spv::OpDPdx: case spv::OpDPdxCoarse: case spv::OpDPdxFine:
    case spv::OpDPdy: case spv::OpDPdyCoarse: case spv::OpDPdyFine:
      set(perComponent({op(2)}, [&](const ValueList& s) {
        const bool x = in.op == spv::OpDPdx || in.op == spv::OpDPdxCoarse || in.op == spv::OpDPdxFine;
        const bool fine = in.op == spv::OpDPdxFine || in.op == spv::OpDPdyFine;
        const bool coarse = in.op == spv::OpDPdxCoarse || in.op == spv::OpDPdyCoarse;
        return derivative(s[0], x, fine, coarse);
      }));
      break;
    case spv::OpSubgroupAnyKHR: case spv::OpSubgroupAllKHR: case spv::OpSubgroupAllEqualKHR:
    case spv::OpGroupNonUniformAny: case spv::OpGroupNonUniformAll:
    case spv::OpGroupNonUniformElect: case spv::OpGroupNonUniformBallot:
    case spv::OpGroupNonUniformIAdd: case spv::OpGroupNonUniformIMul:
    case spv::OpGroupNonUniformFAdd: case spv::OpGroupNonUniformFMul:
      set(subgroupOperation(in));
      break;

    case spv::OpUCountLeadingZerosINTEL: case spv::OpUCountTrailingZerosINTEL:
    case spv::OpAbsISubINTEL: case spv::OpAbsUSubINTEL:
    case spv::OpIAddSatINTEL: case spv::OpUAddSatINTEL:
    case spv::OpIAverageINTEL: case spv::OpUAverageINTEL:
    case spv::OpIAverageRoundedINTEL: case spv::OpUAverageRoundedINTEL:
    case spv::OpISubSatINTEL: case spv::OpUSubSatINTEL:
    case spv::OpIMul32x16INTEL: case spv::OpUMul32x16INTEL:
      set(intelIntegerOperation(in));
      break;

    // ---- extended, images, atomics
    case spv::OpFmaKHR:
      if (in.wc != 6) fail("invalid OpFmaKHR");
      set(fusedMultiplyAdd(op(2), op(3), op(4)));
      break;
    case spv::OpExtInst:
      // KeepBranch: the conditional branch that ends this block stays a branch through simplifyCfg (kBrKeep).
      // A caller asks for it where a value must reach the backend through its own block and a phi rather than a
      // select. Apple's compiler appends the fixed-function blend to a fragment function, and how that blend's
      // arithmetic is contracted and rounded follows the block structure the color output arrives through.
      if (in.operand(2) == spirv2airExt_ && spirv2airExt_ != kNone) {
        if (in.w[4] != kSpirv2airKeepBranch) fail("NonSemantic.spirv2air instruction " + std::to_string(in.w[4]));
        keepBranch_ = true;
        break;
      }
      if (in.operand(2) != glslExt_) fail("extended instruction set");
      set(extInst(in));
      if (in.w[4] == GLSLstd450FAbs) slotFor(absOf_, res()) = in.w[5];
      if (in.w[4] == GLSLstd450NMin || in.w[4] == GLSLstd450FMin) {
        const uint32_t x = in.w[5] < absOf_.size() ? absOf_[in.w[5]] : 0, y = in.w[6] < absOf_.size() ? absOf_[in.w[6]] : 0;
        if (x && y) slotFor(absMin_, res()) = {x, y};
      }
      break;
    case spv::OpSampledImage: {
      uint32_t image = type(in.operand(0)).elem;
      sampledImages_[res()] = {op(2), op(3)};
      sampledImageType_[res()] = image;
      break;
    }
    case spv::OpImageSampleImplicitLod:
    case spv::OpImageSampleExplicitLod: set(sample(in)); break;
    case spv::OpImageSampleProjImplicitLod:
    case spv::OpImageSampleProjExplicitLod: set(sample(in, true)); break;
    case spv::OpImageSampleDrefImplicitLod:
    case spv::OpImageSampleDrefExplicitLod: set(sampleCompare(in)); break;
    case spv::OpImageSampleProjDrefImplicitLod:
    case spv::OpImageSampleProjDrefExplicitLod: set(sampleCompare(in, true)); break;
    case spv::OpImageGather:
    case spv::OpImageDrefGather: set(gather(in)); break;
    case spv::OpImage:
      if (!sampledImages_.count(in.operand(2))) fail("image without OpSampledImage");
      set(sampledImages_.at(in.operand(2)).first);
      loadedImages_[res()] = {sampledImageType_.at(in.operand(2)), ImageAccess::Sample};
      break;
    case spv::OpImageQuerySize:
    case spv::OpImageQuerySizeLod:
    case spv::OpImageQueryLevels:
    case spv::OpImageQuerySamples:
      set(imageQuery(in));
      break;
    case spv::OpImageQueryLod: {
      // (clamped, unclamped) level of detail, as two AIR queries.
      auto it = sampledImages_.find(in.operand(2));
      if (it == sampledImages_.end()) fail("query without OpSampledImage");
      const SType& image = type(sampledImageType_.at(in.operand(2)));
      // The query takes the coordinate without the array layer.
      const unsigned n = image.dim == spv::Dim2D ? 2 : 3;
      if (image.dim != spv::Dim2D && image.dim != spv::Dim3D && image.dim != spv::DimCube)
        fail("ImageQueryLod dimension");
      auto [tex, smp] = it->second;
      const std::string kind = std::string(isDepthTexture(image, tex) ? "depth_" : "texture_") + imageDimension(image);
      Value* uv = leadingComponents(op(3), n);
      Value* r = m_.constUndef(rt());
      for (unsigned c = 0; c < 2; ++c)
        r = b_->insertElement(
            r,
            intrinsic(std::string(c ? "air.calculate_unclamped_lod_" : "air.calculate_clamped_lod_") + kind, f32_,
                      {tex, smp, uv, cint(0)}, AttrClass::Texture),
            cint(c));
      set(r);
      break;
    }
    case spv::OpAtomicLoad:
    case spv::OpAtomicIIncrement:
    case spv::OpAtomicIDecrement:
    case spv::OpAtomicCompareExchange:
      set(atomicExtra(in));
      break;
    case spv::OpAtomicStore:
      atomicExtra(in);
      break;
    case spv::OpAtomicAnd:
    case spv::OpAtomicOr:
    case spv::OpAtomicXor:
    case spv::OpAtomicIAdd:
    case spv::OpAtomicISub:
    case spv::OpAtomicSMin:
    case spv::OpAtomicSMax:
    case spv::OpAtomicUMin:
    case spv::OpAtomicUMax:
    case spv::OpAtomicExchange:
      set(atomic(in));
      break;
    case spv::OpImageRead: {
      auto image = loadedImages_.find(in.operand(2));
      if (image == loadedImages_.end()) fail("OpImageRead requires an image");
      const SType& imageType = type(image->second.type);
      if (imageType.storageImage) {
        set(storageImageIO(in));
        break;
      }
      if (imageType.dim != spv::DimSubpassData) fail("OpImageRead requires a storage image or input attachment");
      set(readInputAttachment(in, imageType));
      break;
    }
    case spv::OpImageWrite:
      storageImageIO(in);
      break;
    case spv::OpImageTexelPointer:
      fail("storage image atomics are unsupported");
    case spv::OpImageFetch:
      set(fetch(in));
      break;
    case spv::OpMemoryBarrier: {
      if (in.w == redundantEntryFence_) break;
      if (compute() && in.wc == 3) {
        const uint32_t scope = constU32(in.operand(0));
        const uint32_t semantics = constU32(in.operand(1));
        if (scope == spv::ScopeDevice || scope == spv::ScopeWorkgroup) {
          // With only invocation-local data, none of these storage classes can
          // contribute a memory access. Control barriers still execute normally.
          if (resourceFreeFences_ && (semantics & spv::MemorySemanticsAcquireReleaseMask) &&
              !(semantics & ~kGLSLFenceSemantics)) break;
          const uint32_t* next = in.w + in.wc;
          // A subsequent control barrier also orders accesses to workgroup-local memory.
          if (semantics == kWorkgroupFence && words_ + count_ - next >= 4 &&
              next[0] == ((4u << 16) | spv::OpControlBarrier) &&
              constU32(next[1]) == spv::ScopeWorkgroup && constU32(next[2]) == spv::ScopeWorkgroup &&
              constU32(next[3]) == kWorkgroupFence) break;
        }
      }
      fail("memory barrier requires Metal 3.2 atomic fences");
    }
    case spv::OpControlBarrier:
      controlBarrier(in);
      break;

    // ---- control flow
    case spv::OpPhi: {
      auto* phi = b_->phi(rt(), {});
      phis_.push_back({phi, in});
      set(phi);
      break;
    }
    case spv::OpBranch: b_->br(block(in.operand(0))); break;
    case spv::OpBranchConditional: {
      Instruction* br = b_->condBr(op(0), block(in.operand(1)), block(in.operand(2)));
      if (keepBranch_) br->flags |= kBrKeep;
      break;
    }
    case spv::OpSwitch: {
      Value* selector = op(0);
      Instruction* sw = b_->switch_(selector, block(in.operand(1)));
      for (unsigned w = 3; w + 1 < in.wc; w += 2) Builder::addCase(sw, m_.constInt(selector->type, in.w[w]), block(in.w[w + 1]));
      break;
    }
    case spv::OpFunctionCall: {
      Value* result = functionCall(in);
      if (result->type != m_.voidTy()) set(result);
      break;
    }
    case spv::OpReturn:
      if (bodyFunction_ == main_) b_->br(exit_);
      else b_->retVoid();
      break;
    case spv::OpReturnValue:
      if (bodyFunction_ == main_) fail("entry point OpReturnValue");
      b_->ret(op(0));
      break;
    case spv::OpUnreachable: b_->unreachable(); break;
    case spv::OpKill:
    case spv::OpTerminateInvocation:
      if (bodyFunction_ != main_) fail("fragment termination in a retained function is unsupported");
      intrinsic("air.discard_fragment", m_.voidTy(), {}, AttrClass::Discard);
      b_->br(exit_);
      break;
    case spv::OpDemoteToHelperInvocation:
      // The invocation becomes a helper (SPIR-V): IsHelperInvocation is true afterwards. On the GPU tested (Apple M5
      // Pro) a lane that called discard_fragment() already reports simd_is_helper_thread() == true (clean Q20); the
      // private flag keeps the SPIR-V result independent of that hardware behavior.
      if (!demoted_) {
        demoted_ = entryB_->allocaInst(i1_, 1);
        entryB_->store(m_.constNull(i1_), demoted_, 1);
      }
      b_->store(m_.constInt(i1_, 1), demoted_, 1);
      intrinsic("air.discard_fragment", m_.voidTy(), {}, AttrClass::Discard);
      break;
    case spv::OpIsHelperInvocationEXT: {
      Value* helper = intrinsic("air.simd_is_helper_thread", i1_, {}, AttrClass::Derivative);
      set(demoted_ ? b_->binop(Or, helper, b_->load(i1_, demoted_, 1)) : helper);
      break;
    }

    default: fail("opcode " + std::to_string(in.op));
  }
}

Value* Translator::intelIntegerOperation(const Inst& in) {
  Value* lhs = val(in.operand(2));
  if (scalarType(lhs->type) != i32_)
    fail("Intel integer instructions require 32-bit operands");
  switch (in.op) {
    case spv::OpUCountLeadingZerosINTEL: case spv::OpUCountTrailingZerosINTEL: {
      const auto name = in.op == spv::OpUCountLeadingZerosINTEL ? "air.clz.i32" : "air.ctz.i32";
      // A false second argument makes zero input return the operand bit width.
      return perComponent({lhs}, [&](const ValueList& s) {
        return intrinsic(name, i32_, {s[0], m_.constInt(i1_, 0)}, AttrClass::Pure);
      });
    }
    case spv::OpIMul32x16INTEL: case spv::OpUMul32x16INTEL: {
      const bool signExtend = in.op == spv::OpIMul32x16INTEL;
      return perComponent({lhs, val(in.operand(3))}, [&](const ValueList& s) {
        Value* low = b_->cast(Trunc, s[1], i16_);
        return b_->binop(Mul, s[0], b_->cast(signExtend ? SExt : ZExt, low, i32_));
      });
    }
    default: break;
  }

  const char* name;
  switch (in.op) {
    case spv::OpAbsISubINTEL: name = "air.abs_diff.s.i32"; break;
    case spv::OpAbsUSubINTEL: name = "air.abs_diff.u.i32"; break;
    case spv::OpIAddSatINTEL: name = "air.add_sat.s.i32"; break;
    case spv::OpUAddSatINTEL: name = "air.add_sat.u.i32"; break;
    case spv::OpIAverageINTEL: name = "air.hadd.s.i32"; break;
    case spv::OpUAverageINTEL: name = "air.hadd.u.i32"; break;
    case spv::OpIAverageRoundedINTEL: name = "air.rhadd.s.i32"; break;
    case spv::OpUAverageRoundedINTEL: name = "air.rhadd.u.i32"; break;
    case spv::OpISubSatINTEL: name = "air.sub_sat.s.i32"; break;
    case spv::OpUSubSatINTEL: name = "air.sub_sat.u.i32"; break;
    default: fail("unsupported Intel integer instruction");
  }
  return perComponent({lhs, val(in.operand(3))}, [&](const ValueList& s) {
    return intrinsic(name, i32_, s, AttrClass::Pure);
  });
}

Value* Translator::subgroupOperation(const Inst& in) {
  const bool legacyVote = in.op == spv::OpSubgroupAnyKHR || in.op == spv::OpSubgroupAllKHR ||
                          in.op == spv::OpSubgroupAllEqualKHR;
  if (!legacyVote && constU32(in.operand(2)) != spv::ScopeSubgroup) fail("group operation scope");

  switch (in.op) {
    case spv::OpGroupNonUniformElect:
      return intrinsic("air.simd_is_first", i1_, {}, AttrClass::Derivative);
    case spv::OpGroupNonUniformBallot: {
      Value* mask = intrinsic("air.simd_ballot.i64", i64_, {val(in.operand(3))}, AttrClass::Derivative);
      Value* low = b_->cast(Trunc, mask, i32_);
      Value* high = b_->cast(Trunc, b_->binop(LShr, mask, m_.constInt(i64_, 32)), i32_);
      Value* result = b_->insertElement(m_.constNull(m_.vecTy(i32_, 4)), low, cint(0));
      return b_->insertElement(result, high, cint(1));
    }
    case spv::OpSubgroupAnyKHR: case spv::OpSubgroupAllKHR: case spv::OpSubgroupAllEqualKHR:
    case spv::OpGroupNonUniformAny: case spv::OpGroupNonUniformAll: {
      Value* predicate = val(in.operand(legacyVote ? 2 : 3));
      if (predicate->type != i1_) fail("group vote predicate");
      auto vote = [&](const char* name) {
        return intrinsic(name, i1_, {predicate}, AttrClass::Derivative);
      };
      if (in.op == spv::OpSubgroupAllEqualKHR)
        return b_->binop(Or, vote("air.simd_all"), b_->binop(Xor, vote("air.simd_any"), m_.constInt(i1_, 1)));
      return vote(in.op == spv::OpGroupNonUniformAll || in.op == spv::OpSubgroupAllKHR
                      ? "air.simd_all" : "air.simd_any");
    }
    default: {
      const bool sum = in.op == spv::OpGroupNonUniformIAdd || in.op == spv::OpGroupNonUniformFAdd;
      const bool floating = in.op == spv::OpGroupNonUniformFAdd || in.op == spv::OpGroupNonUniformFMul;
      std::string name = "air.simd_";
      switch (in.operand(3)) {
        case spv::GroupOperationReduce: break;
        case spv::GroupOperationInclusiveScan: name += "prefix_inclusive_"; break;
        case spv::GroupOperationExclusiveScan: name += "prefix_exclusive_"; break;
        default: fail("unsupported subgroup arithmetic mode");
      }
      name += sum ? "sum." : "product.";
      Value* input = val(in.operand(4));
      return perComponent({input}, [&](const ValueList& values) {
        Type* scalar = values[0]->type;
        if (scalar != (floating ? f32_ : i32_) && (!floating || scalar != f16_))
          fail("subgroup arithmetic scalar type");
        const std::string suffix = floating ? numericTypeName(scalar) : "u.i32";
        return intrinsic(name + suffix, scalar, values, AttrClass::Derivative);
      });
    }
  }
}

Value* Translator::derivative(Value* value, bool x, bool fine, bool coarse) {
  if (!fine && !coarse)
    return intrinsic(std::string(x ? "air.dfdx." : "air.dfdy.") + numericTypeName(value->type),
                     value->type, {value}, AttrClass::Derivative);

  if (airVersion_ < mtlb::Version{2, 1} || value->type != f32_ ||
      (fine && argFragmentPosition_ < 0))
    fail("explicit derivative controls require Metal 2.1 and a float fragment input");

  auto shuffle = [&](Value* v, Value* lane) {
    return intrinsic("air.quad_shuffle.f32", f32_, {v, lane}, AttrClass::Derivative);
  };
  Value* first = m_.constInt(i16_, 0);
  if (fine) {
    // AIR 2.1 has no fragment quad lane index. Compare the pixel row or column with lane 0 to select the fine derivative neighbor.
    Value* pixel = fast("floor", {b_->extractElement(main_->args[argFragmentPosition_], cint(x ? 1 : 0))});
    Value* same = b_->fcmp(F_OEQ, pixel, shuffle(pixel, first));
    first = b_->select(same, first, m_.constInt(i16_, x ? 2 : 1));
  }
  Value* second = b_->binop(Or, first, m_.constInt(i16_, x ? 1 : 2));
  return b_->binop(FSub, shuffle(value, second), shuffle(value, first));
}

Value* Translator::fusedMultiplyAdd(Value* lhs, Value* rhs, Value* addend) {
  return perComponent({lhs, rhs, addend}, [&](const ValueList& values) {
    return intrinsic("air.fma." + numericTypeName(values[0]->type), values[0]->type,
                     values, AttrClass::Pure);
  });
}

Value* Translator::extInst(const Inst& in) {
  auto a = [&](unsigned i) { return val(in.w[5 + i]); };
  auto isSplat = [&](unsigned i, float f) {
    uint32_t id = in.w[5 + i];
    if (isConstFloat(id, f)) return true;
    if (!isConstant(id)) return false;
    const Constant* c = consts_[id];
    if (c->ck == Constant::Null) return f == 0.0f && !std::signbit(f);
    if (c->ck != Constant::Aggregate) return false;
    for (Constant* e : c->ops)
      if (!isFloatBits(e, f)) return false;
    return true;
  };
  auto ints = [&](const char* name, std::vector<Value*> ops) {
    if (scalarType(ops[0]->type) != i32_) fail("non-32-bit integer extended instruction");
    return perComponent(std::move(ops), [&](const ValueList& s) {
      return intrinsic(name, i32_, s, AttrClass::Pure);
    });
  };
  switch (in.w[4]) {
    case GLSLstd450SAbs:
      return perComponent({a(0)}, [&](const ValueList& s) {
        Value* zero = m_.constNull(s[0]->type);
        return b_->select(b_->icmp(I_SLT, s[0], zero), b_->binop(Sub, zero, s[0]), s[0]);
      });
    case GLSLstd450SSign:
      return perComponent({a(0)}, [&](const ValueList& s) {
        Type* type = s[0]->type;
        Value* zero = m_.constNull(type);
        Value* positive = b_->cast(ZExt, b_->icmp(I_SGT, s[0], zero), type);
        return b_->select(b_->icmp(I_SLT, s[0], zero), m_.constInt(type, -1), positive);
      });
    case GLSLstd450FSign:
      if (scalarType(a(0)->type) != f32_) fail("non-32-bit FSign");
      return perComponent({a(0)}, [&](const ValueList& s) {
        Value* raw = b_->cast(BitCast, s[0], i32_);
        Value* magnitude = b_->binop(And, raw, cint(0x7FFFFFFF));
        Value* active =
            b_->binop(And, b_->icmp(I_NE, magnitude, cint(0)), b_->icmp(I_ULE, magnitude, cint(0x7F800000)));
        Value* sign = b_->select(b_->icmp(I_SLT, raw, cint(0)), m_.constFloat(-1), m_.constFloat(1));
        return b_->select(active, sign, m_.constFloat(0));
      });
    case GLSLstd450Fma:
      return fusedMultiplyAdd(a(0), a(1), a(2));
    case GLSLstd450Determinant:
    case GLSLstd450MatrixInverse: {
      Value* matrix = a(0);
      const unsigned size = matrix->type->n;
      if (matrix->type->kind != Type::Array || size < 2 || size > 4 ||
          matrix->type->elem->kind != Type::Vector || matrix->type->elem->n != size)
        fail("matrix determinant or inverse requires a square matrix");
      const bool inverse = in.w[4] == GLSLstd450MatrixInverse;
      const bool half = matrix->type->elem->elem == f16_;
      const unsigned all = (1u << size) - 1;
      std::array<std::array<Value*, 4>, 4> original{};
      for (unsigned c = 0; c < size; ++c) {
        Value* column = b_->extractValue(matrix, {c});
        for (unsigned row = 0; row < size; ++row)
          original[c][row] = b_->extractElement(column, cint(row));
      }
      auto entries = original;
      Value* inverseScale = nullptr;
      if (inverse) {
        // Scale the matrix using the largest element's exponent. Clamp the exponent so the scale and its reciprocal are normal FP32 values.
        constexpr uint32_t kExponentMask = 0x7f800000;
        constexpr uint32_t kMinScale = 0x00800000;  // 2^-126
        constexpr uint32_t kMaxScale = 0x7e800000;  // 2^126
        constexpr uint32_t kTwiceExponentBias = 0x7f000000;
        Value* scale = cint(kMinScale);
        for (unsigned c = 0; c < size; ++c) {
          for (unsigned row = 0; row < size; ++row) {
            Value*& value = entries[c][row];
            if (half) value = b_->cast(FPExt, value, f32_);
            Value* exponent = b_->binop(And, b_->cast(BitCast, value, i32_), cint(kExponentMask));
            scale = b_->select(b_->icmp(I_UGT, exponent, scale), exponent, scale);
          }
        }
        scale = b_->select(b_->icmp(I_UGT, scale, cint(kMaxScale)), cint(kMaxScale), scale);
        inverseScale = b_->cast(BitCast, b_->binop(Sub, cint(kTwiceExponentBias), scale), f32_);
        for (unsigned c = 0; c < size; ++c)
          for (unsigned row = 0; row < size; ++row)
            entries[c][row] = b_->binop(FMul, entries[c][row], inverseScale);
      }
      // Expand each minor by its first remaining column.
      const auto minor = [&](const auto& self, unsigned cols, unsigned rows) -> Value* {
        const unsigned col = __builtin_ctz(cols);
        const unsigned restCols = cols & (cols - 1);
        Value* determinant = nullptr;
        bool subtract = false;
        for (unsigned row = 0; row < size; ++row) {
          const unsigned bit = 1u << row;
          if (!(rows & bit)) continue;
          Value* value = entries[col][row];
          if (!restCols) return value;
          Value* term = b_->binop(FMul, value, self(self, restCols, rows ^ bit));
          determinant = determinant ? b_->binop(subtract ? FSub : FAdd, determinant, term) : term;
          subtract = !subtract;
        }
        return determinant;
      };
      Value* determinant = minor(minor, all, all);
      if (!inverse) return determinant;

      // Preserve the input for singular matrices, matching the legacy MSL lowering.
      Value* singular = b_->fcmp(F_OEQ, determinant, m_.constNull(f32_));
      Value* one = m_.constFloat(1);
      Value* reciprocal = b_->binop(FDiv, one, b_->select(singular, one, determinant));
      // The adjugate is the transpose of the matrix of signed cofactors.
      Value* result = m_.constUndef(matrix->type);
      for (unsigned col = 0; col < size; ++col) {
        Value* column = m_.constUndef(matrix->type->elem);
        for (unsigned row = 0; row < size; ++row) {
          Value* cofactor = minor(minor, all ^ (1u << row), all ^ (1u << col));
          if ((col + row) & 1) cofactor = negate(cofactor);
          Value* inverted = b_->binop(FMul, b_->binop(FMul, cofactor, reciprocal), inverseScale);
          if (half) inverted = b_->cast(FPTrunc, inverted, f16_);
          column = b_->insertElement(column, b_->select(singular, original[col][row], inverted), cint(row));
        }
        result = b_->insertValue(result, column, {col});
      }
      return result;
    }
    case GLSLstd450Exp:
      return fast("exp", {a(0)});
    case GLSLstd450Log:
      return fast("log", {a(0)});
    case GLSLstd450Pow:
      return fast("pow", {a(0), a(1)});
    case GLSLstd450Modf:
    case GLSLstd450ModfStruct:
      if (scalarType(a(0)->type) == f16_) fail("half GLSL.std.450 instruction " + std::to_string(in.w[4]));
      return splitFloat(in, false);
    case GLSLstd450Frexp:
    case GLSLstd450FrexpStruct:
      if (scalarType(a(0)->type) == f16_) fail("half GLSL.std.450 instruction " + std::to_string(in.w[4]));
      return splitFloat(in, true);
    case GLSLstd450PackSnorm4x8:
      return packNormalized("air.pack.snorm4x8.v4f32", a(0));
    case GLSLstd450PackUnorm4x8:
      return packNormalized("air.pack.unorm4x8.v4f32", a(0));
    case GLSLstd450PackSnorm2x16:
      return packNormalized("air.pack.snorm2x16.v2f32", a(0));
    case GLSLstd450PackUnorm2x16:
      return packNormalized("air.pack.unorm2x16.v2f32", a(0));
    case GLSLstd450UnpackSnorm4x8:
      return intrinsic("air.unpack.snorm4x8.v4f32", m_.vecTy(f32_, 4), {a(0)}, AttrClass::Pure);
    case GLSLstd450UnpackUnorm4x8:
      return intrinsic("air.unpack.unorm4x8.v4f32", m_.vecTy(f32_, 4), {a(0)}, AttrClass::Pure);
    case GLSLstd450UnpackSnorm2x16:
      return intrinsic("air.unpack.snorm2x16.v2f32", m_.vecTy(f32_, 2), {a(0)}, AttrClass::Pure);
    case GLSLstd450UnpackUnorm2x16:
      return intrinsic("air.unpack.unorm2x16.v2f32", m_.vecTy(f32_, 2), {a(0)}, AttrClass::Pure);
    case GLSLstd450FAbs: return fast("fabs", {a(0)});
    case GLSLstd450Floor: return fast("floor", {a(0)});
    case GLSLstd450Ceil: return fast("ceil", {a(0)});
    case GLSLstd450Trunc: return fast("trunc", {a(0)});
    case GLSLstd450RoundEven: return fast("rint", {a(0)});
    case GLSLstd450Fract: {
      // SPIR-V Fract is x - floor(x): 1.0 for a tiny negative x (air.fract clamps to 0x3f7fffff).
      Value* x = a(0);
      return b_->binop(FSub, x, fast("floor", {x}));
    }
    case GLSLstd450Exp2: return fast("exp2", {a(0)});
    case GLSLstd450Log2: return fast("log2", {a(0)});
    case GLSLstd450Sqrt: return fast("sqrt", {a(0)});
    case GLSLstd450InverseSqrt: return fast("rsqrt", {a(0)});
    case GLSLstd450Sin: return fast("sin", {a(0)});
    case GLSLstd450Cos: return fast("cos", {a(0)});
    case GLSLstd450FMin: case GLSLstd450NMin: return fast("fmin", {a(0), a(1)});
    case GLSLstd450FMax: case GLSLstd450NMax: return fast("fmax", {a(0), a(1)});
    case GLSLstd450FClamp: return fast("clamp", {a(0), a(1), a(2)});
    case GLSLstd450NClamp:
      if (isSplat(1, 0.0f) && isSplat(2, 1.0f)) return fast("saturate", {a(0)});
      return fast("fmin", {fast("fmax", {a(0), a(1)}), a(2)});
    case GLSLstd450SMin: return ints("air.min.s.i32", {a(0), a(1)});
    case GLSLstd450SMax: return ints("air.max.s.i32", {a(0), a(1)});
    case GLSLstd450UMin: return ints("air.min.u.i32", {a(0), a(1)});
    case GLSLstd450UMax: return ints("air.max.u.i32", {a(0), a(1)});
    case GLSLstd450UClamp:
      return ints("air.min.u.i32", {ints("air.max.u.i32", {a(0), a(1)}), a(2)});
    case GLSLstd450SClamp: return ints("air.min.s.i32", {ints("air.max.s.i32", {a(0), a(1)}), a(2)});
    case GLSLstd450Ldexp:
      if (scalarType(a(0)->type) == f16_) fail("half GLSL.std.450 instruction " + std::to_string(in.w[4]));
      // Mesa's lowering: clamp the exponent to +-254 and apply it as two exact powers of two.
      return perComponent({a(0), a(1)}, [&](const ValueList& s) {
        Value* e = intrinsic("air.min.s.i32", i32_,
                             {intrinsic("air.max.s.i32", i32_, {s[1], cint(-254)}, AttrClass::Pure), cint(254)},
                             AttrClass::Pure);
        Value* half = b_->binop(AShr, e, cint(1));
        Value* p1 = b_->binop(Add, b_->binop(Shl, half, cint(23)), cint(0x3F800000));
        Value* p2 = b_->binop(Add, b_->binop(Shl, b_->binop(Sub, e, half), cint(23)), cint(0x3F800000));
        return b_->binop(FMul, b_->binop(FMul, s[0], b_->cast(BitCast, p1, f32_)), b_->cast(BitCast, p2, f32_));
      });
    case GLSLstd450UnpackHalf2x16: {
      Value* u = a(0);
      Value* r = m_.constUndef(m_.vecTy(f32_, 2));
      for (unsigned c = 0; c < 2; ++c) {
        Value* bits = b_->cast(Trunc, c ? b_->binop(LShr, u, cint(16)) : u, i16_);
        r = b_->insertElement(r, b_->cast(FPExt, b_->cast(BitCast, bits, f16_), f32_), cint(c));
      }
      return r;
    }
    case GLSLstd450PackHalf2x16: {
      // The default IEEE binary16 conversion of each component (SPIR-V: "converting the components ... to the 16-bit
      // OpTypeFloat representation"): fptrunc rounds to nearest even, so values from 65520 up become Inf and a NaN
      // stays a NaN (Apple's compiler emits the same fptrunc for an MSL (half) cast; tests/compute_gpu.mm compares
      // every edge value with the CPU's _Float16 conversion). Callers that need a different overflow behavior, such as
      // xenia's extended-range packer, detect the Inf themselves.
      Value* v = a(0);
      Value* r = nullptr;
      for (unsigned c = 0; c < 2; ++c) {
        Value* x = b_->extractElement(v, cint(c));
        Value* bits;
        if (options_.halfPackingRounding == HalfPackingRounding::TowardZero) {
          // Integer conversion makes the rounding policy independent of AIR's
          // fptrunc rounding, including half subnormals and finite overflow.
          Value* u = b_->cast(BitCast, x, i32_);
          Value* sign = b_->binop(And, b_->binop(LShr, u, cint(16)), cint(0x8000));
          Value* exponent = b_->binop(And, b_->binop(LShr, u, cint(23)), cint(255));
          Value* mantissa = b_->binop(And, u, cint(0x7FFFFF));
          Value* normal = b_->binop(Or, b_->binop(Shl, b_->binop(Sub, exponent, cint(112)), cint(10)),
                                   b_->binop(LShr, mantissa, cint(13)));
          Value* shift = b_->binop(Sub, cint(126), exponent);
          // Selects evaluate both inputs: never create an oversized shift.
          shift = b_->select(b_->icmp(I_ULT, shift, cint(32)), shift, cint(31));
          Value* subnormal = b_->binop(LShr, b_->binop(Or, mantissa, cint(0x800000)), shift);
          Value* small = b_->select(b_->icmp(I_UGE, exponent, cint(103)), subnormal, cint(0));
          Value* finite = b_->select(b_->icmp(I_UGE, exponent, cint(113)), normal, small);
          finite = b_->select(b_->icmp(I_UGE, exponent, cint(143)), cint(0x7BFF), finite);
          Value* special = b_->select(b_->icmp(I_NE, mantissa, cint(0)), cint(0x7E00), cint(0x7C00));
          bits = b_->binop(Or, sign, b_->select(b_->icmp(I_EQ, exponent, cint(255)), special, finite));
        } else {
          Value* h = b_->cast(FPTrunc, x, f16_);
          bits = b_->cast(ZExt, b_->cast(BitCast, h, i16_), i32_);
        }
        r = c ? b_->binop(Or, r, b_->binop(Shl, bits, cint(16))) : bits;
      }
      return r;
    }
    // The MSL forms (31 - clz(x), the sign-folded variant, ctz(x) with 0 mapped to -1) as Apple's compiler emits
    // them; clz(0) is 32, so FindUMsb(0) is -1 as GLSL.std.450 requires.
    case GLSLstd450FindUMsb:
      return findMsb(a(0), false);
    case GLSLstd450FindSMsb:
      return findMsb(a(0), true);
    case GLSLstd450FindILsb:
      if (scalarType(a(0)->type) != i32_) fail("non-32-bit GLSL bit scan");
      return perComponent({a(0)}, [&](const ValueList& s) {
        Value* ctz = intrinsic("air.ctz.i32", i32_, {s[0], m_.constInt(i1_, 0)}, AttrClass::Pure);
        return b_->select(b_->icmp(I_EQ, s[0], cint(0)), cint(-1), ctz);
      });
    // Lowered as MSL spells them with Apple's compiler (round, tan, ... atan2, mix, step, smoothstep): the same
    // air.<op>.f32 / air.fast_<op>.f32 intrinsics (air.mix has no fast_ spelling). Atan2 takes (y, x) as MSL does.
    case GLSLstd450Round:
      return fast("round", {a(0)});
    case GLSLstd450Tan:
      return fast("tan", {a(0)});
    case GLSLstd450Asin:
      return fast("asin", {a(0)});
    case GLSLstd450Acos:
      return fast("acos", {a(0)});
    case GLSLstd450Atan:
      return fast("atan", {a(0)});
    case GLSLstd450Atan2:
      return fast("atan2", {a(0), a(1)});
    case GLSLstd450Sinh:
      return fast("sinh", {a(0)});
    case GLSLstd450Cosh:
      return fast("cosh", {a(0)});
    case GLSLstd450Tanh:
      return fast("tanh", {a(0)});
    case GLSLstd450Asinh:
      return fast("asinh", {a(0)});
    case GLSLstd450Acosh:
      return fast("acosh", {a(0)});
    case GLSLstd450Atanh:
      return fast("atanh", {a(0)});
    case GLSLstd450Radians:
      if (scalarType(a(0)->type) == f16_) fail("half GLSL.std.450 instruction " + std::to_string(in.w[4]));
      // x * (pi / 180) with the constant rounded to float, as MSL's x * (M_PI_F / 180.0f) compiles.
      return perComponent({a(0)}, [&](const ValueList& s) {
        return b_->binop(FMul, s[0], m_.constFPBits(f32_, 0x3C8EFA35));
      });
    case GLSLstd450Degrees:
      if (scalarType(a(0)->type) == f16_) fail("half GLSL.std.450 instruction " + std::to_string(in.w[4]));
      return perComponent({a(0)}, [&](const ValueList& s) {
        return b_->binop(FMul, s[0], m_.constFPBits(f32_, 0x42652EE0));
      });
    case GLSLstd450FMix:
    case GLSLstd450Step:
    case GLSLstd450SmoothStep: {
      if (scalarType(a(0)->type) == f16_) fail("half GLSL.std.450 instruction " + std::to_string(in.w[4]));
      // Operands share one type in SPIR-V; a scalar next to a vector is splatted.
      unsigned count = in.w[4] == GLSLstd450Step ? 2 : 3;
      std::vector<Value*> ops;
      unsigned n = 1;
      for (unsigned k = 0; k < count; ++k) {
        ops.push_back(a(k));
        if (ops.back()->type->kind == Type::Vector) n = ops.back()->type->n;
      }
      if (n > 1)
        for (Value*& o : ops)
          if (o->type->kind != Type::Vector) o = splat(o, n);
      if (in.w[4] == GLSLstd450FMix)
        // MSL mix(x, y, a); SPIR-V defines x * (1 - a) + y * a, which air.mix computes for finite operands.
        return perComponent(
            ops, [&](const ValueList& s) { return intrinsic("air.mix.f32", f32_, s, AttrClass::Pure); });
      if (in.w[4] == GLSLstd450Step)
        // SPIR-V: 0 if x < edge, otherwise 1, so a NaN operand gives 1 (unordered >=). MSL step() compiles to an
        // ordered x >= edge and gives 0 there.
        return perComponent(ops, [&](const ValueList& s) {
          return intrinsic("air.convert.f.f32.u.i1", f32_, {b_->fcmp(F_UGE, s[1], s[0])}, AttrClass::Pure);
        });
      // clamp((x - e0) / (e1 - e0), 0, 1), then t * t * (3 - 2 * t); the multiply-add contracts in compute only.
      return perComponent(ops, [&](const ValueList& s) {
        Value* num = b_->binop(FSub, s[2], s[0]);
        Value* den = b_->binop(FSub, s[1], s[0]);
        // Fast math (graphics) turns the division into a multiply by the reciprocal.
        Value* ratio =
            compute() ? b_->binop(FDiv, num, den) : b_->binop(FMul, num, b_->binop(FDiv, m_.constFloat(1), den));
        Value* t = fast("clamp", {ratio, m_.constFloat(0), m_.constFloat(1)});
        Value* sq = b_->binop(FMul, t, t);
        Value* poly =
            compute() ? intrinsic("llvm.fmuladd.f32", f32_, {t, m_.constFloat(-2), m_.constFloat(3)}, AttrClass::Pure)
                      : b_->binop(FSub, m_.constFloat(3), b_->binop(FMul, t, m_.constFloat(2)));
        return b_->binop(FMul, sq, poly);
      });
    }
    case GLSLstd450Length:
    case GLSLstd450Distance:
    case GLSLstd450Cross:
    case GLSLstd450Normalize:
    case GLSLstd450FaceForward:
    case GLSLstd450Reflect:
    case GLSLstd450Refract:
      if (scalarType(a(0)->type) == f16_) fail("half geometric instruction");
      return geometric(in);
    case GLSLstd450InterpolateAtCentroid:
    case GLSLstd450InterpolateAtSample:
    case GLSLstd450InterpolateAtOffset:
      return interpolateAt(in);
    default: fail("GLSL.std.450 instruction " + std::to_string(in.w[4]));
  }
}

// Pull-model interpolation of a pulled input, as MSL's interpolant<T, interpolation::...>::interpolate_at_*: `at` is
// center, centroid, sample (extra: the sample index) or offset (extra: the float2 offset from the pixel center).
Value* Translator::interpolate(Builder& b, uint32_t var, const char* at, Value* extra) {
  Type* t = llvmType(type(varType_[var]).elem);
  std::string name = std::string("air.interpolate_") + at +
                     (decor_[var].noperspective ? "_no_perspective." : "_perspective.") +
                     (t->kind == Type::Vector ? "v" + std::to_string(t->n) : "") + "f32";
  std::vector<Value*> args = {main_->args[argOfInput_.at(var)]};
  if (extra) args.push_back(extra);
  std::vector<Type*> params;
  for (Value* v : args) params.push_back(v->type);
  return b.call(declare(name, t, params, AttrClass::TextureRead), args);
}

// InterpolateAtCentroid/Sample/Offset of an input or, through an access chain, one of its components.
Value* Translator::interpolateAt(const Inst& in) {
  const Pointer& p = ptrs_[in.w[5]];
  if (!pulled_.count(p.variable)) return load(p);  // flat: the same value everywhere in the primitive
  Value* extra = nullptr;
  if (in.w[4] != GLSLstd450InterpolateAtCentroid) {
    if (in.wc < 7) fail("InterpolateAt* operands");
    extra = val(in.w[6]);
    if (extra->type != (in.w[4] == GLSLstd450InterpolateAtSample ? i32_ : m_.vecTy(f32_, 2)))
      fail("InterpolateAt* operand type");
    // SPIR-V's offset is from the pixel center, Metal's from its upper-left corner (tests/interpolate_gpu.mm).
    if (in.w[4] == GLSLstd450InterpolateAtOffset)
      extra = b_->binop(FAdd, extra, m_.constAggregate(extra->type, {m_.constFloat(0.5f), m_.constFloat(0.5f)}));
  }
  Value* v = interpolate(*b_, p.variable,
                         in.w[4] == GLSLstd450InterpolateAtCentroid ? "centroid"
                         : in.w[4] == GLSLstd450InterpolateAtSample ? "sample"
                                                                    : "offset",
                         extra);
  if (p.ptr == ptrs_[p.variable].ptr) return v;
  // A component: the chain's GEP is `0, index` into the vector.
  const auto* gep = static_cast<const Instruction*>(p.ptr);
  if (gep->op == Op::GEP && gep->ops.size() == 2) return v;
  if (gep->op != Op::GEP || gep->ops.size() != 3 || v->type->kind != Type::Vector) fail("InterpolateAt* operand chain");
  Value* index = gep->ops[2];
  uint32_t c;
  if (constU32(index, c)) return b_->extractElement(v, index);
  // As OpVectorExtractDynamic: an out-of-range index reads zero.
  Value* valid = b_->icmp(I_ULT, index, cint(v->type->n));
  return b_->select(valid, b_->extractElement(v, b_->select(valid, index, cint(0))), m_.constNull(v->type->elem));
}

// Length, Distance, Cross, Normalize, FaceForward, Reflect and Refract as Apple's compiler expands the MSL functions:
// air.dot.v<N>f32 for the dot products and sqrt/rsqrt (air.fast_ in graphics) for the roots. With fast math off
// (compute) the expansion keeps its scaling for overflow/underflow in length and normalize and contracts a*b+c into
// llvm.fmuladd; Apple's compiler branches there, this selects between the same values (all of them are pure). Under
// fast math (graphics) Reflect and Cross are still contracted (matches bit for bit on the GPU tested); Refract's
// compiled expression differs from the IR in the last bits, so it is written as the IR spells it. A scalar operand
// has no MSL spelling: it uses the same formulas with the dot product x * y.
Value* Translator::geometric(const Inst& in) {
  const uint32_t op = in.w[4];
  auto a = [&](unsigned i) { return val(in.w[5 + i]); };
  const bool precise = compute();
  Value* x = a(0);
  const unsigned n = x->type->kind == Type::Vector ? x->type->n : 1;
  auto lanes = [&](Value* v) {
    std::vector<Value*> r;
    for (unsigned c = 0; c < n; ++c) r.push_back(n > 1 ? b_->extractElement(v, cint(c)) : v);
    return r;
  };
  auto pack = [&](const std::vector<Value*>& s) -> Value* {
    if (n == 1) return s[0];
    Value* r = m_.constUndef(m_.vecTy(f32_, n));
    for (unsigned c = 0; c < n; ++c) r = b_->insertElement(r, s[c], cint(c));
    return r;
  };
  auto each = [&](const std::function<Value*(unsigned)>& f) {
    std::vector<Value*> s;
    for (unsigned c = 0; c < n; ++c) s.push_back(f(c));
    return pack(s);
  };
  auto mul = [&](Value* p, Value* q) { return b_->binop(FMul, p, q); };
  auto fmad = [&](Value* p, Value* q, Value* r) {
    return intrinsic("llvm.fmuladd.f32", f32_, {p, q, r}, AttrClass::Pure);
  };
  auto dot = [&](Value* p, Value* q) -> Value* {
    if (n == 1) return mul(p, q);
    return intrinsic("air.dot.v" + std::to_string(n) + "f32", f32_, {p, q}, AttrClass::Pure);
  };
  auto isInf = [&](Value* f) {
    return b_->icmp(I_EQ, b_->binop(And, b_->cast(BitCast, f, i32_), cint(0x7FFFFFFF)), cint(0x7F800000));
  };
  auto scale = [&](const std::vector<Value*>& v, float k) {
    std::vector<Value*> s;
    for (Value* e : v) s.push_back(mul(e, m_.constFloat(k)));
    return s;
  };
  auto length = [&](const std::vector<Value*>& v) -> Value* {
    if (n == 1) return fast("fabs", {v[0]});
    Value* d = dot(pack(v), pack(v));
    if (!precise) return fast("sqrt", {d});
    auto scaledRoot = [&](float k) {
      Value* p = pack(scale(v, k));
      return fast("sqrt", {dot(p, p)});
    };
    Value* big = mul(scaledRoot(std::ldexp(1.0f, -66)), m_.constFloat(std::ldexp(1.0f, 66)));
    Value* small = mul(scaledRoot(std::ldexp(1.0f, 64)), m_.constFloat(std::ldexp(1.0f, -64)));
    return b_->select(isInf(d), big,
                      b_->select(b_->fcmp(F_OLT, d, m_.constFloat(std::ldexp(1.0f, -103))), small, fast("sqrt", {d})));
  };
  switch (op) {
    case GLSLstd450Length:
      return length(lanes(x));
    case GLSLstd450Distance: {
      Value* y = a(1);
      std::vector<Value*> p = lanes(x), q = lanes(y), d;
      for (unsigned c = 0; c < n; ++c) d.push_back(b_->binop(FSub, p[c], q[c]));
      return length(d);
    }
    case GLSLstd450Normalize: {
      std::vector<Value*> v = lanes(x);
      Value* d = dot(x, x);
      if (!precise) {
        Value* r = fast("rsqrt", {d});
        return each([&](unsigned c) { return mul(v[c], r); });
      }
      // Infinite component: NaN. Dot overflow: rescale by 2^-66; dot underflow: by 2^64 (an all-zero vector stays
      // that scaled zero); then multiply by rsqrt of the rescaled dot.
      Value* anyInf = isInf(v[0]);
      for (unsigned c = 1; c < n; ++c) anyInf = b_->binop(Or, anyInf, isInf(v[c]));
      std::vector<Value*> y = scale(v, std::ldexp(1.0f, -66)), z = scale(v, std::ldexp(1.0f, 64));
      Value *d1 = dot(pack(y), pack(y)), *d2 = dot(pack(z), pack(z));
      Value* over = isInf(d);
      Value* under = b_->fcmp(F_OLT, d, m_.constFloat(std::ldexp(1.0f, -103)));
      Value* dd = b_->select(over, d1, b_->select(under, d2, d));
      Value* r = fast("rsqrt", {dd});
      Value* zeros = b_->binop(And, under, b_->fcmp(F_OEQ, d2, m_.constFloat(0)));
      Value* nan = m_.constFPBits(f32_, 0x7FC00000);
      return each([&](unsigned c) {
        Value* vc = b_->select(over, y[c], b_->select(under, z[c], v[c]));
        return b_->select(anyInf, nan, b_->select(zeros, z[c], mul(vc, r)));
      });
    }
    case GLSLstd450FaceForward: {
      // N if dot(Nref, I) < 0, else -N.
      std::vector<Value*> v = lanes(x);
      Value* neg = b_->fcmp(F_OLT, dot(a(2), a(1)), m_.constFloat(0));
      return each([&](unsigned c) { return b_->select(neg, v[c], negate(v[c])); });
    }
    case GLSLstd450Reflect: {
      // I - 2 * dot(N, I) * N.
      std::vector<Value*> i = lanes(x), nn = lanes(a(1));
      Value* t = mul(dot(a(1), x), m_.constFloat(2));
      return each([&](unsigned c) { return fmad(negate(t), nn[c], i[c]); });
    }
    case GLSLstd450Refract: {
      // k = 1 - eta^2 * (1 - dot(N, I)^2); 0 if k < 0, else eta * I - (eta * dot(N, I) + sqrt(k)) * N.
      std::vector<Value*> i = lanes(x), nn = lanes(a(1));
      Value *eta = a(2), *d = dot(a(1), x), *k;
      Value* one = m_.constFloat(1);
      if (precise) {
        k = fmad(mul(eta, negate(eta)), fmad(negate(d), d, one), one);
      } else {
        k = b_->binop(FSub, one, mul(mul(eta, eta), b_->binop(FSub, one, mul(d, d))));
      }
      Value* neg = b_->fcmp(F_OLT, k, m_.constFloat(0));
      Value* root = fast("sqrt", {k});
      Value* m = precise ? fmad(eta, d, root) : b_->binop(FAdd, root, mul(d, eta));
      return each([&](unsigned c) {
        Value* r = precise ? fmad(eta, i[c], mul(nn[c], negate(m))) : b_->binop(FSub, mul(eta, i[c]), mul(m, nn[c]));
        return b_->select(neg, m_.constFloat(0), r);
      });
    }
    case GLSLstd450Cross: {
      if (n != 3) fail("Cross on other than a 3-component vector");
      std::vector<Value*> p = lanes(x), q = lanes(a(1));
      return each([&](unsigned c) -> Value* {
        unsigned j = (c + 1) % 3, k = (c + 2) % 3;  // p[j]*q[k] - q[j]*p[k]
        return fmad(p[j], q[k], mul(p[k], negate(q[j])));
      });
    }
  }
  fail("GLSL.std.450 geometric instruction " + std::to_string(op));
}

Value* Translator::packNormalized(const char* name, Value* x) {
  // Normalized packing leaves NaNs unspecified; use the D3D conversion choice of zero.
  Value* value = perComponent({x}, [&](const ValueList& s) {
    return b_->select(b_->fcmp(F_UNO, s[0], s[0]), m_.constFloat(0), s[0]);
  });
  return intrinsic(name, i32_, {value}, AttrClass::Pure);
}

// Modf preserves the input sign on a zero fraction (including infinities). Frexp normalizes subnormals
// exactly before reading the exponent; special values keep their bits and have a deterministic zero exponent.
Value* Translator::splitFloat(const Inst& in, bool frexp) {
  Value* x = val(in.w[5]);
  auto part = [&](bool second) {
    return perComponent({x}, [&](const ValueList& s) -> Value* {
      Value* raw = b_->cast(BitCast, s[0], i32_);
      Value* magnitude = b_->binop(And, raw, cint(0x7FFFFFFF));
      if (!frexp) {
        Value* integral = intrinsic("air.trunc.f32", f32_, {s[0]}, AttrClass::Pure);
        if (second) return integral;
        Value* frac = b_->cast(BitCast, b_->binop(FSub, s[0], integral), i32_);
        Value* isInf = b_->icmp(I_EQ, magnitude, cint(0x7F800000));
        Value* absFrac = b_->binop(And, frac, cint(0x7FFFFFFF));
        absFrac = b_->select(b_->icmp(I_ULT, magnitude, cint(0x3F800000)), magnitude, absFrac);
        Value* sign = b_->binop(And, raw, cint(0x80000000));
        return b_->cast(BitCast, b_->binop(Or, b_->select(isInf, cint(0), absFrac), sign), f32_);
      }
      Value* tiny = b_->icmp(I_ULT, magnitude, cint(0x00800000));
      Value* leading = intrinsic("air.clz.i32", i32_, {magnitude, m_.constInt(i1_, 0)}, AttrClass::Pure);
      Value* shift = b_->binop(And, b_->binop(Sub, leading, cint(8)), cint(31));
      Value* mantissa = b_->binop(And, b_->binop(Shl, magnitude, shift), cint(0x007FFFFF));
      Value* sign = b_->binop(And, raw, cint(0x80000000));
      Value* normalized = b_->select(tiny, b_->binop(Or, b_->binop(Or, sign, mantissa), cint(0x00800000)), raw);
      Value* special = b_->binop(Or, b_->icmp(I_EQ, magnitude, cint(0)), b_->icmp(I_UGE, magnitude, cint(0x7F800000)));
      if (second) {
        Value* exp = b_->binop(And, b_->binop(LShr, normalized, cint(23)), cint(255));
        exp = b_->binop(Sub, b_->binop(Sub, exp, cint(126)), b_->select(tiny, shift, cint(0)));
        return b_->select(special, cint(0), exp);
      }
      Value* fraction = b_->binop(Or, b_->binop(And, normalized, cint(0x807FFFFF)), cint(0x3F000000));
      return b_->cast(BitCast, b_->select(special, raw, fraction), f32_);
    });
  };
  Value *fraction = part(false), *whole = part(true);
  bool structure = in.w[4] == GLSLstd450ModfStruct || in.w[4] == GLSLstd450FrexpStruct;
  if (!structure) {
    store(ptrs_[in.w[6]], whole);
    return fraction;
  }
  Value* r = b_->insertValue(m_.constUndef(llvmType(in.operand(0))), fraction, {0});
  return b_->insertValue(r, whole, {1});
}

// FindUMsb / FindSMsb: the index of the most significant set bit, or of the most significant bit differing from
// the sign for a negative signed value (so FindSMsb(-1) is -1 as well).
Value* Translator::findMsb(Value* x, bool sign) {
  if (scalarType(x->type) != i32_) fail("non-32-bit GLSL bit scan");
  return perComponent({x}, [&](const ValueList& s) {
    Value* v = s[0];
    if (sign) v = b_->binop(Xor, b_->binop(AShr, v, cint(31)), v);
    Value* clz = intrinsic("air.clz.i32", i32_, {v, m_.constInt(i1_, 0)}, AttrClass::Pure);
    return b_->binop(Sub, cint(31), clz);
  });
}

// Queries use the same texture handle as reads/samples; array layer counts are not mipmapped.
Value* Translator::imageQuery(const Inst& in) {
  auto it = loadedImages_.find(in.operand(2));
  if (it == loadedImages_.end()) fail("query from something other than an image");
  const SType& image = type(it->second.type);
  Value* texture = val(in.operand(2));
  const std::string suffix = std::string(isDepthTexture(image, texture) ? "depth_" : "texture_") + imageDimension(image);
  Type* result = llvmType(in.operand(0));
  Type* component = scalarType(result);
  if (component->kind != Type::Int || component->n > 32) fail("unsupported image query result type");
  auto query = [&](const char* what, bool lod) {
    std::vector<Value*> args = {texture};
    if (lod && !image.multisampled) args.push_back(in.op == spv::OpImageQuerySizeLod ? val(in.operand(3)) : cint(0));
    Value* value = intrinsic(std::string("air.get_") + what + "_" + suffix, i32_, args, AttrClass::TextureRead);
    return component == i32_ ? value : b_->cast(Trunc, value, component);
  };
  if (image.dim == spv::DimBuffer) fail("packed texel buffers cannot report their logical length");
  if (in.op == spv::OpImageQueryLevels) {
    if (image.multisampled) fail("mip levels of multisampled image");
    return query("num_mip_levels", false);
  }
  if (in.op == spv::OpImageQuerySamples) {
    if (!image.multisampled) fail("sample count of non-multisampled image");
    return query("num_samples", false);
  }
  unsigned dimensions = image.dim == spv::Dim1D ? 1 : image.dim == spv::Dim3D ? 3 : 2;
  if (dimensions == 1 && !image.arrayed) return query("width", true);
  Value* r = m_.constUndef(result);
  const char* names[] = {"width", "height", "depth"};
  for (unsigned k = 0; k < dimensions; ++k) r = b_->insertElement(r, query(names[k], true), cint(k));
  if (image.arrayed) r = b_->insertElement(r, query("array_size", false), cint(dimensions));
  return r;
}

// The remaining 32-bit atomic forms. Metal 3.1 only exposes relaxed memory ordering. A strong compare/exchange
// retries a weak failure only while the observed value still equals the comparator, so spurious failures cannot leak.
Value* Translator::atomicExtra(const Inst& in) {
  bool isStore = in.op == spv::OpAtomicStore;
  unsigned base = isStore ? 0 : 2;
  const Pointer& p = ptrs_[in.operand(base)];
  bool local = compute() && p.kind == Pointer::Private && p.addrSpace == 3;
  if (!local && (p.kind != Pointer::Buffer || p.addrSpace != 1)) fail("atomic on non-device memory");
  uint32_t scope = constU32(in.operand(base + 1));
  if (scope != spv::ScopeDevice && scope != spv::ScopeWorkgroup && scope != spv::ScopeSubgroup &&
      scope != spv::ScopeInvocation)
    fail("atomic scope");
  uint32_t semantics = constU32(in.operand(base + 2));
  if (semantics & ~uint32_t(spv::MemorySemanticsUniformMemoryMask | spv::MemorySemanticsWorkgroupMemoryMask |
                            spv::MemorySemanticsCrossWorkgroupMemoryMask | spv::MemorySemanticsVolatileMask))
    fail("atomic memory ordering requires Metal 3.2");
  Value* ptr = local ? p.ptr : bufferAddress(p, i32_);
  Value* isVolatile = m_.constInt(i1_, bool(semantics & spv::MemorySemanticsVolatileMask));
  std::string prefix = std::string("air.atomic.") + (local ? "local." : "global.");
  if (in.op == spv::OpAtomicLoad)
    return intrinsic(prefix + "load.i32", i32_, {ptr, cint(0), cint(local ? 1 : 2), isVolatile}, AttrClass::Atomic);
  if (isStore)
    return intrinsic(prefix + "store.i32", m_.voidTy(),
                     {ptr, val(in.operand(3)), cint(0), cint(local ? 1 : 2), isVolatile}, AttrClass::Atomic);
  if (in.op == spv::OpAtomicIIncrement || in.op == spv::OpAtomicIDecrement)
    return intrinsic(prefix + (in.op == spv::OpAtomicIIncrement ? "add.u.i32" : "sub.u.i32"), i32_,
                     {ptr, cint(1), cint(0), cint(local ? 1 : 2), m_.constInt(i1_, 1)}, AttrClass::Atomic);
  uint32_t failure = constU32(in.operand(5));
  if (failure & ~uint32_t(spv::MemorySemanticsUniformMemoryMask | spv::MemorySemanticsWorkgroupMemoryMask |
                          spv::MemorySemanticsCrossWorkgroupMemoryMask | spv::MemorySemanticsVolatileMask))
    fail("atomic failure ordering requires Metal 3.2");
  isVolatile = m_.constInt(i1_, bool((semantics | failure) & spv::MemorySemanticsVolatileMask));
  std::string name = std::string("s2a.cmpxchg.") + (local ? "local" : "global");
  Function* helper = nullptr;
  if (auto it = decls_.find(name); it != decls_.end())
    helper = it->second;
  else {
    Function* weak = declare(prefix + "cmpxchg.weak.i32", i32_,
                             {ptr->type, m_.ptrTy(i32_), i32_, i32_, i32_, i32_, i1_}, AttrClass::Atomic);
    helper = declare(name, i32_, {ptr->type, i32_, i32_, i1_}, AttrClass::Atomic);
    helper->linkage = Link_Internal;
    BasicBlock *entry = m_.addBlock(helper), *retry = m_.addBlock(helper), *done = m_.addBlock(helper);
    Builder h(m_, entry);
    Value* expected = h.allocaInst(i32_, 4);
    h.store(helper->args[1], expected, 4);
    h.br(retry);
    h.setInsertBlock(retry);
    Value* success = h.call(
        weak, {helper->args[0], expected, helper->args[2], cint(0), cint(0), cint(local ? 1 : 2), helper->args[3]});
    Value* observed = h.load(i32_, expected, 4);
    Value* stop = h.icmp(I_NE, success, cint(0));
    stop = h.binop(Or, stop, h.icmp(I_NE, observed, helper->args[1]));
    h.condBr(stop, done, retry);
    h.setInsertBlock(done);
    h.ret(observed);
#ifndef NDEBUG
    if (std::string problem = verifyFunction(helper); !problem.empty()) fail("atomic helper: " + problem);
    if (std::string problem = verifyDominance(helper); !problem.empty()) fail("atomic helper: " + problem);
#endif
  }
  return b_->call(helper, {ptr, val(in.operand(7)), val(in.operand(6)), isVolatile});
}

// Read-modify-write atomics on device or threadgroup memory. Guest shaders use And/Or on the shared memory
// buffer and Add on the occlusion counter; compute shaders get the 32-bit integer operations.
Value* Translator::atomic(const Inst& in) {
  uint32_t scope = constU32(in.operand(3)), semantics = constU32(in.operand(4));
  if (scope != spv::ScopeDevice && scope != spv::ScopeWorkgroup && scope != spv::ScopeSubgroup &&
      scope != spv::ScopeInvocation)
    fail("atomic scope");
  if (semantics & ~uint32_t(spv::MemorySemanticsUniformMemoryMask | spv::MemorySemanticsWorkgroupMemoryMask |
                            spv::MemorySemanticsCrossWorkgroupMemoryMask | spv::MemorySemanticsVolatileMask))
    fail("atomic memory ordering requires Metal 3.2");
  const Pointer& p = ptrs_[in.operand(2)];
  bool local = compute() && p.kind == Pointer::Private && p.addrSpace == 3;
  if (!local && (p.kind != Pointer::Buffer || p.addrSpace != 1)) fail("atomic on non-device memory");
  const char* name = nullptr;
  char sign = compute() ? 'u' : 's';
  switch (in.op) {
    case spv::OpAtomicAnd:
      name = "and";
      break;
    case spv::OpAtomicOr:
      name = "or";
      break;
    case spv::OpAtomicIAdd:
      // The ZPD counter's increments in pixel shaders: MSL atomic_uint.
      name = "add";
      sign = 'u';
      break;
    case spv::OpAtomicExchange:
      name = "xchg";
      sign = 0;
      break;
    default:
      if (!compute() && in.op != spv::OpAtomicSMin && in.op != spv::OpAtomicSMax && in.op != spv::OpAtomicUMin &&
          in.op != spv::OpAtomicUMax)
        fail("atomic operation " + std::to_string(in.op));
      switch (in.op) {
        case spv::OpAtomicXor:
          name = "xor";
          break;
        case spv::OpAtomicISub:
          name = "sub";
          break;
        case spv::OpAtomicSMin:
          name = "min";
          sign = 's';
          break;
        case spv::OpAtomicSMax:
          name = "max";
          sign = 's';
          break;
        case spv::OpAtomicUMin:
          name = "min";
          break;
        case spv::OpAtomicUMax:
          name = "max";
          break;
        default:
          fail("atomic operation " + std::to_string(in.op));
      }
  }
  std::string fn = std::string("air.atomic.") + (local ? "local." : "global.") + name;
  if (sign) fn += std::string(".") + sign;
  fn += ".i32";
  Value* ptr = local ? p.ptr : bufferAddress(p, i32_);
  return intrinsic(fn, i32_, {ptr, val(in.operand(5)), cint(0), cint(local ? 1 : 2), m_.constInt(i1_, 1)},
                   AttrClass::Atomic);
}

// OpControlBarrier: the memory classes in its semantics select the mem_flags of threadgroup_barrier.
void Translator::controlBarrier(const Inst& in) {
  if (!compute()) fail("barrier outside compute");
  uint32_t execution = constU32(in.operand(0)), semantics = constU32(in.operand(2));
  uint32_t flags = 0;
  if (semantics & spv::MemorySemanticsWorkgroupMemoryMask) flags |= 2;
  if (semantics & (spv::MemorySemanticsUniformMemoryMask | spv::MemorySemanticsCrossWorkgroupMemoryMask)) flags |= 1;
  if (semantics & spv::MemorySemanticsImageMemoryMask) flags |= 4;
  if (semantics & ~uint32_t(spv::MemorySemanticsWorkgroupMemoryMask | spv::MemorySemanticsUniformMemoryMask |
                            spv::MemorySemanticsCrossWorkgroupMemoryMask | spv::MemorySemanticsImageMemoryMask |
                            spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsAcquireMask |
                            spv::MemorySemanticsReleaseMask | spv::MemorySemanticsSequentiallyConsistentMask))
    fail("barrier semantics " + std::to_string(semantics));
  if (execution != spv::ScopeWorkgroup && execution != spv::ScopeSubgroup) fail("barrier scope");
  intrinsic(execution == spv::ScopeWorkgroup ? "air.wg.barrier" : "air.simdgroup.barrier", m_.voidTy(),
            {cint(flags), cint(1)}, AttrClass::Barrier);
}

Value* Translator::packedTexelCoordinates(Value* index) {
  Value* width = cint(kTexelBufferRowWidth);
  Value* xy = m_.constUndef(m_.vecTy(i32_, 2));
  xy = b_->insertElement(xy, b_->binop(URem, index, width), cint(0));
  return b_->insertElement(xy, b_->binop(UDiv, index, width), cint(1));
}

Value* Translator::storageImageIO(const Inst& in) {
  const bool write = in.op == spv::OpImageWrite;
  const unsigned base = write ? 0 : 2;
  auto loaded = loadedImages_.find(in.operand(base));
  if (loaded == loadedImages_.end() || !type(loaded->second.type).storageImage)
    fail("storage image operation requires a storage image");
  const auto& image = type(loaded->second.type);
  const SType& scalar = type(image.elem);
  const bool isFloat = scalar.op == spv::OpTypeFloat;
  const ImageAccess access = loaded->second.access;
  if (image.multisampled && write) fail("multisampled storage image writes are unsupported");
  if ((write && access == ImageAccess::Read) || (!write && access == ImageAccess::Write))
    fail("storage image operation conflicts with access qualifiers");
  const unsigned maskWord = write ? 4 : 5;
  const uint32_t mask = in.wc > maskWord ? in.w[maskWord] : 0;
  const bool texelBuffer = image.dim == spv::DimBuffer;
  uint32_t supportedOperands = spv::ImageOperandsNontemporalMask;
  if (texelBuffer) supportedOperands |= spv::ImageOperandsConstOffsetMask;
  if (image.multisampled) supportedOperands |= spv::ImageOperandsSampleMask;
  // Typed Metal texture operations already use the declared integer signedness.
  if (!isFloat) supportedOperands |= scalar.isSigned ? spv::ImageOperandsSignExtendMask : spv::ImageOperandsZeroExtendMask;
  if (mask & ~supportedOperands) fail("unsupported storage image operands");
  if (image.multisampled && (!(mask & spv::ImageOperandsSampleMask) || in.wc <= maskWord + 1))
    fail("multisampled storage image reads require a sample index");

  Value* handle = val(in.operand(base));
  Value* coordinate = val(in.operand(base + 1));
  const bool cube = image.dim == spv::DimCube;
  const unsigned dimensions = (image.dim == spv::Dim1D || texelBuffer) ? 1 : image.dim == spv::Dim3D ? 3 : 2;
  const unsigned components = coordinate->type->kind == Type::Vector ? coordinate->type->n : 1;
  const bool hasSlice = cube || image.arrayed;
  if (components < dimensions + unsigned(hasSlice)) fail("storage image coordinate size");
  Value* slice = hasSlice ? b_->extractElement(coordinate, cint(dimensions)) : nullptr;
  Value* coord = leadingComponents(coordinate, dimensions);
  if (mask & spv::ImageOperandsConstOffsetMask) coord = b_->binop(Add, coord, val(in.w[maskWord + 1]));
  if (texelBuffer) coord = packedTexelCoordinates(coord);
  ValueList args{handle, coord};
  if (cube && image.arrayed) {
    // SPIR-V uses a flat face index. Metal takes the face and array layer separately.
    args.push_back(b_->binop(URem, slice, cint(6)));
    args.push_back(b_->binop(UDiv, slice, cint(6)));
  } else if (slice) {
    args.push_back(slice);
  }

  const char* suffix = textureVectorSuffix(scalar);
  const std::string dimension = imageDimension(image);
  Type* texel = m_.vecTy(isFloat ? f32_ : i32_, 4);
  if (write) {
    Value* value = val(in.operand(base + 2));
    if (value->type != texel) {
      Value* padded = m_.constNull(texel);
      const bool vector = value->type->kind == Type::Vector;
      const unsigned lanes = vector ? value->type->n : 1;
      if (lanes > 4 || (vector ? value->type->elem : value->type) != texel->elem)
        fail("storage image texel type");
      for (unsigned i = 0; i < lanes; ++i) {
        Value* lane = vector ? b_->extractElement(value, cint(i)) : value;
        padded = b_->insertElement(padded, lane, cint(i));
      }
      value = padded;
    }
    args.push_back(value);
  }
  args.push_back(image.multisampled ? val(in.w[maskWord + 1]) : cint(0));
  args.push_back(cint(static_cast<int>(access)));

  if (write) {
    intrinsic("air.write_texture_" + dimension + suffix, m_.voidTy(), args, AttrClass::TextureWrite);
    // Make the write visible to subsequent reads from the same thread.
    if (access == ImageAccess::ReadWrite)
      intrinsic("air.fence_texture_" + dimension, m_.voidTy(), {handle}, AttrClass::TextureFence);
    return nullptr;
  }
  Type* requested = llvmType(in.operand(0));
  const bool scalarResult = requested == texel->elem;
  if (!scalarResult && (requested->kind != Type::Vector || requested->elem != texel->elem || requested->n > 4))
    fail("storage image read result type");
  Value* value = textureResult("air.read_texture_" + dimension + suffix, texel, args, AttrClass::TextureRead);
  return leadingComponents(value, scalarResult ? 1 : requested->n);
}

// AIR 2.2 adds a residency flag to the result.
Value* Translator::textureResult(const std::string& name, Type* texel, ValueRef args, AttrClass attrs) {
  if (!hasTextureResidency()) return intrinsic(name, texel, args, attrs);
  return b_->extractValue(intrinsic(name, m_.literalStructTy({texel, i8_}), args, attrs), {0});
}

// OpImageFetch: texture.read(coordinate, lod or sample).
Value* Translator::fetch(const Inst& in) {
  if (!directResources()) fail("OpImageFetch requires direct bindings");
  auto it = loadedImages_.find(in.operand(2));
  if (it == loadedImages_.end()) fail("fetch from something other than a loaded image variable");
  const SType& image = type(it->second.type);
  if (image.storageImage) fail("fetch from a storage image");
  const bool texelBuffer = image.dim == spv::DimBuffer;
  if (image.dim != spv::Dim2D && (image.arrayed ||
      (image.dim != spv::Dim1D && image.dim != spv::Dim3D && !texelBuffer)))
    fail("fetch requires a texel buffer or a 1D, 2D, 2D array or 3D image");
  const SType& texel = type(image.elem);
  const uint32_t mask = in.wc > 5 ? in.operand(4) : 0;
  if (texelBuffer) {
    const bool isFloat = texel.op == spv::OpTypeFloat;
    uint32_t allowed = spv::ImageOperandsConstOffsetMask | spv::ImageOperandsNontemporalMask;
    if (!isFloat) allowed |= texel.isSigned ? spv::ImageOperandsSignExtendMask : spv::ImageOperandsZeroExtendMask;
    if (mask & ~allowed) fail("texel buffer fetch operands");
    Value* coord = leadingComponents(val(in.operand(3)), 1);
    if (mask & spv::ImageOperandsConstOffsetMask) coord = b_->binop(Add, coord, val(in.w[6]));
    return readSampledTexture(image, val(in.operand(2)), packedTexelCoordinates(coord), cint(0));
  }
  uint32_t allowed = spv::ImageOperandsLodMask | spv::ImageOperandsConstOffsetMask |
                     spv::ImageOperandsSampleMask | spv::ImageOperandsNontemporalMask;
  if (texel.op == spv::OpTypeInt)
    allowed |= texel.isSigned ? spv::ImageOperandsSignExtendMask : spv::ImageOperandsZeroExtendMask;
  if (mask & ~allowed) fail("fetch operands");
  if (bool(mask & spv::ImageOperandsSampleMask) != image.multisampled) fail("fetch operand does not match the image");
  unsigned word = 6;
  Value* index = mask & spv::ImageOperandsLodMask ? val(in.w[word++]) : cint(0);
  if (image.dim == spv::Dim1D) {
    uint32_t lod;
    if (index->type != i32_ || !constU32(index, lod) || lod != 0)
      fail("1D texture fetch requires a constant LOD of zero");
  }
  Value* combined = val(in.operand(3));
  const unsigned dimensions = image.dim == spv::Dim1D ? 1 : image.dim == spv::Dim2D ? 2 : 3;
  Value* layer = image.arrayed ? b_->extractElement(combined, cint(dimensions)) : nullptr;
  Value* coord = leadingComponents(combined, dimensions);
  if (mask & spv::ImageOperandsConstOffsetMask) coord = b_->binop(Add, coord, val(in.w[word++]));
  if (image.multisampled) index = val(in.w[word]);
  return readSampledTexture(image, val(in.operand(2)), coord, index, layer);
}

Value* Translator::readSampledTexture(const SType& image, Value* texture, Value* coord, Value* index, Value* layer) {
  const auto& scalar = type(image.elem);
  const bool isFloat = scalar.op == spv::OpTypeFloat;
  const char* suffix = textureVectorSuffix(scalar);
  const bool depth = isDepthTexture(image, texture);
  ValueList args{texture};
  if (depth) args.push_back(cint(1));
  args.push_back(coord);
  if (layer) args.push_back(layer);
  args.push_back(index);
  // The last immediate is the texture's declared access: sample 0, read 1 (multisampling).
  args.push_back(cint(image.multisampled ? 1 : 0));
  if (depth) {
    Value* value = textureResult(std::string("air.read_depth_") + imageDimension(image) + ".f32",
                                 f32_, args, AttrClass::TextureRead);
    Value* rgba = b_->insertElement(m_.constNull(v4f32_), value, cint(0));
    return b_->insertElement(rgba, m_.constFloat(1), cint(3));
  }
  return textureResult(std::string("air.read_texture_") + imageDimension(image) + suffix,
                       m_.vecTy(isFloat ? f32_ : i32_, 4), args, AttrClass::TextureRead);
}

Value* Translator::readInputAttachment(const Inst& in, const SType& image) {
  const bool direct = directResources();
  if (llvmType(in.operand(0)) != m_.vecTy(llvmType(image.elem), 4))
    fail("input attachment read must return a four-component texel");
  if (!isConstant(in.operand(3))) fail("input attachment requires zero coordinates");
  Constant* coord = consts_[in.operand(3)];
  bool zero = coord->ck == Constant::Null;
  if (coord->ck == Constant::Aggregate) {
    zero = coord->ops.size() == 2;
    for (Constant* lane : coord->ops) {
      uint32_t value;
      zero &= constU32(lane, value) && value == 0;
    }
  }
  if (!zero || coord->type != m_.vecTy(i32_, 2)) fail("input attachment requires zero int2 coordinates");
  if (image.multisampled) {
    if (in.wc != 7 || in.operand(4) != spv::ImageOperandsSampleMask)
      fail("multisampled input attachment requires a sample index");
    if (!direct && !sampleIdLoads_.count(in.operand(5)))
      fail("framebuffer feedback can only read the current SampleId");
  } else if (in.wc != 5) {
    fail("single-sample input attachment operands");
  }
  Value* source = val(in.operand(2));
  if (!direct) return source;

  // A texture-backed attachment is read at the current pixel, with an explicit sample index for MSAA.
  Value* xy = leadingComponents(main_->args[argFragmentPosition_], 2);
  Value* pixel = intrinsic("air.convert.u.v2i32.f.v2f32", m_.vecTy(i32_, 2), {xy}, AttrClass::Pure);
  return readSampledTexture(image, source, pixel, image.multisampled ? val(in.operand(5)) : cint(0));
}

// The array layer of an image sample: SPIR-V (and Vulkan) take clamp(RoundEven(coordinate), 0, layers - 1). rint is the
// round-half-even; air.convert.u.i32.f.f32 is the conversion Apple's compiler writes for an MSL float -> uint cast,
// which saturates (negative and NaN become 0, too large becomes 0xffffffff) where fptoui would be poison. The upper
// clamp to the last layer is the sampler's (checked by tests/tex_gpu.mm with 1e20).
Value* Translator::arrayLayer(Value* coordinate) {
  return intrinsic("air.convert.u.i32.f.f32", i32_, {fast("rint", {coordinate})}, AttrClass::Pure);
}

Value* Translator::sample(const Inst& in, bool project) {
  auto it = sampledImages_.find(in.operand(2));
  if (it == sampledImages_.end()) fail("sample without OpSampledImage");
  auto [tex, smp] = it->second;
  const SType& image = type(sampledImageType_.at(in.operand(2)));
  const bool depth = isDepthTexture(image, tex);
  if (image.multisampled) fail("sampling a multisampled texture");
  const auto& scalar = type(image.elem);
  const char* suffix = textureVectorSuffix(scalar);
  Type* resultType = scalar.op == spv::OpTypeFloat ? v4f32_ : m_.vecTy(i32_, 4);
  Value* coord = val(in.operand(3));
  uint32_t mask = in.wc > 5 ? in.operand(4) : 0;
  unsigned w = 6;
  bool lod = false;
  Value* value = m_.constFloat(0.0f);
  Value *dx = nullptr, *dy = nullptr;
  if (mask & spv::ImageOperandsBiasMask) value = val(in.w[w++]);
  if (mask & spv::ImageOperandsLodMask) {
    value = val(in.w[w++]);
    lod = true;
  }
  if (mask & spv::ImageOperandsGradMask) {
    dx = val(in.w[w++]);
    dy = val(in.w[w++]);
  }
  Value* offset = nullptr;
  if (mask & spv::ImageOperandsConstOffsetMask) offset = val(in.w[w++]);
  if (mask & ~uint32_t(spv::ImageOperandsBiasMask | spv::ImageOperandsLodMask | spv::ImageOperandsGradMask |
                       spv::ImageOperandsConstOffsetMask))
    fail("image operands " + std::to_string(mask));
  if (compute() && !lod) fail("compute texture sampling requires an explicit Lod");
  if (image.dim == spv::Dim1D) {
    // Metal restricts native 1D textures to one mip level and exposes only base-level sampling.
    Value* uv = leadingComponents(coord, 1);
    if (project) uv = b_->binop(FDiv, uv, b_->extractElement(coord, cint(1)));
    ValueList args{tex, smp, uv, m_.constInt(i1_, offset != nullptr), offset ? offset : cint(0),
                   m_.constInt(i1_, 0), m_.constFloat(0)};
    if (hasTextureResidency()) args.push_back(m_.constFloat(0));
    args.push_back(cint(0));
    return textureResult(std::string("air.sample_texture_1d") + suffix, resultType, args, AttrClass::Texture);
  }
  const char* dimension;
  unsigned components;
  switch (image.dim) {
    case spv::Dim2D: dimension = "2d"; components = 2; break;
    case spv::Dim3D: dimension = "3d"; components = 3; break;
    case spv::DimCube: dimension = "cube"; components = 3; break;
    default: fail("image dimension");
  }
  const bool hasOffset = image.dim != spv::DimCube;
  if (offset && !hasOffset) fail("offset for cube texture");
  // The same revision that adds residency also adds a minimum LOD operand.
  const bool hasMinLod = hasTextureResidency();
  Value* uv = leadingComponents(coord, components);
  if (project) {
    if (image.arrayed || image.dim == spv::DimCube) fail("projective sampling requires a non-arrayed 2D or 3D image");
    uv = b_->binop(FDiv, uv, splat(b_->extractElement(coord, cint(components)), components));
  }
  ValueList args{tex, smp};
  if (depth) args.push_back(cint(1));
  args.push_back(uv);
  if (image.arrayed) args.push_back(arrayLayer(b_->extractElement(coord, cint(components))));
  Value* zero = m_.constFloat(0);
  if (dx) {
    args.push_back(dx);
    args.push_back(dy);
    if (hasMinLod) args.push_back(zero);
  }
  if (hasOffset) {
    args.push_back(m_.constInt(i1_, 1));
    args.push_back(offset ? offset : m_.constNull(m_.vecTy(i32_, components)));
  }
  if (!dx) {
    args.push_back(m_.constInt(i1_, lod ? 1 : 0));
    args.push_back(value);
    if (hasMinLod) args.push_back(zero);
  }
  args.push_back(cint(0));
  std::string name = std::string(depth ? "air.sample_depth_" : "air.sample_texture_") + dimension +
                     (image.arrayed ? "_array" : "") + (dx ? "_grad" : "") + (depth ? ".f32" : suffix);
  Value* sample = textureResult(name, depth ? f32_ : resultType, args,
                                dx ? AttrClass::TextureRead : AttrClass::Texture);
  if (!depth) return sample;
  Value* rgba = b_->insertElement(m_.constNull(v4f32_), sample, cint(0));
  return b_->insertElement(rgba, m_.constFloat(1), cint(3));
}

Value* Translator::sampleCompare(const Inst& in, bool project) {
  const auto sampled = sampledImages_.find(in.operand(2));
  if (sampled == sampledImages_.end()) fail("depth comparison without a sampled image");
  const SType& image = type(sampledImageType_.at(in.operand(2)));
  if (!isDepthTexture(image, sampled->second.first)) fail("depth comparison requires a sampled depth image");

  const uint32_t mask = in.wc > 6 ? in.operand(5) : 0;
  if (mask & ~uint32_t(spv::ImageOperandsBiasMask | spv::ImageOperandsLodMask |
                       spv::ImageOperandsGradMask | spv::ImageOperandsConstOffsetMask))
    fail("depth comparison image operands");
  const bool gradient = (mask & spv::ImageOperandsGradMask) != 0;
  const bool nativeGradient = gradient &&
      (platform_ != mtlb::Platform::MacOS || !(airVersion_ < mtlb::Version{2, 3}));
  const bool lod = (mask & spv::ImageOperandsLodMask) != 0 || (gradient && !nativeGradient);
  if (!lod && !nativeGradient &&
      (model_ != spv::ExecutionModelFragment || in.op == spv::OpImageSampleDrefExplicitLod ||
       in.op == spv::OpImageSampleProjDrefExplicitLod))
    fail("depth comparison requires an explicit Lod or Grad");
  const bool hasOffset = image.dim == spv::Dim2D;
  const unsigned components = hasOffset ? 2 : 3;
  if (!hasOffset && (mask & spv::ImageOperandsConstOffsetMask)) fail("offset for cube depth texture");

  unsigned word = 7;
  auto* const zero = m_.constFloat(0);
  Value* level = mask & (spv::ImageOperandsBiasMask | spv::ImageOperandsLodMask) ? val(in.w[word++]) : zero;
  Value* dx = nullptr;
  Value* dy = nullptr;
  if (gradient) {
    dx = val(in.w[word++]);
    dy = val(in.w[word++]);
    const auto* gradientType = m_.vecTy(f32_, components);
    if (dx->type != gradientType || dy->type != gradientType)
      fail("depth comparison gradient type");
    if (!nativeGradient) {
      // macOS before Metal 2.3 can express a zero gradient as base-level comparison.
      const auto isZero = [](Value* value) {
        if (value->vk != Value::Const) return false;
        const auto* constant = static_cast<Constant*>(value);
        return constant->ck == Constant::Null ||
            (constant->ck == Constant::Aggregate &&
             std::all_of(constant->ops.begin(), constant->ops.end(), [](const Constant* lane) {
               return lane->ck == Constant::Null ||
                      (lane->ck == Constant::FP && (lane->bits & 0x7fffffffu) == 0);
             }));
      };
      if (!isZero(dx) || !isZero(dy))
        fail("nonzero depth comparison gradients require macOS Metal 2.3 or later");
    }
  }
  Value* coord = val(in.operand(3));
  Value* uv = leadingComponents(coord, components);
  Value* reference = val(in.operand(4));
  if (project) {
    if (!hasOffset || image.arrayed) fail("projective depth sampling requires a non-arrayed 2D image");
    Value* q = b_->extractElement(coord, cint(components));
    uv = b_->binop(FDiv, uv, splat(q, components));
    reference = b_->binop(FDiv, reference, q);
  }
  ValueList args{sampled->second.first, sampled->second.second, cint(1), uv};
  if (image.arrayed) args.push_back(arrayLayer(b_->extractElement(coord, cint(components))));
  args.push_back(reference);
  if (nativeGradient) {
    args.push_back(dx);
    args.push_back(dy);
    if (hasTextureResidency()) args.push_back(zero);
  }
  if (hasOffset) {
    args.push_back(m_.constInt(i1_, 1));
    args.push_back(mask & spv::ImageOperandsConstOffsetMask ? val(in.w[word]) : m_.constNull(m_.vecTy(i32_, 2)));
  }
  if (!nativeGradient) {
    args.push_back(m_.constInt(i1_, lod));
    args.push_back(level);
    if (hasTextureResidency()) args.push_back(zero);
  }
  args.push_back(cint(0));
  const std::string name = std::string("air.sample_compare_depth_") + imageDimension(image) +
                           (nativeGradient ? "_grad.f32" : ".f32");
  return textureResult(name, f32_, args, nativeGradient ? AttrClass::TextureRead : AttrClass::Texture);
}

Value* Translator::gather(const Inst& in) {
  auto sampled = sampledImages_.find(in.operand(2));
  if (sampled == sampledImages_.end()) fail("gather without a sampled image");
  const SType& image = type(sampledImageType_.at(in.operand(2)));
  const bool compare = in.op == spv::OpImageDrefGather;
  const bool depth = isDepthTexture(image, sampled->second.first);
  if ((compare && !depth) || image.multisampled || (image.dim != spv::Dim2D && image.dim != spv::DimCube))
    fail("gather requires a sampled 2D or cube image matching the comparison mode");
  const auto& scalar = type(image.elem);
  Type* resultType = scalar.op == spv::OpTypeFloat ? v4f32_ : m_.vecTy(i32_, 4);

  const uint32_t mask = in.wc > 6 ? in.operand(5) : 0;
  const bool hasOffset = image.dim == spv::Dim2D;
  if ((mask != 0 && mask != spv::ImageOperandsConstOffsetMask && mask != spv::ImageOperandsOffsetMask &&
       mask != spv::ImageOperandsConstOffsetsMask) || (mask && !hasOffset))
    fail("gather image operands");
  Value* component = val(in.operand(4));
  if (!compare) {
    const auto channel = constU32(in.operand(4));
    if (channel > 3) fail("gather component");
    if (depth && channel) return splat(m_.constFloat(channel == 3 ? 1 : 0), 4);
  }
  Value* coord = val(in.operand(3));
  unsigned components = hasOffset ? 2 : 3;
  ValueList args{sampled->second.first, sampled->second.second};
  if (depth) args.push_back(cint(1));
  args.push_back(leadingComponents(coord, components));
  if (image.arrayed) args.push_back(arrayLayer(b_->extractElement(coord, cint(components))));
  if (compare) args.push_back(component);
  if (hasOffset) args.push_back(m_.constInt(i1_, depth || mask != 0));
  const size_t offsetArg = args.size();
  if (hasOffset) args.push_back(m_.constNull(m_.vecTy(i32_, 2)));
  if (!depth) args.push_back(component);
  args.push_back(cint(0));

  std::string name = compare ? "air.gather_compare_depth_" : depth ? "air.gather_depth_" : "air.gather_texture_";
  name += imageDimension(image);
  name += compare ? ".f32" : textureVectorSuffix(scalar);
  if (mask == spv::ImageOperandsConstOffsetsMask) {
    // Each offset is relative to the top-left texel, which Metal returns in lane W.
    Value* offsets = val(in.operand(6));
    Value* result = m_.constUndef(resultType);
    for (unsigned i = 0; i < 4; ++i) {
      args[offsetArg] = b_->extractValue(offsets, {i});
      Value* values = textureResult(name, resultType, args, AttrClass::Texture);
      result = b_->insertElement(result, b_->extractElement(values, cint(3)), cint(i));
    }
    return result;
  }
  if (mask) args[offsetArg] = val(in.operand(6));
  return textureResult(name, resultType, args, AttrClass::Texture);
}

// ---------------------------------------------------------------- driver

std::vector<uint8_t> Translator::run() {
  // The triple Apple's compiler writes for the deployment target, e.g. `air64_v26-apple-macosx14.0.0` (see
  // mtlb::triple). An absent triple is rejected (metal-as then assumes AIR 1.8).
  char triple[64];
  m_.triple = mtlb::triple(platform_, target_.os_version, triple, sizeof triple);
  m_.datalayout = kDataLayout;
  m_.sourceFileName = "main";
  i1_ = m_.intTy(1);
  i8_ = m_.intTy(8);
  i16_ = m_.intTy(16);
  i32_ = m_.intTy(32);
  i64_ = m_.intTy(64);
  f16_ = m_.halfTy();
  f32_ = m_.floatTy();
  v4f32_ = m_.vecTy(f32_, 4);
  tlabTy_ = m_.structTy("struct.ArgumentBuffer");
  resHeapTy_ = m_.structTy("struct.ResourceHeap");
  smpHeapTy_ = m_.structTy("struct.SamplerHeap");
  samplerTy_ = m_.structTy("struct._sampler_t");
  // The handle type follows the image type's Dim and Arrayed, so it matches the view type the host binds
  // (MTLTextureType2D/2DArray/Cube/CubeArray/3D). Apple's compiler writes these struct names for the MSL texture types.
  textureTypes_[spv::Dim2D] = m_.structTy("struct._texture_2d_t");
  textureTypes_[spv::Dim2D | kMultisampledKey] = m_.structTy("struct._texture_2d_ms_t");
  textureTypes_[spv::Dim1D] = m_.structTy("struct._texture_1d_t");
  textureTypes_[spv::Dim2D | kArrayedKey] = m_.structTy("struct._texture_2d_array_t");
  textureTypes_[spv::DimCube] = m_.structTy("struct._texture_cube_t");
  textureTypes_[spv::DimCube | kArrayedKey] = m_.structTy("struct._texture_cube_array_t");
  textureTypes_[spv::Dim3D] = m_.structTy("struct._texture_3d_t");
  depthTextureTypes_[spv::Dim2D] = m_.structTy("struct._depth_2d_t");
  depthTextureTypes_[spv::Dim2D | kArrayedKey] = m_.structTy("struct._depth_2d_array_t");
  depthTextureTypes_[spv::DimCube] = m_.structTy("struct._depth_cube_t");
  depthTextureTypes_[spv::DimCube | kArrayedKey] = m_.structTy("struct._depth_cube_array_t");

#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
  StageTimer timer;
  // Debugging aid: S2A_DUMP_DIR=<dir> writes the module's bitcode after every pass (NN_pass.bc, for llvm-dis).
  const char* dumpDir = std::getenv("S2A_DUMP_DIR");
  int dumpIndex = 0;
  auto dump = [&](const char* pass) {
    if (!dumpDir) return;
    if (std::string problem = verifyFunction(main_); !problem.empty())
      fprintf(stderr, "VERIFY after %s: %s\n", pass, problem.c_str());
    if (std::string problem = verifyDominance(main_); !problem.empty())
      fprintf(stderr, "DOMINANCE after %s: %s\n", pass, problem.c_str());
    std::vector<uint8_t> bc = writeBitcode(m_);
    // The writer caches value ids (id + 1) in the scratch tags. The passes' dense numbering tests `tag - base < n` and
    // would take such a stale tag for its own, so move the tag counter past every id the writer handed out (there
    // are fewer ids than bytes of bitcode).
    m_.allocTags(uint32_t(bc.size()) + 64);
    char path[1024];
    snprintf(path, sizeof path, "%s/%02d_%s.bc", dumpDir, dumpIndex++, pass);
    if (FILE* f = fopen(path, "wb")) fwrite(bc.data(), 1, bc.size(), f), fclose(f);
  };
#endif
  decode();
  if (legacyAir() && !directResources())
    fail("legacy AIR requires direct graphics bindings");
  // Types from discarded entries can survive normalization. Apply Metal requirements
  // to the image resources used by the selected entry, before building their arguments.
  for (uint32_t var : globals_) {
    const auto& pointer = type(varType_[var]);
    if (pointer.storage != spv::StorageClassUniformConstant) continue;
    const auto* image = &type(pointer.elem);
    if (image->op == spv::OpTypeArray) image = &type(image->elem);
    if (image->op == spv::OpTypeSampledImage) image = &type(image->elem);
    if (image->op == spv::OpTypeImage) validateImageType(*image);
  }
  analyzeImageResources();
  buildSignature();
  buildEntry();
  if (functions_.size() > 1) translateHelpers();
  bodyFunction_ = main_;
  translateFunction(functionBegin_, functionEnd_);
  buildExit();
  auto optimize = [&](Function* function) {
    // Baked fetch state fixes the conditions of whole texture paths. Fold what the constants decide right after the
    // translator, before anything else works on the function: every stage after this one (promote, scalarize, cse, ...)
    // pays for each instruction that is still there. Folding a condition removes the arm it rules out, which fixes the
    // phis that join the arms and so the next condition, hence the rounds until neither pass finds anything. Without baked
    // values (the generic conversion) there is little to decide and the rounds would only be cost.
    if (!options_.graphics.functionConstantValues.empty()) {
      if (foldKnownBranches(m_, function)) cleanupFunction(m_, function);
      for (bool again = true; again;) {
        again = simplifyInstructions(m_, function);
        const CleanupStats removed = cleanupFunction(m_, function);
        again |= removed.unreachableBlocks || removed.foldedBranches || removed.mergedBlocks || removed.trivialPhis ||
                 removed.forwardedExtracts || removed.deadPhis || removed.deadInsts;
      }
    }
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
    if (function == main_) timer.lap(0);
    if (function == main_) dump("translate");
#endif
    promoteAllocas(m_, function);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
    if (function == main_) dump("promoteAllocas");
    if (function == main_) timer.lap(1);
#endif
    scalarizeFunction(m_, function);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
    if (function == main_) dump("scalarize");
    if (function == main_) timer.lap(2);
#endif
    // Private memory forwarding only in vertex functions (vertex and tessellation evaluation): in pixel shaders it
    // leaves Apple's compiled code and compile work as they were.
    cseFunction(m_, function, !compute() && model_ != spv::ExecutionModelFragment);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
    if (function == main_) dump("cse");
    if (function == main_) timer.lap(3);
#endif
    simplifyInstructions(m_, function);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
    if (function == main_) dump("simplifyInstructions");
#endif
    cleanupFunction(m_, function);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
    if (function == main_) dump("cleanup");
#endif
    // Thread the Xenos dispatch loop's known jumps (Options::jumpThread), then clean up.
    if (options_.jumpThread && jumpThread(m_, function)) cleanupFunction(m_, function);
    // Bypass empty blocks and if-convert small arms, then let cleanup merge and resolve what that leaves in a line.
    for (int round = 0; round < 8; ++round) {
      bool changed = simplifyCfg(m_, function);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
      if (function == main_) dump("simplifyCfg");
#endif
      changed |= simplifyInstructions(m_, function);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
      if (function == main_) dump("simplifyInstructions");
#endif
      if (!changed) break;
      cleanupFunction(m_, function);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
      if (function == main_) dump("cleanup");
#endif
    }
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
    if (function == main_) timer.lap(4);
#endif
#if !defined(NDEBUG) || defined(SPIRV2AIR_ENABLE_VERIFY)
    if (std::string problem = verifyFunction(function); !problem.empty()) fail("malformed IR after cleanup: " + problem);
    if (std::string problem = verifyDominance(function); !problem.empty()) fail("malformed IR after cleanup: " + problem);
#endif
  };
  for (Function* helper : helpers_) optimize(helper);
  optimize(main_);
  finalizeMetadata();

#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
  dump("final");
#endif
  std::vector<uint8_t> bitcode = writeBitcode(m_);
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
  timer.lap(5);
#endif
  mtlb::Function fn;
  fn.name = "main";
  fn.type = compute()                               ? mtlb::FunctionType::Kernel
            : model_ == spv::ExecutionModelFragment ? mtlb::FunctionType::Fragment
                                                    : mtlb::FunctionType::Vertex;
  if (tese()) fn.tessellation = mtlb::tessellation_tag(patchDomain_ == PatchDomain::Quad, controlPoints_);
  fn.air = airVersion_;
  fn.language = languageVersion();
  fn.constants = fcEntries_.data();
  fn.num_constants = uint32_t(fcEntries_.size());
  fn.attributes = vertexAttributes_.data();
  fn.num_attributes = uint32_t(vertexAttributes_.size());
  fn.bitcode = bitcode.data();
  fn.bitcode_size = bitcode.size();
  std::vector<uint8_t> out(mtlb::library_size(&fn, 1));
  out.resize(mtlb::write(out.data(), target_, &fn, 1));
#ifdef SPIRV2AIR_ENABLE_DIAGNOSTICS
  timer.lap(6);
#endif
  return out;
}

}  // namespace

Result translate(const uint32_t* words, size_t word_count, const Options& options) {
  Result r;
  try {
    auto prepared = detail::prepareSpirv(words, word_count, options);
    if (!prepared.ok()) {
      r.error = std::move(prepared.error);
      return r;
    }
    if (!prepared.words.empty()) {
      words = prepared.words.data();
      word_count = prepared.words.size();
    }
    Translator translator(words, word_count, options, prepared.functionConstants);
    r.metallib = translator.run();
    r.workgroupSize = translator.workgroupSize();
    r.bufferSizeBuffer = translator.bufferSizeBuffer();
    r.functionConstants = translator.takeFunctionConstants();
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

}  // namespace spirv2air

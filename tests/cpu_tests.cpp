// CPU translation and configuration checks over hand-written SPIR-V fixtures.
#include <spirv2air.h>
#include <spirv/unified1/spirv.hpp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int failures;
static void check(bool ok, const std::string& message) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message.c_str()); ++failures; }
}
static std::vector<uint32_t> read(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f || f.tellg() < 20 || f.tellg() % 4) return {};
  std::vector<uint32_t> w(size_t(f.tellg()) / 4);
  f.seekg(0); f.read(reinterpret_cast<char*>(w.data()), w.size() * 4);
  return f ? w : std::vector<uint32_t>{};
}
static spirv2air::Result run(const std::vector<uint32_t>& w, const spirv2air::Options& o = {}) {
  return spirv2air::translate(w.data(), w.size(), o);
}
static void differs(const std::vector<uint32_t>& w, const spirv2air::Options& a,
                    const spirv2air::Options& b, const char* message) {
  auto x = run(w, a), y = run(w, b);
  check(x.ok() && y.ok() && x.metallib != y.metallib, message);
}
static std::string hex(const uint8_t* p, size_t n) {
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    char b[3];
    std::snprintf(b, sizeof b, "%02x", p[i]);
    s += b;
  }
  return s;
}
// Header bytes 4..15 (platform, file version, file type, OS byte, OS version) and the VERS payload (AIR and language
// version) of a one-function library.
static std::string headerOf(const spirv2air::Result& r) { return hex(r.metallib.data() + 4, 12); }
static std::string versOf(const spirv2air::Result& r) {
  for (size_t i = 0x58; i + 14 < r.metallib.size() && i < 0x200; ++i)
    if (!std::memcmp(&r.metallib[i], "VERS", 4)) return hex(&r.metallib[i + 6], 8);
  return "";
}
// Expectations from Apple's toolchain (Metal 3.1 MSL compiled for each deployment target, then `metallib`):
// platform u16, file version 2.x, file type 0, OS byte (macOS 0x81, iOS 0x82, iOS Simulator 0x87), OS version u16 x2.
// VERS holds the AIR version (macOS 2.6/2.7/2.8, iOS 2.7/2.8) and Metal 3.1.
struct HeaderExpectation {
  spirv2air::Platform platform;
  uint16_t major, minor;
  const char* header;
  const char* vers;
};
static const HeaderExpectation kHeaders[] = {
    {spirv2air::Platform::MacOS, 0, 0, "01800200070000810e000000", "0200060003000100"},
    {spirv2air::Platform::MacOS, 15, 0, "01800200080000810f000000", "0200070003000100"},
    {spirv2air::Platform::MacOS, 26, 0, "01800200090000811a000000", "0200080003000100"},
    {spirv2air::Platform::IOS, 17, 0, "010002000700008211000000", "0200060003000100"},
    {spirv2air::Platform::IOS, 18, 0, "010002000800008212000000", "0200070003000100"},
    {spirv2air::Platform::IOS, 26, 0, "01000200090000821a000000", "0200080003000100"},
    {spirv2air::Platform::IOS, 26, 2, "01000200090000821a000200", "0200080003000100"},
    {spirv2air::Platform::IOSSimulator, 0, 0, "010002000800008712000000", "0200070003000100"},
    {spirv2air::Platform::IOSSimulator, 26, 0, "01000200090000871a000000", "0200080003000100"},
};
static void testGroupedHalfRounding(const char* path) {
  auto words = read(path);
  spirv2air::Options options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::DirectFragmentResources;
  const auto rtz = run(words, options);
  check(!rtz.ok() && rtz.error == "OpFConvert rounding mode",
        "reject grouped RTZ on half conversion: " + rtz.error);
  for (size_t p = 5; p < words.size(); p += words[p] >> 16) {
    if ((words[p] & 0xffffu) == spv::OpDecorate && (words[p] >> 16) == 4 &&
        words[p + 2] == spv::DecorationFPRoundingMode && words[p + 3] == spv::FPRoundingModeRTZ) {
      words[p + 3] = spv::FPRoundingModeRTE;
      const auto rte = run(words, options);
      check(rte.ok(), "accept grouped RTE on half conversion: " + rte.error);
      return;
    }
  }
  check(false, "find the RTZ decoration in the grouped half conversion fixture");
}

static void testTexelFetch1DLod(const char* path) {
  auto words = read(path);
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 2}, {0, 3, 0, 0}};
  const auto zeroLod = run(words, options);
  check(zeroLod.ok(), "accept explicit LOD zero for 1D fetch: " + zeroLod.error);

  uint32_t one = 0;
  size_t fetch = 0;
  for (size_t p = 5; p < words.size(); p += words[p] >> 16) {
    const auto op = words[p] & spv::OpCodeMask;
    const auto count = words[p] >> spv::WordCountShift;
    if (op == spv::OpConstant && count == 4 && words[p + 3] == 1) one = words[p + 2];
    // The first fetch in the dimensions fixture is from the 1D texture.
    if (op == spv::OpImageFetch && count == 8 &&
        words[p + 5] == (spv::ImageOperandsLodMask | spv::ImageOperandsConstOffsetMask)) {
      fetch = p;
      break;
    }
  }
  check(fetch && one, "find the 1D fetch and the constant one");
  if (!fetch || !one) return;

  auto implicit = words;
  implicit[fetch] -= 1u << spv::WordCountShift;
  implicit[fetch + 5] = spv::ImageOperandsConstOffsetMask;
  implicit.erase(implicit.begin() + fetch + 6);
  const auto omittedLod = run(implicit, options);
  check(omittedLod.ok() && omittedLod.metallib == zeroLod.metallib,
        "omitted LOD matches explicit zero for 1D fetch: " + omittedLod.error);

  const char* diagnostic = "1D texture fetch requires a constant LOD of zero";
  words[fetch + 6] = one;
  auto nonzero = run(words, options);
  check(!nonzero.ok() && nonzero.error == diagnostic,
        "reject nonzero LOD for 1D fetch: " + nonzero.error);
  words[fetch + 6] = words[fetch + 4];  // Reuse the dynamic scalar coordinate as the LOD.
  auto dynamic = run(words, options);
  check(!dynamic.ok() && dynamic.error == diagnostic,
        "reject dynamic LOD for 1D fetch: " + dynamic.error);
}

static void testStageResources(const char* path) {
  const auto words = read(path);
  for (auto platform : {spirv2air::Platform::MacOS, spirv2air::Platform::IOS}) {
    spirv2air::Options options;
    options.platform = platform;
    options.entryPoint = "fragment_default";
    const auto defaultFragment = run(words, options);
    check(defaultFragment.ok() && !defaultFragment.metallib.empty(),
          "translate the default-bound fragment beside a compute texel buffer and vertex Component: " + defaultFragment.error);

    options.entryPoint = "vertex";
    const auto defaultVertex = run(words, options);
    check(defaultVertex.error == "Component requires direct graphics bindings",
          "reject Component on the selected vertex entry with default bindings: " + defaultVertex.error);

    options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
    options.entryPoint = "compute";
    options.bindings = {{0, 0, 0, 0}, {0, 1, 0}};
    for (bool inlineFunctions : {false, true}) {
      options.inlineFunctions = inlineFunctions;
      const auto compute = run(words, options);
      check(compute.ok(), "translate texel fetch and local copy in compute helpers: " + compute.error);
    }
    options.bindings = {{0, 2, 0, 0}};
    options.entryPoint = "fragment";
    const auto fragment = run(words, options);
    check(fragment.ok(), "translate the fragment input attachment: " + fragment.error);

    options.bindings.clear();
    options.entryPoint = "vertex";
    const auto vertex = run(words, options);
    check(vertex.ok(), "translate signed and unsigned byte attributes: " + vertex.error);
    // VATY payload size, attribute count, then Char, UChar, Char2 and UChar2.
    const uint8_t expected[] = {'V', 'A', 'T', 'Y', 6, 0, 4, 0, 45, 49, 46, 50};
    check(std::search(vertex.metallib.begin(), vertex.metallib.end(), std::begin(expected), std::end(expected)) !=
          vertex.metallib.end(), "byte vertex attribute reflection");
  }

  spirv2air::Options legacyCompute;
  legacyCompute.platform = spirv2air::Platform::IOS;
  legacyCompute.minOsMajor = 13;
  legacyCompute.minOsMinor = 6;
  legacyCompute.entryPoint = "compute";
  legacyCompute.bindings = {{0, 0, 0, 0}, {0, 1, 0}};
  for (bool inlineFunctions : {false, true}) {
    legacyCompute.inlineFunctions = inlineFunctions;
    const auto compute = run(words, legacyCompute);
    check(compute.ok() && !compute.metallib.empty(),
          "translate legacy compute with default options beside a fragment input attachment: " + compute.error);
  }
}

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--stage-resources") == 0) {
    testStageResources(argv[2]);
    return failures ? 1 : 0;
  }
  if (argc == 3 && std::strcmp(argv[1], "--control-point-slots") == 0) {
    const auto words = read(argv[2]);
    spirv2air::Options options;
    options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
    options.bindings = {{0, 0, 6}};
    const auto conflict = run(words, options);
    check(conflict.error.find("shares a Metal buffer slot") != std::string::npos,
          "reject a direct buffer at the default control point slot: " + conflict.error);
    options.graphics.controlPointBuffer = 30;
    const auto separate = run(words, options);
    check(separate.ok(), "accept a separate control point buffer at the last slot: " + separate.error);
    options.graphics.controlPointBuffer = 31;
    const auto outside = run(words, options);
    check(outside.error.find("exceeds Metal buffer slots") != std::string::npos,
          "reject a control point buffer past the last slot: " + outside.error);
    return failures ? 1 : 0;
  }
  if (argc == 3 && std::strcmp(argv[1], "--function-constant-gather") == 0) {
    spirv2air::Options options;
    options.graphicsBindingMode = spirv2air::GraphicsBindingMode::DirectFragmentResources;
    options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 0, 0}};
    options.useMetalFunctionConstants = true;
    const auto result = run(read(argv[2]), options);
    check(result.ok() && result.functionConstants.empty(),
          "gather component SpecId stays baked: " + result.error);
    return failures ? 1 : 0;
  }
  if (argc == 3 && std::strcmp(argv[1], "--texel-fetch-1d-lod") == 0) {
    testTexelFetch1DLod(argv[2]);
    return failures ? 1 : 0;
  }
  if (argc != 36) return 2;
  const spirv2air::Result wrapped{{}, {}, 7};
  check(wrapped.bufferSizeBuffer == 7, "existing aggregate initialization sets the buffer size slot");
  const int intNoFlatIndex = argc - 8;
  testGroupedHalfRounding(argv[argc - 2]);
  {
    const auto words = read(argv[argc - 1]);
    spirv2air::Options options;
    options.bindings = {{0, 0, 0, 0}};
    const auto single = run(words, options);
    check(single.ok(), "translate single-device DeviceIndex: " + single.error);
  }
  auto raw = read(argv[29]);
  check(run(raw).error.find("ambiguous SPIR-V entry point") != std::string::npos,
        "a multi-entry module needs a selector");
  spirv2air::Options selected;
  selected.entryPoint = "main";
  check(!run(raw, selected).ok(), "an entry name shared by two stages is ambiguous");
  selected.executionModel = spirv2air::ExecutionModel::GLCompute;
  selected.bindings = {{1, 2, 0}};
  auto kernel = run(raw, selected);
  check(kernel.ok() && kernel.workgroupSize == std::array<uint32_t, 3>{4, 1, 1},
        "raw compute entry with unused interface input, specialization defaults and LocalSizeId: " + kernel.error);
  selected.inlineFunctions = false;
  const auto retained = run(raw, selected);
  check(retained.ok() && retained.workgroupSize == kernel.workgroupSize &&
        retained.metallib != kernel.metallib, "raw compute entry with an internal helper: " + retained.error);
  const std::string internalName = "spirv_fn_";
  check(std::search(retained.metallib.begin(), retained.metallib.end(), internalName.begin(), internalName.end()) !=
        retained.metallib.end(), "retained helper is present in emitted AIR");
  selected.inlineFunctions = true;
  selected.useMetalFunctionConstants = true;
  const auto nativeWorkgroup = run(raw, selected);
  check(nativeWorkgroup.ok() && nativeWorkgroup.functionConstants.empty() &&
        nativeWorkgroup.workgroupSize == kernel.workgroupSize,
        "function constants used by LocalSizeId remain baked: " + nativeWorkgroup.error);
  selected.useMetalFunctionConstants = false;
  selected.executionModel = spirv2air::ExecutionModel::Fragment;
  selected.bindings.clear();
  auto fragment = run(raw, selected);
  check(fragment.ok() && fragment.metallib != kernel.metallib,
        "select the fragment without bindings for the compute entry: " + fragment.error);
  selected.entryPoint = "missing";
  check(run(raw, selected).error.find("entry point not found") != std::string::npos,
        "reject an unknown entry point");
  auto builtIn = run(read(argv[30]));
  check(builtIn.ok() && builtIn.workgroupSize == std::array<uint32_t, 3>{4, 1, 1},
        "WorkgroupSize default overrides the literal execution mode: " + builtIn.error);
  const auto push = read(argv[31]);
  spirv2air::Options pushOptions;
  pushOptions.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  pushOptions.bindings = {{0, 0, 0}};
  check(run(push, pushOptions).error.find("without Options::pushConstantBuffer") != std::string::npos,
        "push constants need an explicit Metal buffer slot");
  pushOptions.pushConstantBuffer = 0;
  check(run(push, pushOptions).error.find("share a Metal buffer slot") != std::string::npos,
        "push constant and uniform buffer slots must be distinct");
  pushOptions.pushConstantBuffer = 1;
  pushOptions.minOsMajor = 10;
  pushOptions.minOsMinor = 15;
  const auto pushMac = run(push, pushOptions);
  check(pushMac.ok(), "direct fragment push constant for macOS 10.15: " + pushMac.error);
  pushOptions.platform = spirv2air::Platform::IOS;
  pushOptions.minOsMajor = 12;
  pushOptions.minOsMinor = 0;
  const auto pushIOS = run(push, pushOptions);
  check(pushIOS.ok(), "direct fragment push constant for iOS 12.0: " + pushIOS.error);
  auto components = read(argv[32]);
  spirv2air::Options componentOptions;
  componentOptions.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  componentOptions.platform = spirv2air::Platform::IOS;
  componentOptions.minOsMajor = 12;
  const auto packed = run(components, componentOptions);
  check(packed.ok(), "pack disjoint fragment output components, including a gap: " + packed.error);
  bool foundComponent = false;
  for (size_t i = 5; i < components.size(); i += components[i] >> 16) {
    if ((components[i] & 65535u) == 71 && (components[i] >> 16) == 4 && components[i + 2] == 31) {
      components[i + 3] = 1;  // The vec2 at Component 0 already writes component 1.
      foundComponent = true;
      break;
    }
  }
  check(foundComponent && !run(components, componentOptions).ok(), "reject overlapping output components");
  auto descriptorTextures = read(argv[33]);
  spirv2air::Options descriptorOptions;
  descriptorOptions.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  descriptorOptions.bindings = {{0, 0}, {0, 1, 0, 10}, {1, 0}};
  const auto dynamicIndex = run(descriptorTextures, descriptorOptions);
  check(dynamicIndex.ok(), "translate a dynamic texture index with an unused descriptor omitted: " + dynamicIndex.error);
  descriptorOptions.bindings[1].texture = 9;
  const auto overlap = run(descriptorTextures, descriptorOptions);
  check(overlap.error.find("Metal texture") != std::string::npos,
        "reject a separate texture in the declared array slot range: " + overlap.error);
  descriptorOptions.bindings[1].texture = 10;

  uint32_t indexOne = 0;
  std::size_t accessChain = 0, arrayLength = 0;
  for (std::size_t i = 5; i < descriptorTextures.size(); i += descriptorTextures[i] >> 16) {
    const auto opcode = descriptorTextures[i] & 65535u;
    const auto count = descriptorTextures[i] >> 16;
    if (opcode == 50 && count == 4) arrayLength = i + 3;  // OpSpecConstant.
    if (opcode == 43 && count == 4 && descriptorTextures[i + 3] == 1)
      indexOne = descriptorTextures[i + 2];  // OpConstant.
    if (opcode == 65 && count == 5) accessChain = i;  // OpAccessChain.
  }
  check(indexOne && accessChain && arrayLength, "texture array fixture contains its index and length");
  if (indexOne && accessChain && arrayLength) {
    descriptorTextures[accessChain + 4] = indexOne;
    const auto staticIndex = run(descriptorTextures, descriptorOptions);
    check(staticIndex.ok(), "translate a constant index within the declared array: " + staticIndex.error);
    descriptorTextures[arrayLength] = 1;
    const auto tooSmall = run(descriptorTextures, descriptorOptions);
    check(!tooSmall.ok(), "reject a constant index outside the declared array");
  }

  std::vector<std::vector<uint32_t>> fixtures;
  for (int i = 1; i < intNoFlatIndex; ++i) {
    auto w = read(argv[i]); check(!w.empty(), "read fixture");
    fixtures.push_back(w);
    spirv2air::Options o;
    if (i <= 6) {
      o.bindings = {{0,0,0,0}, {0,1,1,0}, {0,2,2,0}, {1,0,0,0}, {1,1,0,1}, {1,2,0,2}};
      o.pushConstantBuffer = 3;
    }
    auto result = run(w, o);
    check(result.ok(), std::string(argv[i]) + ": " + result.error);
    check(result.metallib.size() > 88 && !std::memcmp(result.metallib.data(), "MTLB", 4), "container header");
    check(result.metallib == run(w, o).metallib, "deterministic translation");
    if (i > 6) check(run(w).metallib == result.metallib, "explicit defaults equal implicit defaults");
  }
  const auto& texture2d = fixtures[13];
  spirv2air::Options direct;
  direct.graphicsBindingMode = spirv2air::GraphicsBindingMode::DirectFragmentResources;
  direct.bindings = {{1, 0, 3}, {3, 0, 0, 2}, {3, 1, 0, 0, 1}};
  auto otherSampler = direct;
  otherSampler.bindings.back().sampler = 5;
  differs(texture2d, direct, otherSampler, "direct sampler slot changes the emitted metallib");
  direct.bindings.back().sampler = 16;
  check(run(texture2d, direct).error.find("sampler binding exceeds Metal sampler slots") != std::string::npos,
        "reject an out-of-range direct sampler slot");

  check(run(fixtures[25]).metallib == run(fixtures[11]).metallib,
        "strict None decorations preserve the NoContraction module bytes");
  // Valid permissions keep the decorated operations strict. Invalid masks are rejected.
  const auto strictBytes = run(fixtures[25]).metallib;
  for (uint32_t mask : {1u, 2u, 4u, 8u, 16u, 0x10000u, 0x20000u, 0x70000u, 0x40000u, 0x80000000u}) {
    auto relaxed = fixtures[25];
    bool changed = false;
    for (size_t p = 5; p < relaxed.size(); p += relaxed[p] >> 16) {
      if ((relaxed[p] & 65535u) == 71 && (relaxed[p] >> 16) == 4 && relaxed[p + 2] == 40) {
        relaxed[p + 3] = mask;
        changed = true;
      }
    }
    auto result = run(relaxed);
    if (mask == 0x40000u || mask == 0x80000000u)
      check(changed && !result.ok() && result.error.find("FPFastMathMode") != std::string::npos,
            "reject invalid fast math mask " + std::to_string(mask));
    else
      check(changed && result.ok() && result.metallib == strictBytes,
            "translate with strict operations for fast math mask " + std::to_string(mask));
  }
  auto noFlat = run(read(argv[intNoFlatIndex]));
  check(!noFlat.ok() && noFlat.error.find("without Flat") != std::string::npos,
        "reject integer fragment input without Flat");
  check(!run({}).ok(), "reject empty input");
  check(!run({0,0,0,0,0}).ok(), "reject invalid magic");
  auto bad = fixtures[0];
  bad.push_back(0); check(!run(bad).ok(), "reject zero-length instruction");
  bad = fixtures[0];
  bad.insert(bad.begin()+5, {uint32_t((2u << 16) | 17u), 11u}); // Capability Int64.
  check(run(bad).error.find("capability") != std::string::npos, "reject unsupported capability");
  check(!run(fixtures[0]).ok(), "require compute binding map");
  spirv2air::Options a, b;
  a.bindings = {{0,0,0,0}}; b = a; b.bindings[0].buffer = 4;
  differs(fixtures[0], a, b, "compute buffer relocation");
  a.bindings = {{0,0,0,0},{0,1,1,0}}; b = a; b.jumpThread = false;
  differs(fixtures[5], a, b, "dispatch threading changes output");
  a = {}; b = a; b.graphics.controlPointBuffer = 9;
  differs(fixtures[6], a, b, "control point buffer relocation");
  b.graphics.controlPointBuffer = -1; check(!run(fixtures[6], b).ok(), "disable control points");
  b = a; b.graphics.occlusionCounterBuffer = 9;
  differs(fixtures[9], a, b, "occlusion counter relocation");
  b.graphics.occlusionCounterBuffer = -1; check(!run(fixtures[9], b).ok(), "disable occlusion counter");
  b = a; b.graphics.argumentBuffer = 8;
  differs(fixtures[8], a, b, "argument buffer relocation");
  b = a; b.graphics.constantBaseOffset = 80;
  differs(fixtures[8], a, b, "constant pointer relocation");
  b = a; b.vertexIndexRelativeToBase = false;
  differs(fixtures[8], a, b, "native Metal vertex index");
  b = a; b.positionInfToNan = false;
  differs(fixtures[8], a, b, "unmodified vertex position");
  // Move the counter's SPIR-V descriptor set/binding together with its configured mapping. Metal bytes stay identical.
  auto moved = fixtures[9];
  // OpDecorate = 71; DescriptorSet = 34; Binding = 33. Identify the counter by its original binding 1.
  uint32_t counter = 0;
  for (size_t p=5; p<moved.size(); p+=moved[p]>>16)
    if ((moved[p]&65535u)==71 && moved[p+2]==33 && moved[p+3]==1) counter=moved[p+1];
  for (size_t p=5; p<moved.size(); p+=moved[p]>>16)
    if ((moved[p]&65535u)==71 && moved[p+1]==counter) {
      if (moved[p+2]==34) moved[p+3]=5;
      if (moved[p+2]==33) moved[p+3]=3;
    }
  b = a; b.graphics.occlusionCounterSet=5; b.graphics.occlusionCounterBinding=3;
  auto remapped = run(moved,b), original = run(fixtures[9]);
  check(counter && remapped.ok() && remapped.metallib==original.metallib, "descriptor remapping preserves Metal bytes");
  // The header, file version and VERS follow the deployment target for every stage. Fixtures: compute, post-tessellation
  // vertex, vertex, fragment.
  {
    const size_t stages[] = {0, 6, 8, 9};
    for (size_t index : stages) {
      spirv2air::Options base;
      if (index == 0) base.bindings = {{0, 0, 0, 0}};
      auto reference = run(fixtures[index], base);
      check(reference.ok() && headerOf(reference) == kHeaders[0].header && versOf(reference) == kHeaders[0].vers,
            "default target is macOS 14");
      for (const auto& e : kHeaders) {
        spirv2air::Options o = base;
        o.platform = e.platform;
        o.minOsMajor = e.major;
        o.minOsMinor = e.minor;
        auto r = run(fixtures[index], o);
        std::string what = "fixture " + std::to_string(index) + " platform " + std::to_string(int(e.platform)) +
                           " os " + std::to_string(e.major) + "." + std::to_string(e.minor);
        check(r.ok(), what + ": " + r.error);
        if (!r.ok()) continue;
        check(headerOf(r) == e.header, what + ": header " + headerOf(r));
        check(versOf(r) == e.vers, what + ": VERS " + versOf(r));
        check(run(fixtures[index], o).metallib == r.metallib, what + ": deterministic");
      }
      spirv2air::Options mac14 = base;
      mac14.minOsMajor = 14;
      check(run(fixtures[index], mac14).metallib == reference.metallib, "explicit macOS 14.0 equals the default");
      if (index == 0) {
        spirv2air::Options ios = base;
        ios.platform = spirv2air::Platform::IOS;
        auto iosResult = run(fixtures[index], ios);
        ios.minOsMajor = 18;
        check(iosResult.ok() && run(fixtures[index], ios).metallib == iosResult.metallib,
              "explicit iOS 18.0 equals the default");
        ios.minOsMajor = 12;
        auto minimum = run(fixtures[index], ios);
        check(minimum.ok() && headerOf(minimum) == "010002000300000000000000" &&
              versOf(minimum) == "0200010002000100", "iOS 12.0 uses AIR 2.1");
        ios.minOsMajor = 11;
        check(minimum.ok() && run(fixtures[index], ios).metallib == minimum.metallib,
              "older iOS targets are raised to iOS 12.0");
      }
    }
  }
  std::printf("cpu_tests: %d failures\n", failures);
  return failures ? 1 : 0;
}

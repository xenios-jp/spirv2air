// GLCompute GPU checks: invocation IDs, buffers, barriers, integer/float corner cases, PackHalf2x16, NoContraction
// products, normalized packing, relaxed atomics and image fetch/query operations. Inputs are our own SPIR-V assembly
// fixtures.
// usage: compute_gpu ids.spv shared.spv atomics.spv fetch.spv bits.spv ieee.spv pack.spv strictmul.spv integer.spv
//                    float_math.spv packing.spv atomic_extra.spv
#import <Metal/Metal.h>

#include <spirv2air.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* test, const char* what, unsigned index, unsigned got, unsigned want) {
  if (ok) return;
  if (++failures <= 20) fprintf(stderr, "FAIL %s %s [%u]: 0x%08x, expected 0x%08x\n", test, what, index, got, want);
}

std::vector<uint32_t> readWords(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  std::vector<uint32_t> words(f ? size_t(f.tellg()) / 4 : 0);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(words.data()), std::streamsize(words.size() * 4));
  return words;
}

struct Context {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  uint16_t minOsMajor = 0, minOsMinor = 0;
};

id<MTLComputePipelineState> makePipeline(const Context& c, const char* test, const char* path,
                                         spirv2air::Options options, NSUInteger localThreads,
                                         int* bufferSizeSlot = nullptr) {
  options.minOsMajor = c.minOsMajor;
  options.minOsMinor = c.minOsMinor;
  std::vector<uint32_t> words = readWords(path);
  auto r = spirv2air::translate(words.data(), words.size(), options);
  if (!r.ok()) return fprintf(stderr, "%s: translate failed: %s\n", test, r.error.c_str()), nil;
  if (bufferSizeSlot) *bufferSizeSlot = r.bufferSizeBuffer;
  NSError* error = nil;
  dispatch_data_t data = dispatch_data_create(r.metallib.data(), r.metallib.size(), nullptr, nullptr);
  id<MTLLibrary> library = [c.device newLibraryWithData:data error:&error];
  if (!library) return fprintf(stderr, "%s: newLibraryWithData: %s\n", test, error.description.UTF8String), nil;
  id<MTLFunction> function = [library newFunctionWithName:@"main"];
  if (!function || function.functionType != MTLFunctionTypeKernel)
    return fprintf(stderr, "%s: no kernel main\n", test), nil;
  id<MTLComputePipelineState> pipeline = [c.device newComputePipelineStateWithFunction:function error:&error];
  if (!pipeline) return fprintf(stderr, "%s: pipeline: %s\n", test, error.description.UTF8String), nil;
  if (pipeline.maxTotalThreadsPerThreadgroup < localThreads)
    return fprintf(stderr, "%s: max %lu threads per group, need %lu\n", test,
                   (unsigned long)pipeline.maxTotalThreadsPerThreadgroup, (unsigned long)localThreads),
           nil;
  return pipeline;
}

id<MTLBuffer> makeBuffer(const Context& c, const void* bytes, size_t length) {
  return [c.device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared];
}

bool wait(id<MTLCommandBuffer> cb, const char* test) {
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted)
    return fprintf(stderr, "%s: command buffer failed: %s\n", test, cb.error.description.UTF8String), false;
  return true;
}

bool testIds(const Context& c, const char* path) {
  const char* test = "ids";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 32);
  if (!pso) return false;
  const unsigned gx = 3, gy = 2, width = gx * 8, height = gy * 4, count = width * height * 2 * 4;
  std::vector<uint32_t> zeros(count, 0xFFFFFFFFu);
  id<MTLBuffer> out = makeBuffer(c, zeros.data(), count * 4);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:out offset:0 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* v = static_cast<const uint32_t*>(out.contents);
  for (unsigned y = 0; y < height; ++y)
    for (unsigned x = 0; x < width; ++x) {
      unsigned i = y * width + x, lx = x % 8, ly = y % 4;
      const uint32_t want[8] = {x, y, lx, ly, ly * 8 + lx, x / 8, y / 4, 100 * gx + gy};
      for (unsigned k = 0; k < 8; ++k) check(v[i * 8 + k] == want[k], test, "id", i * 8 + k, v[i * 8 + k], want[k]);
    }
  return true;
}

bool testTables(const Context& c, const char* path) {
  const char* test = "tables";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 64);
  if (!pso) return false;
  const unsigned n = 4 * 64;
  std::vector<uint32_t> init(n, 0xFFFFFFFFu);
  id<MTLBuffer> out = makeBuffer(c, init.data(), n * 4);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:out offset:0 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t table[8] = {11, 13, 17, 19, 23, 29, 31, 37}, prv[4] = {1, 3, 5, 7}, scratch[4] = {5, 6, 7, 8};
  const uint32_t* v = static_cast<const uint32_t*>(out.contents);
  for (unsigned g = 0; g < n; ++g) {
    uint32_t want = table[g % 8] + 100 * prv[(g / 8) % 4] + 10000 * scratch[(g + 1) % 4];
    check(v[g] == want, test, "lookup", g, v[g], want);
  }
  return true;
}

bool testLanes(const Context& c, const char* path) {
  const char* test = "lanes";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 64);
  if (!pso) return false;
  const unsigned n = 4 * 64;
  std::vector<uint32_t> init(n, 0xFFFFFFFFu);
  id<MTLBuffer> out = makeBuffer(c, init.data(), n * 4);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:out offset:0 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* v = static_cast<const uint32_t*>(out.contents);
  for (unsigned g = 0; g < n; ++g) {
    uint32_t a = g & 7, want = a + 10 * (a + 1) + 300 + 50000;
    check(v[g] == want, test, "lanes", g, v[g], want);
  }
  return true;
}

bool testShared(const Context& c, const char* path) {
  const char* test = "shared";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}, {0, 2, 2, 0}};
  options.pushConstantBuffer = 3;
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 64);
  if (!pso) return false;
  const unsigned groups = 5, n = groups * 64;
  std::vector<uint32_t> in(n), outInit(n, 0), sumsInit(groups, 0);
  for (unsigned i = 0; i < n; ++i) in[i] = i * 7 + 3;
  id<MTLBuffer> bin = makeBuffer(c, in.data(), n * 4), bout = makeBuffer(c, outInit.data(), n * 4),
                bsums = makeBuffer(c, sumsInit.data(), groups * 4);
  const uint32_t add = 1000;
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:bin offset:0 atIndex:0];
  [e setBuffer:bout offset:0 atIndex:1];
  [e setBuffer:bsums offset:0 atIndex:2];
  [e setBytes:&add length:sizeof(add) atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* out = static_cast<const uint32_t*>(bout.contents);
  const uint32_t* sums = static_cast<const uint32_t*>(bsums.contents);
  for (unsigned g = 0; g < groups; ++g) {
    uint32_t sum = 0;
    for (unsigned l = 0; l < 64; ++l) {
      uint32_t want = in[g * 64 + 63 - l] + add;
      check(out[g * 64 + l] == want, test, "reversed", g * 64 + l, out[g * 64 + l], want);
      sum += in[g * 64 + l];
    }
    check(sums[g] == sum, test, "sum", g, sums[g], sum);
  }
  return true;
}

bool testAtomics(const Context& c, const char* path) {
  const char* test = "atomics";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 32);
  if (!pso) return false;
  const unsigned groups = 3;
  uint32_t counters[9] = {0, 0, 0, 0, 0, 0xFFFFFFFFu, 0, 0, 0};
  uint32_t outInit[groups] = {};
  id<MTLBuffer> bc = makeBuffer(c, counters, sizeof(counters)), bout = makeBuffer(c, outInit, sizeof(outInit));
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:bc offset:0 atIndex:0];
  [e setBuffer:bout offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* v = static_cast<const uint32_t*>(bc.contents);
  const uint32_t want[9] = {24, 24, 24, 24, 31, 0, 0xFFFFFFFFu, 32, uint32_t(-int(groups * 32))};
  for (unsigned i = 0; i < 9; ++i) check(v[i] == want[i], test, "counter", i, v[i], want[i]);
  const uint32_t* o = static_cast<const uint32_t*>(bout.contents);
  for (unsigned g = 0; g < groups; ++g) check(o[g] == 32, test, "shared counter", g, o[g], 32);
  return true;
}

bool testBits(const Context& c, const char* path) {
  const char* test = "bits";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 64);
  if (!pso) return false;
  const unsigned n = 64;
  std::vector<uint32_t> in(n);
  const uint32_t edge[] = {0,           1,           2,           3,           0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu,
                           0xFFFFFFFEu, 0x80000001u, 0x00010000u, 0xC0000000u, 0x40000000u, 0xFFFF0000u, 0x0000FFFFu};
  for (unsigned i = 0; i < n; ++i) in[i] = i < sizeof(edge) / 4 ? edge[i] : (0x9E3779B9u * (i + 1)) >> (i % 29);
  std::vector<uint32_t> outInit(n * 4, 0xDEADBEEFu);
  id<MTLBuffer> bin = makeBuffer(c, in.data(), n * 4), bout = makeBuffer(c, outInit.data(), n * 16);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:bin offset:0 atIndex:0];
  [e setBuffer:bout offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* o = static_cast<const uint32_t*>(bout.contents);
  auto umsb = [](uint32_t v) { return v ? uint32_t(31 - __builtin_clz(v)) : 0xFFFFFFFFu; };
  for (unsigned i = 0; i < n; ++i) {
    uint32_t x = in[i], s = uint32_t(int32_t(x) < 0 ? ~x : x);
    check(o[4 * i] == umsb(x), test, "FindUMsb", i, o[4 * i], umsb(x));
    check(o[4 * i + 1] == umsb(s), test, "FindSMsb", i, o[4 * i + 1], umsb(s));
    uint32_t lsb = x ? uint32_t(__builtin_ctz(x)) : 0xFFFFFFFFu;
    check(o[4 * i + 2] == lsb, test, "FindILsb", i, o[4 * i + 2], lsb);
    check(o[4 * i + 3] == umsb(x >> 1), test, "FindUMsb vector", i, o[4 * i + 3], umsb(x >> 1));
  }
  return true;
}

// Check both packing policies against the host IEEE conversion. The RTZ model
// starts with the host's nearest-even half and steps down only if it overshot.
// Exercise every finite half interval on both signs, its midpoint neighbors,
// and independent full-width float patterns.
bool testPack(const Context& c, const char* path, spirv2air::HalfPackingRounding rounding) {
  bool rtz = rounding == spirv2air::HalfPackingRounding::TowardZero;
  const char* test = rtz ? "pack-rtz" : "pack-rne";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}};
  options.halfPackingRounding = rounding;
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 64);
  if (!pso) return false;
  const float inf = __builtin_inff(), nan = __builtin_nanf("");
  std::vector<float> in = {0, -0.0f, 65504, 65519.996f, 65520, -65520, 70000, 131008, -131008,
                          inf, -inf, nan, 3.0e-8f, -3.0e-8f, 1e-10f, -1e-10f, 1e30f, -1e30f};
  auto fromHalf = [](uint16_t bits) { _Float16 h; memcpy(&h, &bits, 2); return float(h); };
  for (uint32_t sign : {0u, 0x8000u}) {
    for (uint32_t magnitude = 0; magnitude < 0x7BFFu; ++magnitude) {
      float low = fromHalf(uint16_t(sign | magnitude));
      float high = fromHalf(uint16_t(sign | (magnitude + 1)));
      float midpoint = (low + high) * 0.5f;
      in.insert(in.end(), {low, std::nextafter(midpoint, low), midpoint, std::nextafter(midpoint, high)});
    }
  }
  uint32_t random = 1;
  for (unsigned i = 0; i < (1u << 18); ++i) {
    random = random * 1664525u + 1013904223u;
    float value; memcpy(&value, &random, 4); in.push_back(value);
  }
  while (in.size() % 128) in.push_back(0);
  const unsigned n = unsigned(in.size() / 2);
  std::vector<uint32_t> outInit(n, 0xDEADBEEFu);
  id<MTLBuffer> bin = makeBuffer(c, in.data(), in.size() * 4), bout = makeBuffer(c, outInit.data(), n * 4);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:bin offset:0 atIndex:0];
  [e setBuffer:bout offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(n / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* o = static_cast<const uint32_t*>(bout.contents);
  auto half = [&](float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t pattern; memcpy(&pattern, &h, 2);
    if (rtz && std::isfinite(f) && std::fabs(float(h)) > std::fabs(f)) --pattern;
    return uint32_t(pattern);
  };
  auto isNan = [](uint32_t h) { return (h & 0x7C00) == 0x7C00 && (h & 0x3FF) != 0; };
  for (unsigned g = 0; g < n; ++g) {
    for (unsigned lane = 0; lane < 2; ++lane) {
      uint32_t want = half(in[2 * g + lane]), got = (o[g] >> (16 * lane)) & 0xFFFF;
      check(got == want || (isNan(got) && isNan(want)), test, lane ? "high half" : "low half", g, got, want);
    }
  }
  printf("%s: %zu conversions checked\n", test, in.size());
  return true;
}

// A NoContraction OpFMul in a compute shader: the correctly rounded product with a -0 result turned into +0 (the
// fma(x, y, +0) form of a precise product), compared bit for bit with the CPU's fmaf(x, y, 0). Inputs have full-width
// mantissas so a fused or double-rounded product would differ, and avoid subnormal results (compute modules flush
// them).
bool testStrictMul(const Context& c, const char* path, bool explicitNone = false) {
  const char* test = explicitNone ? "strictmul-none" : "strictmul";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 64);
  if (!pso) return false;
  const float inf = __builtin_inff(), nan = __builtin_nanf("");
  const unsigned n = 64;
  std::vector<float> in(2 * n);
  const float special[][2] = {{-0.0f, 1.0f}, {1.0f, -0.0f},  {-1.5f, 0.0f},     {-0.0f, -0.0f},
                              {0.0f, 0.0f},  {inf, 2.0f},    {inf, -2.0f},      {inf, 0.0f},
                              {nan, 1.0f},   {1e20f, 1e20f}, {1e-20f, -1e-10f}, {3.0f, 5.0f}};
  for (unsigned g = 0; g < n; ++g) {
    if (g < sizeof(special) / sizeof(special[0])) {
      in[2 * g] = special[g][0];
      in[2 * g + 1] = special[g][1];
    } else {
      uint32_t a = 0x3F800001u + g * 0x2491u, b = 0x3F7FFFFFu - g * 0x1357u;  // 1 + k ulp, with full mantissas
      memcpy(&in[2 * g], &a, 4);
      memcpy(&in[2 * g + 1], &b, 4);
      if (g & 1) in[2 * g] = -in[2 * g];
    }
  }
  std::vector<uint32_t> outInit(n, 0xDEADBEEFu);
  id<MTLBuffer> bin = makeBuffer(c, in.data(), in.size() * 4), bout = makeBuffer(c, outInit.data(), n * 4);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:bin offset:0 atIndex:0];
  [e setBuffer:bout offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* o = static_cast<const uint32_t*>(bout.contents);
  for (unsigned g = 0; g < n; ++g) {
    volatile float left = in[2 * g], right = in[2 * g + 1];
    float want = explicitNone ? left * right : __builtin_fmaf(left, right, 0.0f), got;
    memcpy(&got, &o[g], 4);
    uint32_t wantBits;
    memcpy(&wantBits, &want, 4);
    check(o[g] == wantBits || (got != got && want != want), test, "NoContraction product", g, o[g], wantBits);
  }
  return true;
}

uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

// IEEE and wrapping-integer SPIR-V semantics (tests/data/compute/ieee.spvasm).
bool testIeee(const Context& c, const char* path) {
  const char* test = "ieee";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 64);
  if (!pso) return false;
  const unsigned n = 64;
  auto f = [](uint32_t u) {
    float v;
    memcpy(&v, &u, 4);
    return v;
  };
  const uint32_t xs[] = {0xAF47E430u, 0x80800001u, 0x7FC00000u, 0x3F800000u, 0x7FC00000u, 0x00000000u,
                         0x80000000u, 0x3F800000u, 0x40000000u, 0xBF000000u, 0xFF800000u, 0x7F800000u,
                         0x3E800000u, 0xB3800000u, 0x80000000u, 0xC0000000u};
  const uint32_t ys[] = {0x3F800000u, 0x3F800000u, 0x3F800000u, 0x7FC00000u, 0x7FC00000u, 0x80000000u,
                         0x00000000u, 0x3F800000u, 0x3F800000u, 0xBF000000u, 0x7F800000u, 0x7F800000u,
                         0x80000000u, 0x00000000u, 0x80000000u, 0xC0000000u};
  const uint32_t ps[] = {0x80000000u, 1,           2,           3, 0xFFFFFFFFu, 0x7FFFFFFFu,
                         0x12345678u, 0xC0B0A0F1u, 0x80000001u, 0, 0xE0000000u, 5};
  std::vector<uint32_t> in(n * 4);
  for (unsigned i = 0; i < n; ++i) {
    in[4 * i] = xs[i % 16];
    in[4 * i + 1] = ys[(i + i / 16) % 16];
    in[4 * i + 2] = ps[i % 12];
    in[4 * i + 3] = i * 7;
  }
  std::vector<uint32_t> outInit(n * 8, 0xDEADBEEFu);
  id<MTLBuffer> bin = makeBuffer(c, in.data(), n * 16), bout = makeBuffer(c, outInit.data(), n * 32);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:bin offset:0 atIndex:0];
  [e setBuffer:bout offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* o = static_cast<const uint32_t*>(bout.contents);
  for (unsigned i = 0; i < n; ++i) {
    float x = f(in[4 * i]), y = f(in[4 * i + 1]);
    uint32_t p = in[4 * i + 2];
    bool nan = x != x || y != y;
    float fr = x - floorf(x);
    uint32_t wantFract = bits(fr);
    bool fractOk =
        o[8 * i] == wantFract || (fr != fr && (o[8 * i] & 0x7F800000u) == 0x7F800000u && (o[8 * i] & 0x7FFFFFu));
    check(fractOk, test, "Fract (x - floor(x))", i, o[8 * i], wantFract);
    check(o[8 * i + 1] == (!nan && x != y), test, "FOrdNotEqual", i, o[8 * i + 1], !nan && x != y);
    check(o[8 * i + 2] == (nan || x == y), test, "FUnordEqual", i, o[8 * i + 2], nan || x == y);
    uint32_t wantMul = 0u - (0x80000000u * p);
    check(o[8 * i + 3] == wantMul, test, "-(INT_MIN * p) wraps", i, o[8 * i + 3], wantMul);
    bool wantGt = int32_t(uint32_t(-1065166664) - p) > 8388608;
    check(o[8 * i + 4] == wantGt, test, "ISub wraps", i, o[8 * i + 4], wantGt);
    check(o[8 * i + 5] == 0, test, "BitFieldSExtract Count 0", i, o[8 * i + 5], 0);
    // FMin/FMax of +0 and -0 are left open (the spec's ordering does not distinguish them), as are NaN operands.
    if (!nan && !(x == 0 && y == 0)) {
      uint32_t wantMin = bits(y < x ? y : x), wantMax = bits(y > x ? y : x);
      check(o[8 * i + 6] == wantMin, test, "FMin (y < x ? y : x)", i, o[8 * i + 6], wantMin);
      check(o[8 * i + 7] == wantMax, test, "FMax (y > x ? y : x)", i, o[8 * i + 7], wantMax);
    }
  }
  return true;
}

float fromBits(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

uint16_t halfBits(float f) {
  _Float16 h = (_Float16)f;
  uint16_t u;
  memcpy(&u, &h, 2);
  return u;
}

float halfFloat(uint16_t u) {
  _Float16 h;
  memcpy(&h, &u, 2);
  return float(h);
}

bool testCoverage(const Context& c, const char* path, unsigned family) {
  const char* test = family == 0 ? "integer" : family == 1 ? "float_math" : "packing";
  const unsigned n = 64, stride = family == 0 ? 49 : family == 1 ? 36 : 31;
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, n);
  if (!pso) return false;
  const uint32_t integers[][4] = {{0, 0, 0, 0},
                                  {0x80000000, 0xFFFFFFFF, 0, 1},
                                  {0xFFFFFFFF, 0x80000000, 0xFFFFFFFF, 2},
                                  {7, uint32_t(-3), 3, 0xFFFFFFFF},
                                  {uint32_t(-7), 3, uint32_t(-3), 1},
                                  {0x7FFFFFFF, 1, 32, 32},
                                  {0xFFFFFFFF, 33, 63, 0}};
  const float floats[][4] = {{7.5f, -2.0f, 0.25f, -0.5f},
                             {-7.5f, 2.0f, -0.25f, 0.5f},
                             {0.0f, -0.0f, 0.0f, 1.0f},
                             {1.0f, 1.0f, -1.0f, 1.0f},
                             {INFINITY, -INFINITY, 1.0f, 0.0f},
                             {NAN, 0.0f, -1.0f, 0.0f},
                             {0x1p-149f, -0x1p-126f, 0x1p-24f, 0.0f},
                             {65520.0f, -65520.0f, 2.0f, 1.0f},
                             {1.000244140625f, 1.00048828125f, -1.0f, 0.0f}};
  const float packs[][4] = {{-1, 0, 1, 0.5f},
                            {-2, 2, -0.5f, 0.25f},
                            {-0.0f, 0.0f, 0.125f, 0.875f},
                            {0.1f, -0.1f, 0.3f, -0.3f},
                            {0x1p-24f, -0x1p-24f, 0x1p-149f, -0x1p-149f},
                            {65504, -65504, INFINITY, -INFINITY},
                            {NAN, INFINITY, -INFINITY, -0.0f}};
  std::vector<uint32_t> input(n * 4), initial(n * stride, 0xDEADBEEF);
  for (unsigned i = 0; i < n; ++i)
    for (unsigned k = 0; k < 4; ++k) {
      if (family == 0)
        input[i * 4 + k] = i < 7 ? integers[i][k] : (0x9E3779B9u * (i + k + 1));
      else
        input[i * 4 + k] = bits(family == 1 ? floats[i % 9][k] : packs[i % 7][k]);
    }
  id<MTLBuffer> bin = makeBuffer(c, input.data(), input.size() * 4);
  id<MTLBuffer> bout = makeBuffer(c, initial.data(), initial.size() * 4);
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:bin offset:0 atIndex:0];
  [e setBuffer:bout offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* output = static_cast<const uint32_t*>(bout.contents);
  for (unsigned row = 0; row < n; ++row) {
    const uint32_t* u = input.data() + row * 4;
    unsigned col = 0;
    auto integer = [&](uint32_t want) {
      uint32_t got = output[row * stride + col++];
      check(got == want, test, "integer", row * stride + col - 1, got, want);
    };
    auto equivalent = [](uint32_t got, float want, bool approximate) {
      float g = fromBits(got);
      if (std::isnan(want)) return std::isnan(g);
      if (got == bits(want)) return true;
      return approximate && std::isfinite(want) && std::isfinite(g) &&
             std::fabs(g - want) <= 4e-6f * std::max(std::fabs(want), 0x1p-126f);
    };
    auto floating = [&](float want, bool approximate = false) {
      uint32_t got = output[row * stride + col++];
      check(equivalent(got, want, approximate), test, "float", row * stride + col - 1, got, bits(want));
    };
    auto floatingEither = [&](float want, float flushed, bool approximate = false) {
      // AIR advertises denorms_disable; the Shader profile does not request DenormPreserve.
      if (equivalent(output[row * stride + col], flushed, approximate))
        ++col;
      else
        floating(want, approximate);
    };
    auto ftz = [](float v) { return std::fabs(v) < 0x1p-126f ? std::copysign(0.0f, v) : v; };
    if (family == 0) {
      for (unsigned op = 0; op < 5; ++op)
        for (unsigned k = 0; k < 2; ++k) {
          int64_t a = int32_t(u[k]), b = int32_t(u[k + 1]);
          int64_t r = b ? a % b : a;
          if (op == 0) integer(b ? uint32_t(a / b) : 0xFFFFFFFFu);
          if (op == 1) integer(uint32_t(r));
          if (op == 2) integer(uint32_t(r && ((r < 0) != (b < 0)) ? r + b : r));
          if (op == 3) integer(u[k + 1] ? u[k] / u[k + 1] : 0xFFFFFFFFu);
          if (op == 4) integer(u[k + 1] ? u[k] % u[k + 1] : u[k]);
        }
      for (unsigned op = 0; op < 4; ++op)
        for (unsigned hi = 0; hi < 2; ++hi)
          for (unsigned k = 0; k < 2; ++k) {
            uint64_t a = u[k], b = u[k + 1], v;
            if (op == 0)
              v = a + b;
            else if (op == 1)
              v = hi ? uint64_t(a < b) << 32 : a - b;
            else if (op == 2)
              v = a * b;
            else
              v = uint64_t(int64_t(int32_t(a)) * int64_t(int32_t(b)));
            integer(uint32_t(hi ? v >> 32 : v));
          }
      for (unsigned k = 0; k < 2; ++k) {
        uint32_t reverse = 0;
        for (unsigned bit = 0; bit < 32; ++bit) reverse |= ((u[k] >> bit) & 1u) << (31 - bit);
        integer(reverse);
      }
      for (unsigned k = 0; k < 2; ++k) integer(__builtin_popcount(u[k]));
      integer(u[3] < 2 ? u[u[3]] : 0);
      for (unsigned k = 0; k < 2; ++k) integer(u[3] == k ? u[2] : u[k]);
      for (unsigned k = 0; k < 2; ++k) integer(int32_t(u[k]) < int32_t(u[k + 1]) ? u[k] : u[k + 1]);
      for (unsigned k = 0; k < 2; ++k) integer(int32_t(u[k]) < 0 ? 0u - u[k] : u[k]);
      for (unsigned k = 0; k < 2; ++k) integer(int32_t(u[k]) < 0 ? 0xFFFFFFFFu : uint32_t(u[k] != 0));
      for (unsigned k = 0; k < 2; ++k) integer(std::min(std::max(u[k], u[k + 1]), u[k + 2]));
      for (unsigned op = 0; op < 3; ++op)
        for (unsigned k = 0; k < 2; ++k) {
          unsigned shift = u[k + 1] & 31;
          integer(op == 0 ? u[k] << shift : op == 1 ? u[k] >> shift : uint32_t(int32_t(u[k]) >> shift));
        }
      integer(u[0]);
      integer(u[1]);
    } else if (family == 1) {
      float f[4];
      for (unsigned k = 0; k < 4; ++k) f[k] = fromBits(u[k]);
      for (unsigned k = 0; k < 2; ++k)
        floatingEither(std::fmod(f[k], f[k + 1]), ftz(std::fmod(ftz(f[k]), ftz(f[k + 1]))));
      for (unsigned k = 0; k < 2; ++k) {
        volatile float product = f[k + 1] * std::floor(f[k] / f[k + 1]);
        float a = ftz(f[k]), b = ftz(f[k + 1]);
        volatile float flushedProduct = ftz(b * std::floor(ftz(a / b)));
        floatingEither(f[k] - product, ftz(a - flushedProduct));
      }
      for (unsigned k = 0; k < 2; ++k) floating(f[k] < 0 ? -1 : f[k] > 0 ? 1 : 0);
      for (unsigned k = 0; k < 2; ++k) floating(std::exp(f[k]), true);
      for (unsigned k = 0; k < 2; ++k) floatingEither(std::log(f[k]), std::log(ftz(f[k])), true);
      for (unsigned k = 0; k < 2; ++k) {
        // Pow leaves negative bases, 0^nonpositive and NaN operands undefined in GLSL.std.450.
        if (f[k] < 0 || (f[k] == 0 && f[k + 1] <= 0) || std::isnan(f[k]) || std::isnan(f[k + 1]) ||
            std::fpclassify(f[k]) == FP_SUBNORMAL || std::fpclassify(f[k + 1]) == FP_SUBNORMAL)
          ++col;
        else
          floating(std::pow(f[k], f[k + 1]), true);
      }
      for (unsigned k = 0; k < 2; ++k)
        floatingEither(std::fma(f[k], f[k + 1], f[k + 2]), ftz(std::fma(ftz(f[k]), ftz(f[k + 1]), ftz(f[k + 2]))));
      for (unsigned k = 0; k < 2; ++k) {
        float h = halfFloat(halfBits(f[k]));
        floating(std::fabs(h) < 0x1p-14f ? std::copysign(0.0f, h) : h);
      }
      for (unsigned k = 0; k < 2; ++k) integer(std::isinf(f[k]) ? u[k + 2] : u[k]);
      auto modf = [&](bool whole) {
        for (unsigned k = 0; k < 2; ++k) {
          float integral;
          float fraction = std::modf(f[k], &integral);
          floating(whole ? integral : fraction);
        }
      };
      auto frexp = [&](bool exponent) {
        for (unsigned k = 0; k < 2; ++k) {
          int exp = 0;
          float frac = std::isfinite(f[k]) ? std::frexp(f[k], &exp) : f[k];
          if (exponent)
            integer(uint32_t(exp));
          else
            floating(frac);
        }
      };
      modf(false);
      modf(true);
      frexp(false);
      frexp(true);
      modf(false);
      modf(true);
      frexp(false);
      frexp(true);
      for (unsigned k = 0; k < 2; ++k)
        floatingEither(std::ldexp(f[k], k ? 2 : -1), ftz(std::ldexp(ftz(f[k]), k ? 2 : -1)));
    } else {
      float f[4];
      for (unsigned k = 0; k < 4; ++k) f[k] = fromBits(u[k]);
      for (unsigned kind = 0; kind < 4; ++kind) {
        bool sign = !(kind & 1);
        unsigned width = kind < 2 ? 8 : 16, count = 32 / width;
        uint32_t mask = (1u << width) - 1, maximum = sign ? mask >> 1 : mask, packed = 0;
        for (unsigned k = 0; k < count; ++k) {
          float clamped = std::isnan(f[k]) ? 0 : std::min(std::max(f[k], sign ? -1.0f : 0.0f), 1.0f);
          // The product is rounded once, from its exact value: a float multiply first would turn 0.3f * 255 (76.500003)
          // into the tie 76.5 and then round it to even.
          int32_t v = int32_t(std::nearbyint(double(clamped) * double(maximum)));
          packed |= (uint32_t(v) & mask) << (width * k);
        }
        integer(packed);
        for (uint32_t raw : {packed, u[3]})
          for (unsigned k = 0; k < count; ++k) {
            uint32_t field = (raw >> (width * k)) & mask;
            int32_t v = sign && (field & (1u << (width - 1))) ? int32_t(field) - int32_t(mask + 1) : int32_t(field);
            floating(std::max(float(v) / float(maximum), sign ? -1.0f : 0.0f), true);
          }
      }
      uint32_t packed = 0;
      // PackHalf2x16 is the IEEE binary16 conversion: round to nearest even, overflow to Inf, NaN stays NaN.
      for (unsigned k = 0; k < 2; ++k) packed |= uint32_t(halfBits(f[k])) << (k * 16);
      integer(packed);
      floating(halfFloat(uint16_t(packed)));
      floating(halfFloat(uint16_t(packed >> 16)));
    }
    check(col == stride, test, "reference width", row, col, stride);
  }
  return true;
}

bool testFetch(const Context& c, const char* path) {
  const char* test = "fetch";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {1, 0, 0, 0}, {1, 1, 0, 1}, {1, 2, 0, 2}};
  options.pushConstantBuffer = 1;
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 16);
  if (!pso) return false;

  // Float texture: 4x4 with a second level of 2x2.
  MTLTextureDescriptor* fd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                width:4
                                                                               height:4
                                                                            mipmapped:YES];
  fd.mipmapLevelCount = 2;
  id<MTLTexture> tf = [c.device newTextureWithDescriptor:fd];
  float level0[4 * 4 * 4], level1[2 * 2 * 4];
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x) {
      float t[4] = {float(x + 10 * y), 0.5f, -float(x), 1.0f};
      memcpy(&level0[(y * 4 + x) * 4], t, 16);
    }
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 2; ++x) {
      float t[4] = {float(100 + x + 10 * y), -2.0f, 3.5f * float(y), 8.0f};
      memcpy(&level1[(y * 2 + x) * 4], t, 16);
    }
  [tf replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:level0 bytesPerRow:64];
  [tf replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:1 withBytes:level1 bytesPerRow:32];

  MTLTextureDescriptor* ud = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                                                width:4
                                                                               height:4
                                                                            mipmapped:NO];
  id<MTLTexture> tu = [c.device newTextureWithDescriptor:ud];
  uint32_t texelsU[4 * 4 * 4];
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x) {
      uint32_t t[4] = {uint32_t(x * 3 + y * 5), 0xDEADBEEFu, uint32_t(y), uint32_t(x ^ y)};
      memcpy(&texelsU[(y * 4 + x) * 4], t, 16);
    }
  [tu replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:texelsU bytesPerRow:64];

  // Multisampled texture: cleared to one colour by a render pass with no draws.
  MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                width:4
                                                                               height:4
                                                                            mipmapped:NO];
  md.textureType = MTLTextureType2DMultisample;
  md.sampleCount = 4;
  md.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  md.storageMode = MTLStorageModePrivate;
  id<MTLTexture> tm = [c.device newTextureWithDescriptor:md];
  if (!tm) return fprintf(stderr, "%s: no 4x multisampled RGBA16Float texture\n", test), false;

  const unsigned count = 16 * 6 * 4;
  std::vector<uint32_t> init(count, 0xFFFFFFFFu);
  id<MTLBuffer> out = makeBuffer(c, init.data(), count * 4);

  for (uint32_t sample = 0; sample < 4; ++sample) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    if (sample == 0) {
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = tm;
      rp.colorAttachments[0].loadAction = MTLLoadActionClear;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      rp.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
      [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
    }
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:out offset:0 atIndex:0];
    [e setBytes:&sample length:sizeof(sample) atIndex:1];
    [e setTexture:tf atIndex:0];
    [e setTexture:tu atIndex:1];
    [e setTexture:tm atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
    [e endEncoding];
    if (!wait(cb, test)) return false;
    const uint32_t* v = static_cast<const uint32_t*>(out.contents);
    for (unsigned y = 0; y < 4; ++y)
      for (unsigned x = 0; x < 4; ++x) {
        unsigned i = (y * 4 + x) * 24;
        uint32_t want[24] = {};
        for (unsigned k = 0; k < 4; ++k) {
          want[k] = bits(level0[(y * 4 + x) * 4 + k]);
          want[4 + k] = texelsU[(y * 4 + x) * 4 + k];
          want[12 + k] = bits(level1[((y & 1) * 2 + (x & 1)) * 4 + k]);
        }
        const float ms[4] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (unsigned k = 0; k < 4; ++k) want[8 + k] = bits(ms[k]);
        want[16] = 2;
        want[17] = 2;
        want[18] = 2;
        want[19] = 4;
        want[20] = 4;
        want[21] = 4;
        for (unsigned k = 0; k < 24; ++k) {
          char what[32];
          snprintf(what, sizeof(what), "sample %u texel", sample);
          check(v[i + k] == want[k], test, what, i + k, v[i + k], want[k]);
        }
      }
  }
  return true;
}

bool testAtomicExtra(const Context& c, const char* path) {
  const char* test = "atomic_extra";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 1, 0}};
  id<MTLComputePipelineState> pso = makePipeline(c, test, path, options, 1);
  if (!pso) return false;
  uint32_t initial[18] = {};
  id<MTLBuffer> counter = makeBuffer(c, initial, 4), out = makeBuffer(c, initial, sizeof(initial));
  id<MTLCommandBuffer> cb = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pso];
  [e setBuffer:counter offset:0 atIndex:0];
  [e setBuffer:out offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [e endEncoding];
  if (!wait(cb, test)) return false;
  const uint32_t* o = static_cast<const uint32_t*>(out.contents);
  for (unsigned space = 0; space < 2; ++space) {
    // CPU state machine: store, load, increment, decrement, successful CAS, failed CAS, second failed CAS.
    uint32_t value = 0xFFFFFFFFu;
    uint32_t want[9];
    want[0] = value;
    want[1] = value++;
    want[2] = value--;
    want[3] = value;
    if (value == 0xFFFFFFFFu) value = 9;
    want[4] = value;
    want[5] = value;
    if (value == 7) value = 3;
    want[6] = value;
    want[7] = value;
    if (value == 3) value = 4;
    want[8] = value;
    for (unsigned k = 0; k < 9; ++k)
      check(o[space * 9 + k] == want[k], test, "old/new value", space * 9 + k, o[space * 9 + k], want[k]);
  }
  return true;
}

bool testRawModule(const Context& c, const char* path, bool inlineFunctions) {
  const char* test = inlineFunctions ? "raw module (inline)" : "raw module (retained helper)";
  spirv2air::Options options;
  options.entryPoint = "main";
  options.executionModel = spirv2air::ExecutionModel::GLCompute;
  options.bindings = {{1, 2, 0}};
  options.inlineFunctions = inlineFunctions;
  auto pipeline = makePipeline(c, test, path, options, 1);
  if (!pipeline) return false;
  uint32_t zero = 0;
  auto out = makeBuffer(c, &zero, sizeof(zero));
  auto commands = [c.queue commandBuffer];
  auto encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:out offset:0 atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;
  const auto result = *static_cast<const uint32_t*>(out.contents);
  check(result == 9, test, "helper with specialized default", 0, result, 9);
  return true;
}

bool testHlslCounter(const Context& c, const char* path) {
  const char* test = "HLSL CounterBuffer";
  constexpr unsigned outputSlot = 4, counterSlot = 7;
  spirv2air::Options options;
  options.bindings = {{0, 0, outputSlot, 0}, {0, 1, counterSlot, 0}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 1);
  if (!pipeline) return false;

  const uint32_t initialCount = 2;
  const uint32_t initialOutput[] = {31, 32, 33, 34};
  id<MTLBuffer> counter = makeBuffer(c, &initialCount, sizeof(initialCount));
  id<MTLBuffer> output = makeBuffer(c, initialOutput, sizeof(initialOutput));
  if (!counter || !output) return false;
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:output offset:0 atIndex:outputSlot];
  [encoder setBuffer:counter offset:0 atIndex:counterSlot];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const uint32_t count = *static_cast<const uint32_t*>(counter.contents);
  check(count == 3, test, "counter", 0, count, 3);
  constexpr uint32_t expected[] = {31, 32, 77, 34};
  const auto* actual = static_cast<const uint32_t*>(output.contents);
  for (unsigned i = 0; i < 4; ++i)
    check(actual[i] == expected[i], test, "output word", i, actual[i], expected[i]);
  return true;
}

bool testComputeWords(const Context& c, const char* path, const char* test, unsigned groups,
                      const std::array<uint32_t, 4>& expected, spirv2air::Options options = {}, unsigned localSize = 1) {
  options.bindings = {{0, 0, 0, 0}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, localSize);
  if (!pipeline) return false;
  const uint32_t initial[4] = {};
  id<MTLBuffer> out = makeBuffer(c, initial, sizeof(initial));
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:out offset:0 atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(localSize, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* actual = static_cast<const uint32_t*>(out.contents);
  for (unsigned i = 0; i < 4; ++i)
    check(actual[i] == expected[i], test, "output word", i, actual[i], expected[i]);
  return true;
}

bool testSubgroupBuiltins(const Context& c, const char* path) {
  const char* test = "subgroup builtins";
  constexpr unsigned threads = 128;
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, threads);
  if (!pipeline) return false;
  const unsigned width = unsigned(pipeline.threadExecutionWidth);
  if (!width || width >= threads || threads % width)
    return fprintf(stderr, "%s: unexpected SIMD group width %u\n", test, width), false;

  std::array<uint32_t, threads * 3> initial;
  initial.fill(UINT32_MAX);
  id<MTLBuffer> out = makeBuffer(c, initial.data(), sizeof(initial));
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:out offset:0 atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* actual = static_cast<const uint32_t*>(out.contents);
  std::array<bool, threads> seen{};
  for (unsigned i = 0; i < threads; ++i) {
    const uint32_t size = actual[3 * i], lane = actual[3 * i + 1], group = actual[3 * i + 2];
    check(size == width, test, "subgroup size", i, size, width);
    check(lane < width, test, "lane in range", i, lane, width - 1);
    check(group < threads / width, test, "subgroup in range", i, group, threads / width - 1);
    if (lane < width && group < threads / width) {
      const unsigned index = group * width + lane;
      check(!seen[index], test, "duplicate (subgroup, lane)", i, index, 0);
      seen[index] = true;
    }
  }
  return true;
}

bool runBufferLayout(const Context& c, const char* path, const char* test,
                     const std::vector<uint32_t>& expected, uint32_t guard,
                     const std::vector<uint32_t>& input = {}) {
  spirv2air::Options options;
  options.bindings = {{0, 6, 3}};
  if (!input.empty()) options.bindings.push_back({0, 2, 5});
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 4);
  if (!pipeline) return false;

  std::vector<uint32_t> initial(expected.size(), guard);
  id<MTLBuffer> output = makeBuffer(c, initial.data(), initial.size() * sizeof(uint32_t));
  id<MTLBuffer> source = input.empty() ? nil : makeBuffer(c, input.data(), input.size() * sizeof(uint32_t));
  if (!output || (!input.empty() && !source)) return false;
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:output offset:0 atIndex:3];
  if (source) [encoder setBuffer:source offset:0 atIndex:5];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* actual = static_cast<const uint32_t*>(output.contents);
  for (unsigned i = 0; i < expected.size(); ++i)
    check(actual[i] == expected[i], test, "buffer word and padding", i, actual[i], expected[i]);
  return true;
}

bool testBufferAggregate(const Context& c, const char* path) {
  constexpr uint32_t guard = 0x5a5a5a5a;
  std::vector<uint32_t> expected(4 * 2 * 20, guard);
  for (unsigned i = 0; i < 4; ++i) {
    for (unsigned record = 0; record < 2; ++record) {
      auto* cell = expected.data() + 40 * i + 20 * record;
      for (unsigned row = 0; row < 3; ++row) {
        cell[4 * row] = bits(float(i + row));
        cell[4 * row + 1] = bits(float(i + row + 6));
      }
      cell[12] = i;
      cell[16] = i + 7;
    }
  }
  return runBufferLayout(c, path, "aggregate buffer layout", expected, guard);
}

bool testScalarBufferLayout(const Context& c, const char* path) {
  constexpr uint32_t guard = 0xa5a5a5a5;
  constexpr unsigned sourceStride = 23, outputStride = 21;
  std::vector<uint32_t> input(4 * sourceStride);
  std::vector<uint32_t> expected(4 * outputStride, guard);
  for (unsigned i = 0; i < input.size(); ++i) input[i] = bits(float(i) - 40.f);
  for (unsigned i = 0; i < 4; ++i)
    input[sourceStride * i + 7] = ((100u + i) << 24) | ((17u + i) << 16) | 0xff00;
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned sourceCell = i ^ 1u, column = i & 1u;
    const uint32_t* src = input.data() + sourceStride * sourceCell;
    uint32_t* dst = expected.data() + outputStride * i;
    dst[7] = ((101u + sourceCell) << 24) | ((18u + sourceCell) << 16) | (guard & 0xff);
    for (unsigned row = 0; row < 3; ++row) {
      const uint32_t replacement = src[1 + 3 * column + row];
      dst[1 + row] = replacement;
      dst[4 + row] = src[14 + 2 * row + column];
      for (unsigned col = 0; col < 2; ++col) {
        dst[8 + 3 * col + row] = src[14 + 2 * row + col];
        dst[14 + 2 * row + col] = col == column ? replacement : src[8 + 3 * col + row];
      }
    }
  }
  return runBufferLayout(c, path, "scalar buffer layout", expected, guard, input);
}

bool testPrivateFence(const Context& c, const char* path) {
  const char* test = "private fence";
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, {}, 4);
  if (!pipeline) return false;
  const uint32_t zero = 0;
  id<MTLBuffer> marker = makeBuffer(c, &zero, sizeof(zero));
  if (!marker) return false;
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
  [encoder endEncoding];
  id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
  [blit fillBuffer:marker range:NSMakeRange(0, sizeof(zero)) value:0x5a];
  [blit endEncoding];
  if (!wait(commands, test)) return false;
  const uint32_t actual = *static_cast<const uint32_t*>(marker.contents);
  check(actual == 0x5a5a5a5au, test, "GPU marker", 0, actual, 0x5a5a5a5au);
  return true;
}

bool testStorageBufferArray(const Context& c, const char* path) {
  const char* test = "storage buffer descriptor array";
  spirv2air::Options options;
  options.bindings = {{1, 2, 4}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 1);
  if (!pipeline) return false;

  constexpr size_t offset = 256, firstWord = offset / sizeof(uint32_t);
  constexpr uint32_t guard = 0xa5a5a5a5;
  id<MTLBuffer> buffers[3];
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  for (unsigned i = 0; i < 3; ++i) {
    std::array<uint32_t, firstWord + 3> initial;
    initial.fill(guard);
    initial[firstWord] = 23 * (i + 1);
    buffers[i] = makeBuffer(c, initial.data(), sizeof(initial));
    if (!buffers[i]) return false;
    [encoder setBuffer:buffers[i] offset:offset atIndex:4 + i];
  }
  [encoder dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  for (unsigned i = 0; i < 3; ++i) {
    const auto* actual = static_cast<const uint32_t*>(buffers[i].contents);
    for (unsigned word = 0; word < firstWord; ++word)
      check(actual[word] == guard, test, "prefix", word, actual[word], guard);
    const uint32_t seed = 23 * (i + 1);
    const uint32_t expected = seed + (i + 1) % 3 + 7;
    check(actual[firstWord] == seed, test, "seed", i, actual[firstWord], seed);
    check(actual[firstWord + 1] == expected, test, "output", i, actual[firstWord + 1], expected);
    check(actual[firstWord + 2] == guard, test, "suffix", i, actual[firstWord + 2], guard);
  }
  return true;
}

bool testDescriptorAlias(const Context& c, const char* path) {
  const char* test = "storage buffer descriptor alias";
  spirv2air::Options options;
  options.bindings = {{0, 2, 4}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 1);
  if (!pipeline) return false;

  constexpr std::array<uint32_t, 4> initial{11, 0x1234, 0xdead, 0xcafe}, expected{11, 14, 28, 0xcafe};
  id<MTLBuffer> buffer = makeBuffer(c, initial.data(), sizeof(initial));
  if (!buffer) return false;
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:buffer offset:0 atIndex:4];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* actual = static_cast<const uint32_t*>(buffer.contents);
  for (unsigned i = 0; i < expected.size(); ++i)
    check(actual[i] == expected[i], test, "shared word", i, actual[i], expected[i]);
  return true;
}

bool testUniformBufferArray(const Context& c, const char* path) {
  const char* test = "uniform buffer descriptor array";
  spirv2air::Options options;
  options.bindings = {{1, 2, 4}, {1, 3, 6}, {1, 4, 7}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 1);
  if (!pipeline) return false;

  constexpr std::array<uint32_t, 4> values{11, 32, 17, 41};
  constexpr std::array<NSUInteger, 4> slots{4, 5, 7, 8};
  constexpr std::array<uint32_t, 3> initial{0, 0, 0xa5a5a5a5}, expected{88, 133, 0xa5a5a5a5};
  id<MTLBuffer> output = makeBuffer(c, initial.data(), sizeof(initial));
  if (!output) return false;
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  for (unsigned i = 0; i < slots.size(); ++i) {
    const std::array<uint32_t, 4> input{values[i]};
    id<MTLBuffer> buffer = makeBuffer(c, input.data(), sizeof(input));
    if (!buffer) return false;
    [encoder setBuffer:buffer offset:0 atIndex:slots[i]];
  }
  [encoder setBuffer:output offset:0 atIndex:6];
  [encoder dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* actual = static_cast<const uint32_t*>(output.contents);
  for (unsigned i = 0; i < expected.size(); ++i)
    check(actual[i] == expected[i], test, "output word", i, actual[i], expected[i]);
  return true;
}


bool testArrayLength(const Context& c, const char* path) {
  const char* test = "runtime array length";
  spirv2air::Options options;
  options.bindings = {{0, 1, 2}, {0, 3, 4}};
  int bufferSizeSlot = -1;
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 1, &bufferSizeSlot);
  if (!pipeline || bufferSizeSlot != 0) return false;

  constexpr size_t offset = 256;
  uint32_t data[2 * offset / sizeof(uint32_t)] = {11};
  data[offset / sizeof(uint32_t)] = 19;
  constexpr uint32_t guard = 0x5a5a5a5a;
  constexpr uint32_t initial[] = {guard, guard, guard};
  id<MTLBuffer> input = makeBuffer(c, data, sizeof(data));
  id<MTLBuffer> output = makeBuffer(c, initial, sizeof(initial));
  if (!input || !output) return false;

  constexpr uint64_t ranges[][2] = {{16, 56}, {8, 28}, {51, 16}};
  constexpr uint32_t expected[][2] = {{11, 22}, {11, 20}, {13, 19}};
  for (unsigned i = 0; i < 3; ++i) {
    const uint64_t sizes[] = {0, 0, ranges[i][0], ranges[i][1]};
    id<MTLCommandBuffer> commands = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:input offset:0 atIndex:2];
    [encoder setBuffer:input offset:offset atIndex:3];
    [encoder setBuffer:output offset:0 atIndex:4];
    [encoder setBytes:sizes length:sizeof(sizes) atIndex:bufferSizeSlot];
    [encoder dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    if (!wait(commands, test)) return false;

    const auto* actual = static_cast<const uint32_t*>(output.contents);
    for (unsigned slot = 0; slot < 2; ++slot)
      check(actual[slot] == expected[i][slot], test, "header plus length", slot, actual[slot], expected[i][slot]);
    check(actual[2] == guard, test, "suffix", i, actual[2], guard);
  }
  return true;
}


bool testBufferCopy(const Context& c, const char* path) {
  const char* test = "overlapping buffer copy";
  spirv2air::Options options;
  options.bindings = {{0, 2, 4}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 1);
  if (!pipeline) return false;

  constexpr uint32_t guard = 0xa5a5a5a5;
  constexpr std::array<uint32_t, 9> initial{11, 23, 37, guard, guard, guard, guard, guard, guard};
  constexpr std::array<uint32_t, 9> expected{11, 11, 23, 37, guard, 23, 23, 37, guard};
  id<MTLBuffer> buffer = makeBuffer(c, initial.data(), sizeof(initial));
  if (!buffer) return false;
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:buffer offset:0 atIndex:4];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* actual = static_cast<const uint32_t*>(buffer.contents);
  for (unsigned i = 0; i < expected.size(); ++i)
    check(actual[i] == expected[i], test, "copied word", i, actual[i], expected[i]);
  return true;
}

bool testVariablePointers(const Context& c, const char* path) {
  const char* test = "variable pointers";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0}, {0, 1, 1}, {0, 2, 2}};
  constexpr unsigned width = 4;
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, width);
  if (!pipeline) return false;

  using Words = std::array<uint32_t, width * 4>;
  constexpr Words a{11, 101, 102, 103, 22, 201, 202, 203, 33, 301, 302, 303, 44, 401, 402, 403};
  constexpr Words b{55, 501, 502, 503, 66, 601, 602, 603, 77, 701, 702, 703, 88, 801, 802, 803};
  const Words initial{};
  id<MTLBuffer> first = makeBuffer(c, a.data(), sizeof(a));
  id<MTLBuffer> second = makeBuffer(c, b.data(), sizeof(b));
  id<MTLBuffer> output = makeBuffer(c, initial.data(), sizeof(initial));
  if (!first || !second || !output) return false;

  for (bool aliased : {false, true}) {
    id<MTLCommandBuffer> commands = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:first offset:0 atIndex:0];
    [encoder setBuffer:(aliased ? first : second) offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (!wait(commands, test)) return false;

    const uint32_t secondWord = aliased ? 22 : 66;
    const uint32_t oddAlias = aliased ? 1 : 0;
    const Words expected{
        11, secondWord, uint32_t(-1), 1,
        secondWord, 33, uint32_t(-2), 256 + oddAlias,
        33, 44, uint32_t(-3), 513,
        44, 11, uint32_t(-4), 770 + oddAlias};
    const auto* actual = static_cast<const uint32_t*>(output.contents);
    for (unsigned i = 0; i < expected.size(); ++i)
      check(actual[i] == expected[i], test, "result word", i, actual[i], expected[i]);
  }
  return true;
}

id<MTLTexture> makeStorageTexture(const Context& c, MTLPixelFormat format, unsigned side,
                                  unsigned layers, MTLTextureUsage usage) {
  MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:side height:side mipmapped:NO];
  if (layers > 1) {
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = layers;
  }
  desc.storageMode = MTLStorageModeShared;
  desc.usage = usage;
  return [c.device newTextureWithDescriptor:desc];
}

bool testStorageTextures(const Context& c, const char* path) {
  const char* test = "integer storage textures";
  spirv2air::Options options;
  options.bindings = {{0, 2, 0, 4}, {1, 3, 0, 1}, {0, 9, 0, 5}};
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, 8);
  if (!pipeline) return false;

  constexpr unsigned side = 4, area = side * side, layers = 2, count = layers * area;
  id<MTLTexture> signedInput = makeStorageTexture(c, MTLPixelFormatR8Sint, side, layers, MTLTextureUsageShaderRead);
  id<MTLTexture> unsignedInput = makeStorageTexture(c, MTLPixelFormatR8Uint, side, layers, MTLTextureUsageShaderRead);
  id<MTLTexture> output = makeStorageTexture(c, MTLPixelFormatR32Uint, side, layers, MTLTextureUsageShaderWrite);
  if (!signedInput || !unsignedInput || !output) return false;

  std::array<int8_t, count> signedValues;
  std::array<uint8_t, count> unsignedValues;
  for (unsigned i = 0; i < count; ++i) {
    signedValues[i] = static_cast<int8_t>(int((i * 53u) & 255u) - 128);
    unsignedValues[i] = static_cast<uint8_t>(255u - i * 7u);
  }
  const MTLRegion region = MTLRegionMake2D(0, 0, side, side);
  for (unsigned layer = 0; layer < layers; ++layer) {
    [signedInput replaceRegion:region mipmapLevel:0 slice:layer withBytes:signedValues.data() + layer * area
                   bytesPerRow:side bytesPerImage:area];
    [unsignedInput replaceRegion:region mipmapLevel:0 slice:layer withBytes:unsignedValues.data() + layer * area
                     bytesPerRow:side bytesPerImage:area];
  }
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setTexture:signedInput atIndex:4];
  [encoder setTexture:unsignedInput atIndex:1];
  [encoder setTexture:output atIndex:5];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 2, layers) threadsPerThreadgroup:MTLSizeMake(4, 2, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  std::array<uint32_t, count> texels;
  for (unsigned layer = 0; layer < layers; ++layer)
    [output getBytes:texels.data() + layer * area bytesPerRow:side * sizeof(uint32_t)
        bytesPerImage:area * sizeof(uint32_t) fromRegion:region mipmapLevel:0 slice:layer];
  for (unsigned i = 0; i < count; ++i) {
    const uint32_t expected = (layers << 16) | (uint32_t(signedValues[i] + 128) << 8) | unsignedValues[i];
    check(texels[i] == expected, test, "packed channels", i, texels[i], expected);
  }
  return true;
}

bool testFormatlessStorage(const Context& c, const char* path, const char* test) {
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}};
  constexpr unsigned side = 4, count = side * side;
  id<MTLComputePipelineState> pipeline = makePipeline(c, test, path, options, count);
  if (!pipeline) return false;
  id<MTLTexture> inout = makeStorageTexture(c, MTLPixelFormatR32Float, side, 1,
                                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
  id<MTLTexture> output = makeStorageTexture(c, MTLPixelFormatRGBA8Unorm, side, 1, MTLTextureUsageShaderWrite);
  if (!inout || !output) return false;

  std::array<float, count> initial;
  for (unsigned i = 0; i < count; ++i) initial[i] = i / 64.0f;
  const MTLRegion region = MTLRegionMake2D(0, 0, side, side);
  [inout replaceRegion:region mipmapLevel:0 withBytes:initial.data() bytesPerRow:side * sizeof(float)];
  id<MTLCommandBuffer> commands = [c.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setTexture:inout atIndex:0];
  [encoder setTexture:output atIndex:1];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(side, side, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  std::array<float, count> updated;
  std::array<uint32_t, count> texels;
  [inout getBytes:updated.data() bytesPerRow:side * sizeof(float) fromRegion:region mipmapLevel:0];
  [output getBytes:texels.data() bytesPerRow:side * sizeof(uint32_t) fromRegion:region mipmapLevel:0];
  for (unsigned i = 0; i < count; ++i) {
    const float value = initial[i] + 0.25f;
    if (updated[i] != value)
      return fprintf(stderr, "%s: texel %u is %g, expected %g\n", test, i, updated[i], value), false;
    const uint32_t packed = 0xff008000u | uint32_t(std::lround(value * 255.0f));
    check(texels[i] == packed, test, "read after write", i, texels[i], packed);
  }
  return true;
}

bool testStorageCube(const Context& c, const char* file) {
  const char* test = "storage cube textures";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 2}, {0, 3, 0, 3}};
  const auto pipeline = makePipeline(c, test, file, options, 4);
  if (!pipeline) return false;

  constexpr unsigned side = 2, area = side * side, faces = 6, arrayFaces = 2 * faces;
  const auto region = MTLRegionMake2D(0, 0, side, side);
  const auto makeCube = [&](MTLPixelFormat format, bool array, MTLTextureUsage usage) {
    auto desc = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:format size:side mipmapped:NO];
    desc.textureType = array ? MTLTextureTypeCubeArray : MTLTextureTypeCube;
    desc.arrayLength = array ? 2 : 1;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = usage;
    return [c.device newTextureWithDescriptor:desc];
  };
  const auto arraySource = makeCube(MTLPixelFormatR32Float, true, MTLTextureUsageShaderRead);
  const auto arrayTarget = makeCube(MTLPixelFormatR32Float, true, MTLTextureUsageShaderWrite);
  const auto cubeSource = makeCube(MTLPixelFormatR32Uint, false, MTLTextureUsageShaderRead);
  const auto cubeTarget = makeCube(MTLPixelFormatR32Uint, false, MTLTextureUsageShaderWrite);
  if (!arraySource || !arrayTarget || !cubeSource || !cubeTarget) return false;

  std::array<uint32_t, arrayFaces * area> arrayValues;
  std::array<uint32_t, faces * area> cubeValues;
  for (unsigned i = 0; i < arrayValues.size(); ++i) {
    const float value = (i + 1) * 0.25f;
    std::memcpy(&arrayValues[i], &value, sizeof(value));
  }
  for (unsigned i = 0; i < cubeValues.size(); ++i) cubeValues[i] = 0xf0000080u + i;
  const auto upload = [&](id<MTLTexture> source, const auto& values) {
    for (unsigned face = 0; face < values.size() / area; ++face)
      [source replaceRegion:region mipmapLevel:0 slice:face withBytes:values.data() + face * area
                bytesPerRow:side * sizeof(uint32_t) bytesPerImage:area * sizeof(uint32_t)];
  };
  const auto checkTexels = [&](id<MTLTexture> target, const auto& values) {
    auto result = values;
    for (unsigned face = 0; face < values.size() / area; ++face)
      [target getBytes:result.data() + face * area bytesPerRow:side * sizeof(uint32_t)
         bytesPerImage:area * sizeof(uint32_t) fromRegion:region mipmapLevel:0 slice:face];
    for (unsigned i = 0; i < values.size(); ++i)
      check(result[i] == values[i], test, "copied cube texel", i, result[i], values[i]);
  };
  upload(arraySource, arrayValues);
  upload(cubeSource, cubeValues);
  upload(arrayTarget, std::array<uint32_t, arrayFaces * area>{});
  upload(cubeTarget, std::array<uint32_t, faces * area>{});
  auto commands = [c.queue commandBuffer];
  auto encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setTexture:arraySource atIndex:0];
  [encoder setTexture:arrayTarget atIndex:1];
  [encoder setTexture:cubeSource atIndex:2];
  [encoder setTexture:cubeTarget atIndex:3];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, arrayFaces) threadsPerThreadgroup:MTLSizeMake(side, side, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;
  checkTexels(arrayTarget, arrayValues);
  checkTexels(cubeTarget, cubeValues);
  return true;
}

bool testStorageDimensions(const Context& c, const char* file) {
  const char* test = "16-bit storage texture size queries";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 0}};
  constexpr unsigned side = 2, count = side * side * side;
  const auto pipeline = makePipeline(c, test, file, options, count);
  if (!pipeline) return false;

  auto descriptor = [[MTLTextureDescriptor alloc] init];
  descriptor.pixelFormat = MTLPixelFormatR32Float;
  descriptor.storageMode = MTLStorageModeShared;
  descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  descriptor.textureType = MTLTextureType1D;
  descriptor.width = count;
  const auto line = [c.device newTextureWithDescriptor:descriptor];
  descriptor.textureType = MTLTextureType3D;
  descriptor.width = side;
  descriptor.height = side;
  descriptor.depth = side;
  const auto volume = [c.device newTextureWithDescriptor:descriptor];
  const std::array<float, count> zeros{};
  const auto output = makeBuffer(c, zeros.data(), sizeof(zeros));
  if (!line || !volume || !output) return false;

  std::array<float, count> lineValues, volumeValues;
  for (unsigned i = 0; i < count; ++i) {
    lineValues[i] = 0.5f * i;
    volumeValues[i] = float(i);
  }
  [line replaceRegion:MTLRegionMake1D(0, count) mipmapLevel:0
                withBytes:lineValues.data() bytesPerRow:sizeof(lineValues)];
  [volume replaceRegion:MTLRegionMake3D(0, 0, 0, side, side, side) mipmapLevel:0 slice:0
                  withBytes:volumeValues.data() bytesPerRow:side * sizeof(float)
               bytesPerImage:side * side * sizeof(float)];

  const auto commands = [c.queue commandBuffer];
  const auto encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setTexture:line atIndex:0];
  [encoder setTexture:volume atIndex:1];
  [encoder setBuffer:output offset:0 atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(side, side, side)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* values = static_cast<const float*>(output.contents);
  for (unsigned i = 0; i < count; ++i) {
    const float expected = lineValues[i] + volumeValues[i] + count + 3 * side + 1;
    if (values[i] != expected)
      return fprintf(stderr, "%s: texel %u is %g, expected %g\n", test, i, values[i], expected), false;
  }
  return true;
}

bool testVolatileImageRead(const Context& c, const char* file) {
  const char* test = "observable volatile storage image read";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0}, {0, 1, 0, 3}};
  const auto pipeline = makePipeline(c, test, file, options, 1);
  if (!pipeline) return false;

  auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                     width:2 height:1 mipmapped:NO];
  descriptor.usage = MTLTextureUsageShaderRead;
  descriptor.storageMode = MTLStorageModeShared;
  const auto source = [c.device newTextureWithDescriptor:descriptor];
  const uint32_t zero = 0;
  const auto output = makeBuffer(c, &zero, sizeof(zero));
  if (!source || !output) return false;

  for (uint32_t expected : {0x135700aau, 0xe2014403u}) {
    const std::array<uint32_t, 2> texels{0x12345678u, expected};
    [source replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0
                   withBytes:texels.data() bytesPerRow:sizeof(texels)];
    *static_cast<uint32_t*>(output.contents) = 0;
    const auto commands = [c.queue commandBuffer];
    const auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder setTexture:source atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    if (!wait(commands, test)) return false;

    const uint32_t actual = *static_cast<const uint32_t*>(output.contents);
    check(actual == expected, test, "texel readback", 0, actual, expected);
  }
  return true;
}

bool testPackedTexelBuffer(const Context& c, const char* file) {
  const char* test = "packed texel buffers";
  spirv2air::Options options;
  options.bindings = {{0, 3, 0, 0}, {0, 7, 0, 1}, {0, 9, 0, 2}, {0, 11, 0, 3}};
  const auto pipeline = makePipeline(c, test, file, options, 4);
  if (!pipeline) return false;

  constexpr unsigned width = 4096, height = 2, count = width * height;
  const auto region = MTLRegionMake2D(0, 0, width, height);
  const MTLPixelFormat formats[] = {MTLPixelFormatR32Uint, MTLPixelFormatR32Sint,
                                   MTLPixelFormatR32Float, MTLPixelFormatR32Uint};
  const MTLTextureUsage usage[] = {MTLTextureUsageShaderRead, MTLTextureUsageShaderRead,
                                   MTLTextureUsageShaderWrite, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite};
  id<MTLTexture> textures[4];
  for (unsigned i = 0; i < 4; ++i) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:formats[i]
                                                                   width:width height:height mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = usage[i];
    textures[i] = [c.device newTextureWithDescriptor:desc];
    if (!textures[i]) return false;
  }

  std::vector<uint32_t> source(count), initial(count), updated(count);
  std::vector<int32_t> signedSource(count);
  std::vector<float> output(count);
  for (unsigned i = 0; i < count; ++i) {
    source[i] = 3 * i + 1;
    signedSource[i] = int32_t(i) - 19;
    initial[i] = 7 * i + 2;
  }
  [textures[0] replaceRegion:region mipmapLevel:0 withBytes:source.data() bytesPerRow:width * sizeof(uint32_t)];
  [textures[1] replaceRegion:region mipmapLevel:0 withBytes:signedSource.data() bytesPerRow:width * sizeof(int32_t)];

  [textures[3] replaceRegion:region mipmapLevel:0 withBytes:initial.data() bytesPerRow:width * sizeof(uint32_t)];
  const auto commands = [c.queue commandBuffer];
  const auto encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  for (unsigned i = 0; i < 4; ++i) [encoder setTexture:textures[i] atIndex:i];
  [encoder dispatchThreadgroups:MTLSizeMake(count / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  [textures[2] getBytes:output.data() bytesPerRow:width * sizeof(float) fromRegion:region mipmapLevel:0];
  [textures[3] getBytes:updated.data() bytesPerRow:width * sizeof(uint32_t) fromRegion:region mipmapLevel:0];
  for (unsigned i = 0; i < count; ++i) {
    const uint32_t expected = source[i] + initial[i];
    const float expectedOutput = float(expected) + float(signedSource[i]);
    if (updated[i] != expected || output[i] != expectedOutput)
      return fprintf(stderr, "packed texel buffer at index %u: got %u and %g, expected %u and %g\n",
                     i, updated[i], output[i], expected, expectedOutput), false;
  }
  return true;
}

bool testTexelFetchDimensions(const Context& c, const char* file) {
  const char* test = "sampled texel fetch dimensions";
  spirv2air::Options options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 2}, {0, 3, 0, 0}};
  constexpr unsigned side = 2, count = side * side * side;
  const auto pipeline = makePipeline(c, test, file, options, count);
  if (!pipeline) return false;

  auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:side height:side mipmapped:NO];
  desc.storageMode = MTLStorageModeShared;
  desc.usage = MTLTextureUsageShaderRead;
  desc.textureType = MTLTextureType2DArray;
  desc.arrayLength = side;
  const auto layers = [c.device newTextureWithDescriptor:desc];
  desc.textureType = MTLTextureType3D;
  desc.arrayLength = 1;
  desc.depth = side;
  const auto volume = [c.device newTextureWithDescriptor:desc];
  desc.textureType = MTLTextureType1D;
  desc.depth = desc.height = 1;
  const auto line = [c.device newTextureWithDescriptor:desc];
  const std::array<uint32_t, count> zeros{};
  const auto output = makeBuffer(c, zeros.data(), sizeof(zeros));
  if (!line || !layers || !volume || !output) return false;

  const std::array<uint32_t, side> lineValues{5, 17};
  const std::array<uint32_t, count> layerValues{17, 31, 65, 11, 78, 92, 46, 100};
  const std::array<uint32_t, count> volumeValues{191, 126, 213, 175, 143, 181, 222, 257};
  [line replaceRegion:MTLRegionMake1D(0, side) mipmapLevel:0 withBytes:lineValues.data()
            bytesPerRow:sizeof(lineValues)];
  for (unsigned layer = 0; layer < side; ++layer)
    [layers replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:0 slice:layer
                withBytes:layerValues.data() + layer * side * side bytesPerRow:side * sizeof(uint32_t)
             bytesPerImage:side * side * sizeof(uint32_t)];
  [volume replaceRegion:MTLRegionMake3D(0, 0, 0, side, side, side) mipmapLevel:0 slice:0
                withBytes:volumeValues.data() bytesPerRow:side * sizeof(uint32_t)
             bytesPerImage:side * side * sizeof(uint32_t)];

  const auto commands = [c.queue commandBuffer];
  const auto encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setTexture:line atIndex:0];
  [encoder setTexture:layers atIndex:1];
  [encoder setTexture:volume atIndex:2];
  [encoder setBuffer:output offset:0 atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(side, side, side)];
  [encoder endEncoding];
  if (!wait(commands, test)) return false;

  const auto* values = static_cast<const uint32_t*>(output.contents);
  for (unsigned i = 0; i < count; ++i) {
    const auto expected = lineValues[i % side] + layerValues[i] + volumeValues[i];
    check(values[i] == expected, test, "texel sum", i, values[i], expected);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 50)
    return fprintf(stderr, "usage: compute_gpu ids.spv shared.spv atomics.spv fetch.spv bits.spv ieee.spv pack.spv "
                           "strictmul.spv integer.spv float_math.spv packing.spv atomic_extra.spv strictmul_none.spv "
                           "tables.spv lanes.spv raw_module.spv local_copy_bool_vector.spv half_arithmetic.spv storage_alias.spv storage_cube.spv storage_dimensions.spv packed_texel_buffer.spv texel_fetch_dimensions.spv volatile_image_copy.spv replicated_composites.spv device_index.spv hlsl_counter.spv subgroup_vote.spv subgroup_ballot.spv "
                           "subgroup_integer_arithmetic.spv subgroup_float_arithmetic.spv matrix_instructions.spv "
                           "subgroup_builtins.comp.spv private_fence.spv workgroup_fence.spv entry_fence.spv float_preserve.spv compute_float_default.spv workgroup_types.spv aggregate.spv scalar_layout.spv storage_buffer_array.spv descriptor_alias.spv uniform_buffer_array.spv array_length.spv buffer_copy.spv variable_pointers.spv storage.spv formatless_storage.spv\n"),
           2;
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return fprintf(stderr, "no Metal device\n"), 2;
    Context c{device, [device newCommandQueue]};
    bool ran = testIds(c, argv[1]);
    ran = testShared(c, argv[2]) && ran;
    ran = testAtomics(c, argv[3]) && ran;
    ran = testFetch(c, argv[4]) && ran;
    ran = testBits(c, argv[5]) && ran;
    ran = testIeee(c, argv[6]) && ran;
    ran = testPack(c, argv[7], spirv2air::HalfPackingRounding::NearestEven) && ran;
    ran = testPack(c, argv[7], spirv2air::HalfPackingRounding::TowardZero) && ran;
    ran = testStrictMul(c, argv[8]) && ran;
    for (unsigned family = 0; family < 3; ++family) ran = testCoverage(c, argv[9 + family], family) && ran;
    ran = testAtomicExtra(c, argv[12]) && ran;
    ran = testStrictMul(c, argv[13], true) && ran;
    ran = testTables(c, argv[14]) && ran;
    ran = testLanes(c, argv[15]) && ran;
    ran = testRawModule(c, argv[16], true) && ran;
    ran = testRawModule(c, argv[16], false) && ran;
    ran = testComputeWords(c, argv[17], "local boolean vector copy", 4, {7, 4, 13, 1}) && ran;
    ran = testComputeWords(c, argv[18], "half arithmetic", 1,
                           {0x3f800000, 0x3c023c00, 0x4500c200, 0x41808400}) && ran;
    ran = testFormatlessStorage(c, argv[19], "aliased storage texture views") && ran;
    ran = testStorageCube(c, argv[20]) && ran;
    ran = testStorageDimensions(c, argv[21]) && ran;
    ran = testPackedTexelBuffer(c, argv[22]) && ran;
    ran = testTexelFetchDimensions(c, argv[23]) && ran;
    ran = testVolatileImageRead(c, argv[24]) && ran;
    ran = testComputeWords(c, argv[argc - 25], "replicated composites", 1, {14, 60, 22, 22}) && ran;
    ran = testComputeWords(c, argv[argc - 24], "single-device DeviceIndex", 4, {37, 38, 39, 40}) && ran;
    ran = testHlslCounter(c, argv[argc - 23]) && ran;
    ran = testComputeWords(c, argv[argc - 22], "subgroup vote", 4, {5, 31, 16, 5}, {}, 4) && ran;
    ran = testComputeWords(c, argv[argc - 21], "subgroup ballot and elect", 1, {10, 68106, 10, 2570}, {}, 4) && ran;
    ran = testComputeWords(c, argv[argc - 20], "integer subgroup arithmetic", 1,
                           {0x021c002au, 0x022c046au, 0x046c0ccau, 0x0d8c194au}, {}, 4) && ran;
    ran = testComputeWords(c, argv[argc - 19], "floating-point subgroup arithmetic", 1,
                           {0x021c002au, 0x022c046au, 0x046c0ccau, 0x0d8c194au}, {}, 4) && ran;
    ran = testComputeWords(c, argv[argc - 18], "matrix instructions", 1, {1023, 1023, 1023, 1023}, {}, 4) && ran;
    ran = testSubgroupBuiltins(c, argv[argc - 17]) && ran;
    ran = testPrivateFence(c, argv[argc - 16]) && ran;
    ran = testComputeWords(c, argv[argc - 15], "workgroup fence", 1, {104, 105, 106, 107}, {}, 128) && ran;
    ran = testComputeWords(c, argv[argc - 14], "single-thread entry fence", 4, {37, 38, 39, 40}) && ran;
    const std::array<uint32_t, 4> floatModeResults{0x80000000u, 0xff800000u, 1, 0};
    ran = testComputeWords(c, argv[argc - 13], "signed-zero and NaN preservation", 1, floatModeResults, {}, 4) && ran;
    ran = testComputeWords(c, argv[argc - 12], "explicit floating-point defaults", 1, floatModeResults, {}, 4) && ran;
    ran = testComputeWords(c, argv[argc - 11], "workgroup booleans and narrow integers", 1,
                           {621, 602, 714, 728}, {}, 4) && ran;
    ran = testBufferAggregate(c, argv[argc - 10]) && ran;
    ran = testScalarBufferLayout(c, argv[argc - 9]) && ran;
    ran = testStorageBufferArray(c, argv[argc - 8]) && ran;
    ran = testDescriptorAlias(c, argv[argc - 7]) && ran;
    ran = testUniformBufferArray(c, argv[argc - 6]) && ran;
    ran = testArrayLength(c, argv[argc - 5]) && ran;
    ran = testBufferCopy(c, argv[argc - 4]) && ran;
    ran = testVariablePointers(c, argv[argc - 3]) && ran;
    ran = testStorageTextures(c, argv[argc - 2]) && ran;
    ran = testFormatlessStorage(c, argv[argc - 1], "formatless storage textures") && ran;

    const Context minimumTarget{device, c.queue, 10, 15};
    ran = testRawModule(minimumTarget, argv[16], false) && ran;
    ran = testAtomics(minimumTarget, argv[3]) && ran;
    for (unsigned family = 0; family < 3; ++family)
      ran = testCoverage(minimumTarget, argv[9 + family], family) && ran;
    if (!ran || failures)
      return fprintf(stderr, "compute_gpu: %d value failures%s\n", failures, ran ? "" : ", setup failed"), 1;
    printf("compute_gpu: ids, barriers, atomics, IEEE, numeric ops, packing, image queries, tables and lanes match\n");
  }
  return 0;
}

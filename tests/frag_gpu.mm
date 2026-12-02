// Checks spirv2air's sample-rate pixel shader inputs on the GPU, on a 4x MSAA target:
// gl_SampleID (air.sample_id), gl_SampleMaskIn (air.sample_mask_in), a Sample-qualified interpolator (air.sample),
// OpBitCount, OpIsHelperInvocationEXT and OpAtomicIAdd on the ZPD counter at buffer(7). The translated sample.frag is
// compared sample by sample against an MSL reference function, the counter against the reference's counter; demote.frag
// checks the SPIR-V semantics of the helper invocation query (true after a demote) against the known pixel count.
// fma.frag checks contraction: undecorated a*b-c becomes llvm.fmuladd as MSL's own contraction does (compared with
// the MSL reference bit for bit), NoContraction math stays strict (exactly 0).
// usage: frag_gpu <sample.frag.spv> <demote.frag.spv> <fma.frag.spv>
#import <Metal/Metal.h>

#include <spirv2air.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

constexpr int kSize = 16;     // render target width and height
constexpr int kSamples = 4;
constexpr int kTlabBuffer = 2;
constexpr int kCounterBuffer = 7;

std::vector<uint32_t> readWords(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  std::vector<uint32_t> words(f ? size_t(f.tellg()) / 4 : 0);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(words.data()), std::streamsize(words.size() * 4));
  return words;
}

NSString* const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float4 a [[user(texcoord0)]]; };
// Triangle 0 covers part of the target (partial pixels along its edges); triangle 1 covers all of it.
vertex VOut vtx(uint v [[vertex_id]], constant uint& tri [[buffer(0)]]) {
  const float2 small[3] = {float2(-0.8, -0.7), float2(0.9, -0.55), float2(-0.1, 0.9)};
  const float2 big[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
  const float av[3] = {0.0, 1.0, 5.0};
  VOut o;
  o.pos = float4(tri ? big[v] : small[v], 0.5, 1);
  o.a = float4(av[v], 0, 0, 1);
  return o;
}
struct FIn { float4 pos [[position]]; float4 a [[user(texcoord0), sample_perspective]]; };
fragment float4 ref_sample(FIn in [[stage_in]], uint sid [[sample_id]], uint mask [[sample_mask]],
                           device atomic_uint* counter [[buffer(7)]]) {
  uint bc = popcount(mask * 1015u + sid * 65537u);
  if (!simd_is_helper_thread()) atomic_fetch_add_explicit(counter, popcount(mask), memory_order_relaxed);
  return float4(float(int(sid)), float(mask), float(bc), in.a.x);
}
struct FInC { float4 pos [[position]]; float4 a [[user(texcoord0)]]; };
fragment float4 ref_fma(FInC in [[stage_in]]) {
  float x = as_type<float>(as_type<uint>(in.a.x) | 0x2A5u);  // full-width mantissa, so x*x is inexact
  float p = x * x;
  float e = x * x - p;  // contracted to one llvm.fmuladd within the expression
  return float4(e, 0.0f, e + e, p);
}
fragment float4 ref_subgroup(uint width [[threads_per_simdgroup]], uint lane [[thread_index_in_simdgroup]]) {
  return float4(float(width), float(lane), 0, 1);
}
struct DrawInput { float4 values [[user(texcoord0), flat]]; };
fragment float4 read_draw_parameters(DrawInput in [[stage_in]]) { return in.values; }
struct DualSourceOutput {
    float4 primary [[color(0), index(0)]];
    float4 secondary [[color(0), index(1)]];
};
fragment DualSourceOutput dualSource() {
    return {float4(0.25f, 0.5f, 1.0f, 1.0f), float4(1.0f, 0.5f, 0.0f, 0.5f)};
}

struct PointOutput {
  float4 position [[position]];
  float size [[point_size]];
  float clip [[clip_distance]] [1];
};
vertex PointOutput ref_point_clip(uint index [[vertex_id]]) {
  return {float4(0, 0, 0, 1), 4, {index ? -1.f : 1.f}};
}
struct PointSizeOutput { float4 position [[position]]; float size [[point_size]]; };
vertex PointSizeOutput ref_point_size(uint index [[vertex_id]]) {
  return {float4(0, 0, 0, 1), index ? 1.f : 4.f};
}
fragment float4 ref_point_fragment() { return float4(1, 0, 0, 1); }
kernel void resolve(texture2d_ms<float, access::read> t [[texture(0)]], device float4* out [[buffer(0)]],
                    uint3 gid [[thread_position_in_grid]]) {
  out[(gid.y * 16 + gid.x) * 4 + gid.z] = t.read(gid.xy, gid.z);
}
)";

bool checkDualSource(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLFunction> vertex,
                     id<MTLFunction> fragment, id<MTLBuffer> argumentBuffer) {
  if (!vertex || !fragment) return false;
  auto desc = [MTLRenderPipelineDescriptor new];
  desc.vertexFunction = vertex;
  desc.fragmentFunction = fragment;
  auto color = desc.colorAttachments[0];
  color.pixelFormat = MTLPixelFormatRGBA8Unorm;
  color.blendingEnabled = YES;
  color.sourceRGBBlendFactor = MTLBlendFactorSource1Color;
  color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSource1Color;
  color.sourceAlphaBlendFactor = MTLBlendFactorSource1Alpha;
  color.destinationAlphaBlendFactor = MTLBlendFactorZero;
  NSError* error = nil;
  auto pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
  if (!pipeline) return fprintf(stderr, "frag_gpu: dual-source pipeline: %s\n", error.description.UTF8String), false;

  auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:1 height:1 mipmapped:NO];
  td.storageMode = MTLStorageModePrivate;
  td.usage = MTLTextureUsageRenderTarget;
  auto target = [device newTextureWithDescriptor:td];
  constexpr NSUInteger rowBytes = 256;
  auto readback = [device newBufferWithLength:rowBytes options:MTLResourceStorageModeShared];
  if (!target || !readback) return false;

  auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
  pass.colorAttachments[0].texture = target;
  pass.colorAttachments[0].loadAction = MTLLoadActionClear;
  pass.colorAttachments[0].storeAction = MTLStoreActionStore;
  pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 0);
  auto commands = [queue commandBuffer];
  auto render = [commands renderCommandEncoderWithDescriptor:pass];
  [render setRenderPipelineState:pipeline];
  const uint32_t fullTriangle = 1;
  [render setVertexBytes:&fullTriangle length:sizeof(fullTriangle) atIndex:0];
  [render setFragmentBuffer:argumentBuffer offset:0 atIndex:kTlabBuffer];
  [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [render endEncoding];
  auto blit = [commands blitCommandEncoder];
  [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(1, 1, 1) toBuffer:readback destinationOffset:0
    destinationBytesPerRow:rowBytes destinationBytesPerImage:rowBytes];
  [blit endEncoding];
  [commands commit];
  [commands waitUntilCompleted];
  if (commands.error) return fprintf(stderr, "frag_gpu: dual-source draw: %s\n", commands.error.description.UTF8String), false;
  const auto actual = *static_cast<const uint32_t*>(readback.contents);
  constexpr uint32_t expected = 0x80ff4040u;
  if (actual != expected)
    return fprintf(stderr, "frag_gpu: dual-source pixel 0x%08x, expected 0x%08x\n", actual, expected), false;
  return true;
}

}  // namespace

int main(int argc, const char** argv) {
  @autoreleasepool {
    if (argc != 4 && argc != 12)
      return fprintf(stderr, "usage: frag_gpu <sample.frag.spv> <demote.frag.spv> <fma.frag.spv> [subgroup.frag.spv sample_position.frag.spv view_index.frag.spv draw_parameters.vert.spv dual_source.frag.spv vertex_outputs.vert.spv per_vertex_point_size.vert.spv fragment_float_default.spv]\n"), 2;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return fprintf(stderr, "no Metal device\n"), 1;
    if (![device supportsTextureSampleCount:kSamples]) return fprintf(stderr, "no 4x MSAA\n"), 1;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSError* error = nil;
    MTLCompileOptions* co = [MTLCompileOptions new];
  #pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  co.fastMathEnabled = NO;  // the reference contracts only inside one expression, as the translator does
#pragma clang diagnostic pop
    id<MTLLibrary> source = [device newLibraryWithSource:kSource options:co error:&error];
    if (!source) return fprintf(stderr, "MSL: %s\n", error.description.UTF8String), 1;
    auto load = [&](const char* path, const spirv2air::Options& opts = {}) -> id<MTLFunction> {
      std::vector<uint32_t> words = readWords(path);
      spirv2air::Result r = spirv2air::translate(words.data(), words.size(), opts);
      if (!r.ok()) return fprintf(stderr, "translate %s failed: %s\n", path, r.error.c_str()), nil;
      dispatch_data_t blob = dispatch_data_create(r.metallib.data(), r.metallib.size(), nullptr, nullptr);
      NSError* e = nil;
      id<MTLLibrary> lib = [device newLibraryWithData:blob error:&e];
      if (!lib) return fprintf(stderr, "newLibraryWithData: %s\n", e.description.UTF8String), nil;
      return [lib newFunctionWithName:@"main"];
    };
    id<MTLFunction> sampleFn = load(argv[1]), demoteFn = load(argv[2]), fmaFn = load(argv[3]);
    if (!sampleFn || !demoteFn || !fmaFn) return 1;

    auto pipeline = [&](id<MTLFunction> fragment, id<MTLFunction> vertex = nil,
                        bool point = false) -> id<MTLRenderPipelineState> {
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = vertex ? vertex : [source newFunctionWithName:@"vtx"];
      d.fragmentFunction = fragment;
      d.rasterSampleCount = kSamples;
      if (point) d.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
      NSError* e = nil;
      id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&e];
      if (!p) fprintf(stderr, "pipeline: %s\n", e.description.UTF8String);
      return p;
    };
    id<MTLRenderPipelineState> translated = pipeline(sampleFn);
    id<MTLRenderPipelineState> reference = pipeline([source newFunctionWithName:@"ref_sample"]);
    id<MTLRenderPipelineState> demote = pipeline(demoteFn);
    id<MTLRenderPipelineState> fmaState = pipeline(fmaFn);
    id<MTLRenderPipelineState> fmaRef = pipeline([source newFunctionWithName:@"ref_fma"]);
    if (!translated || !reference || !demote || !fmaState || !fmaRef) return 1;
    id<MTLComputePipelineState> resolve =
        [device newComputePipelineStateWithFunction:[source newFunctionWithName:@"resolve"] error:&error];

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                   width:kSize
                                                                                  height:kSize
                                                                               mipmapped:NO];
    td.textureType = MTLTextureType2DMultisample;
    td.sampleCount = kSamples;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLBuffer> tlab = [device newBufferWithLength:112 options:MTLResourceStorageModeShared];

    struct DrawParameters {
      bool indexed;
      NSInteger baseVertex;
      NSUInteger baseInstance;
    };
    struct Run {
      std::vector<float> texels;  // [pixel][sample][4]
      uint32_t counter = 0;
    };
    // Draw a triangle or point and read back each sample.
    auto draw = [&](id<MTLRenderPipelineState> state, uint32_t tri, Run& run,
                    const DrawParameters* params = nullptr, bool point = false) {
      id<MTLBuffer> indexBuffer = nil;
      if (params && params->indexed) {
        const uint16_t indices[] = {6, 7, 8};
        indexBuffer = [device newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
        if (!indexBuffer) return false;
      }
      id<MTLTexture> target = [device newTextureWithDescriptor:td];
      id<MTLBuffer> counter = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
      memset(counter.contents, 0, 4);
      id<MTLBuffer> out = [device newBufferWithLength:kSize * kSize * kSamples * 16 options:MTLResourceStorageModeShared];
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
      pass.colorAttachments[0].texture = target;
      pass.colorAttachments[0].loadAction = MTLLoadActionClear;
      pass.colorAttachments[0].clearColor = MTLClearColorMake(-1, -1, -1, -1);
      pass.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
      [enc setRenderPipelineState:state];
      [enc setVertexBytes:&tri length:4 atIndex:0];
      [enc setFragmentBuffer:tlab offset:0 atIndex:kTlabBuffer];
      [enc setFragmentBuffer:counter offset:0 atIndex:kCounterBuffer];
      if (params) {
        [enc setVertexBuffer:tlab offset:0 atIndex:kTlabBuffer];
        if (params->indexed) {
          [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                         indexBuffer:indexBuffer indexBufferOffset:0 instanceCount:1
                          baseVertex:params->baseVertex baseInstance:params->baseInstance];
        } else {
          [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:NSUInteger(params->baseVertex) vertexCount:3
                 instanceCount:1 baseInstance:params->baseInstance];
        }
      } else if (point) {
        [enc setVertexBuffer:tlab offset:0 atIndex:kTlabBuffer];
        [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:tri vertexCount:1];
      } else {
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      }
      [enc endEncoding];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      [ce setComputePipelineState:resolve];
      [ce setTexture:target atIndex:0];
      [ce setBuffer:out offset:0 atIndex:0];
      [ce dispatchThreads:MTLSizeMake(kSize, kSize, kSamples) threadsPerThreadgroup:MTLSizeMake(4, 4, kSamples)];
      [ce endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return fprintf(stderr, "command buffer: %s\n", cb.error.description.UTF8String), false;
      run.texels.assign(static_cast<float*>(out.contents), static_cast<float*>(out.contents) + kSize * kSize * kSamples * 4);
      memcpy(&run.counter, counter.contents, 4);
      return true;
    };

    int failures = 0;
    for (uint32_t tri = 0; tri < 2; ++tri) {
      Run got, want;
      if (!draw(translated, tri, got) || !draw(reference, tri, want)) return 1;
      int diff = 0, covered = 0, sampleIds = 0;
      for (size_t i = 0; i < got.texels.size(); i += 4) {
        bool same = memcmp(&got.texels[i], &want.texels[i], 16) == 0;
        if (!same && ++diff <= 5)
          fprintf(stderr, "FAIL tri %u texel %zu: got (%g %g %g %g) want (%g %g %g %g)\n", tri, i / 4, got.texels[i],
                  got.texels[i + 1], got.texels[i + 2], got.texels[i + 3], want.texels[i], want.texels[i + 1],
                  want.texels[i + 2], want.texels[i + 3]);
        if (want.texels[i] >= 0) {
          ++covered;
          sampleIds += got.texels[i] == float((i / 4) % kSamples);
        }
      }
      // Per-sample shading: one sample per invocation, so SampleID is the sample's index (the mask is compared with the
      // reference above).
      if (sampleIds != covered) {
        fprintf(stderr, "FAIL tri %u: %d covered samples, %d with the sample id of their slot\n", tri, covered, sampleIds);
        ++failures;
      }
      if (got.counter != want.counter || !got.counter) {
        fprintf(stderr, "FAIL tri %u: counter %u, reference %u\n", tri, got.counter, want.counter);
        ++failures;
      }
      if (diff) ++failures;
      printf("frag_gpu: triangle %u: %d covered samples, %d differ from the reference, counter %u (reference %u)\n", tri,
             covered, diff, got.counter, want.counter);
    }

    // demote.frag over the whole target: sample 1 of each pixel is demoted and is then a helper invocation, every
    // other sample is not, so the counter is the number of pixels and sample 1 keeps the clear value.
    Run d;
    if (!draw(demote, 1, d)) return 1;
    int wrongSamples = 0;
    for (size_t i = 0; i < d.texels.size(); i += 4) wrongSamples += (d.texels[i] == 1.0f) != ((i / 4) % kSamples != 1);
    printf("frag_gpu: demote: counter %u (want %d), %d wrong samples\n", d.counter, kSize * kSize, wrongSamples);
    if (d.counter != kSize * kSize || wrongSamples) ++failures;

    // fma.frag over the whole target: bit-identical to the MSL reference (scalar and vector contraction), and the
    // NoContraction pair gives exactly 0.
    Run g, w;
    if (!draw(fmaState, 1, g) || !draw(fmaRef, 1, w)) return 1;
    int fmaDiff = 0, strictBad = 0, fusedNonzero = 0;
    for (size_t i = 0; i < g.texels.size(); i += 4) {
      fmaDiff += memcmp(&g.texels[i], &w.texels[i], 16) != 0 || g.texels[i + 1] != 0.0f;
      strictBad += g.texels[i + 1] != 0.0f;
      fusedNonzero += g.texels[i] != 0.0f && g.texels[i] != -1.0f;
    }
    printf("frag_gpu: fma: %d samples differ from the MSL reference, %d strict results not 0 (%d contracted results nonzero)\n",
           fmaDiff, strictBad, fusedNonzero);
    if (fmaDiff || strictBad) ++failures;

    if (argc == 12) {
      id<MTLFunction> fn = load(argv[4]);
      if (!fn) return 1;
      id<MTLRenderPipelineState> subgroup = pipeline(fn);
      id<MTLRenderPipelineState> subgroupRef = pipeline([source newFunctionWithName:@"ref_subgroup"]);
      Run got, want;
      if (!subgroup || !subgroupRef || !draw(subgroup, 1, got) || !draw(subgroupRef, 1, want)) return 1;
      bool multipleLanes = false;
      int wrong = 0;
      for (size_t i = 0; i < got.texels.size(); i += 4) {
        const float width = got.texels[i], lane = got.texels[i + 1];
        wrong += !(width > 0 && width == want.texels[i] && lane >= 0 && lane < width);
        multipleLanes |= lane != got.texels[1];
      }
      if (wrong || !multipleLanes)
        fprintf(stderr, "frag_gpu: subgroup builtins: %d invalid samples, multiple lanes = %d\n", wrong, multipleLanes);
      failures += wrong || !multipleLanes;
    }

    if (argc == 12) {
      id<MTLFunction> samplePosition = load(argv[5]);
      id<MTLRenderPipelineState> state = samplePosition ? pipeline(samplePosition) : nil;
      Run sampleRun;
      if (!state || !draw(state, 1, sampleRun)) return 1;
      std::array<MTLSamplePosition, kSamples> positions{};
      [device getDefaultSamplePositions:positions.data() count:positions.size()];
      for (size_t i = 0; i < sampleRun.texels.size(); i += 4) {
        const auto& pos = positions[(i / 4) % kSamples];
        if (sampleRun.texels[i] != pos.x || sampleRun.texels[i + 1] != pos.y ||
            sampleRun.texels[i + 2] != pos.x || sampleRun.texels[i + 3] != pos.y)
          return fprintf(stderr, "frag_gpu: incorrect sample position at sample %zu\n", i / 4), 1;
      }

      auto matchesColor = [](const Run& run, const std::array<float, 4>& expected) {
        for (size_t i = 0; i < run.texels.size(); i += 4)
          if (memcmp(&run.texels[i], expected.data(), 4 * sizeof(float))) return false;
        return true;
      };
      id<MTLFunction> view = load(argv[6]);
      id<MTLRenderPipelineState> viewPipeline = view ? pipeline(view) : nil;
      Run viewRendered;
      if (!viewPipeline || !draw(viewPipeline, 1, viewRendered) ||
          !matchesColor(viewRendered, {1, 0, 13, 1}))
        return fprintf(stderr, "frag_gpu: expected zero for the single-view ViewIndex\\n"), 1;

      id<MTLFunction> readDraw = [source newFunctionWithName:@"read_draw_parameters"];
      if (!readDraw) return 1;
      const std::array<DrawParameters, 2> draws{{{false, 6, 5}, {true, -3, 11}}};
      for (bool relative : {false, true}) {
        spirv2air::Options options;
        options.vertexIndexRelativeToBase = relative;
        id<MTLFunction> vertex = load(argv[7], options);
        id<MTLRenderPipelineState> drawPipeline = vertex ? pipeline(readDraw, vertex) : nil;
        Run rendered;
        if (!drawPipeline || !draw(drawPipeline, 1, rendered, &draws[0]) ||
            !matchesColor(rendered, {relative ? 0.f : 2.f, 5, 6, 5}) ||
            !draw(drawPipeline, 1, rendered, &draws[1]) ||
            !matchesColor(rendered, {relative ? 2.f : 1.f, 11, -3, 11}))
          return fprintf(stderr, "frag_gpu: incorrect draw parameter result (relative = %d)\n", relative), 1;
      }
    }

    if (argc == 12) {
      id<MTLFunction> vertex = [source newFunctionWithName:@"vtx"];
      if (!checkDualSource(device, queue, vertex, [source newFunctionWithName:@"dualSource"], tlab)) return 1;
      for (bool direct : {false, true}) {
        spirv2air::Options options;
        options.graphicsBindingMode = direct ? spirv2air::GraphicsBindingMode::DirectFragmentResources
                                                 : spirv2air::GraphicsBindingMode::ArgumentBuffers;
        if (!checkDualSource(device, queue, vertex, load(argv[8], options), tlab)) return 1;
      }
    }

    if (argc == 12) {
      id<MTLFunction> color = [source newFunctionWithName:@"ref_point_fragment"];
      if (!color) return 1;
      spirv2air::Options options;
      options.vertexIndexRelativeToBase = false;
      const std::array<NSString*, 2> references{@"ref_point_clip", @"ref_point_size"};
      for (size_t i = 0; i < references.size(); ++i) {
        id<MTLFunction> fn = load(argv[9 + i], options);
        id<MTLFunction> ref = [source newFunctionWithName:references[i]];
        if (!fn || !ref) return 1;
        auto generated = pipeline(color, fn, true);
        auto expected = pipeline(color, ref, true);
        if (!generated || !expected) return 1;
        std::array<unsigned, 2> covered{};
        for (uint32_t vertex = 0; vertex < covered.size(); ++vertex) {
          Run got, want;
          if (!draw(generated, vertex, got, nullptr, true) ||
              !draw(expected, vertex, want, nullptr, true) || got.texels != want.texels)
            return fprintf(stderr, "frag_gpu: point output fixture %zu differs at vertex %u\n", i, vertex), 1;
          for (size_t sample = 0; sample < got.texels.size(); sample += 4)
            covered[vertex] += got.texels[sample] == 1.0f;
        }
        if (!covered[0] || covered[1] >= covered[0] || (i == 0 && covered[1]) || (i == 1 && !covered[1]))
          return fprintf(stderr, "frag_gpu: point fixture %zu covered %u and %u samples\n",
                         i, covered[0], covered[1]), 1;
      }
    }

    if (argc == 12) {
      id<MTLFunction> function = load(argv[11]);
      auto state = function ? pipeline(function) : nil;
      Run run;
      if (!state || !draw(state, 1, run)) return 1;
      for (size_t i = 0; i < run.texels.size(); i += 4)
        if (run.texels[i] != 1.f)
          return fprintf(stderr, "frag_gpu: precise sin lost the sign of zero at sample %zu\n", i / 4), 1;
    }
    return failures ? 1 : 0;
  }
}

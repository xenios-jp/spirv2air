// GPU verification of direct-binding extensions:
// 1. GLCompute OpImageWrite to texture2d_array<uint>, texture2d_array<float>, and texture2d<uint>.
// 2. Direct-binding Fragment shader with OpImageFetch + BufferBlock + PushConstant -> FragDepth + FragStencilRefEXT.
// 3. Direct-binding Fragment shader with StorageClassPrivate + Float16 half4 bit-exact color output.
#import <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <spirv2air.h>
#include <vector>

static std::vector<uint32_t> readWords(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  std::vector<uint32_t> words(file ? size_t(file.tellg()) / 4 : 0);
  if (words.size() < 5) return {};
  file.seekg(0);
  file.read(reinterpret_cast<char*>(words.data()), words.size() * 4);
  return words;
}

static id<MTLLibrary> compileSpirv(id<MTLDevice> device, const char* path, const spirv2air::Options& options) {
  auto words = readWords(path);
  if (words.empty()) {
    std::fprintf(stderr, "cannot read %s\n", path);
    return nil;
  }
  auto result = spirv2air::translate(words.data(), words.size(), options);
  if (!result.ok()) {
    std::fprintf(stderr, "spirv2air(%s): %s\n", path, result.error.c_str());
    return nil;
  }
  dispatch_data_t blob = dispatch_data_create(result.metallib.data(), result.metallib.size(), nullptr, nullptr);
  NSError* error = nil;
  id<MTLLibrary> lib = [device newLibraryWithData:blob error:&error];
  if (!lib) {
    std::fprintf(stderr, "newLibraryWithData(%s): %s\n", path, error.description.UTF8String);
    return nil;
  }
  return lib;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc != 8) return 2;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return 77;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSError* error = nil;

    // ---- Test 1: GLCompute OpImageWrite
    {
      spirv2air::Options opts;
      opts.bindings = {
          {0, 0, 0, 0},
          {0, 1, 0, 1},
          {0, 2, 0, 2},
      };
      id<MTLLibrary> lib = compileSpirv(device, argv[1], opts);
      if (!lib) return 1;
      id<MTLComputePipelineState> pipe =
          [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"main"] error:&error];
      if (!pipe) return std::fprintf(stderr, "compute pipe: %s\n", error.description.UTF8String), 1;

      MTLTextureDescriptor* d_uarr = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Uint
                                                                                        width:4
                                                                                       height:4
                                                                                    mipmapped:NO];
      d_uarr.textureType = MTLTextureType2DArray;
      d_uarr.arrayLength = 2;
      d_uarr.usage = MTLTextureUsageShaderWrite;
      d_uarr.storageMode = MTLStorageModeShared;
      id<MTLTexture> t_uarr = [device newTextureWithDescriptor:d_uarr];

      MTLTextureDescriptor* d_farr = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                        width:4
                                                                                       height:4
                                                                                    mipmapped:NO];
      d_farr.textureType = MTLTextureType2DArray;
      d_farr.arrayLength = 2;
      d_farr.usage = MTLTextureUsageShaderWrite;
      d_farr.storageMode = MTLStorageModeShared;
      id<MTLTexture> t_farr = [device newTextureWithDescriptor:d_farr];

      MTLTextureDescriptor* d_u2d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                       width:4
                                                                                      height:4
                                                                                   mipmapped:NO];
      d_u2d.usage = MTLTextureUsageShaderWrite;
      d_u2d.storageMode = MTLStorageModeShared;
      id<MTLTexture> t_u2d = [device newTextureWithDescriptor:d_u2d];

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setTexture:t_uarr atIndex:0];
      [enc setTexture:t_farr atIndex:1];
      [enc setTexture:t_u2d atIndex:2];
      [enc dispatchThreads:MTLSizeMake(4, 4, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return std::fprintf(stderr, "image_write cb: %s\n", cb.error.description.UTF8String), 1;

      uint32_t uarr[4 * 4 * 2] = {};
      float farr[4 * 4] = {};
      uint32_t u2d[4 * 4] = {};
      [t_uarr getBytes:uarr bytesPerRow:4 * 8 bytesPerImage:4 * 4 * 8 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:1];
      [t_farr getBytes:farr bytesPerRow:4 * 4 bytesPerImage:4 * 4 * 4 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:1];
      [t_u2d getBytes:u2d bytesPerRow:4 * 4 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0];
      for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
          uint32_t idx = y * 4 + x;
          if (uarr[idx * 2] != x + 10 || uarr[idx * 2 + 1] != y + 100)
            return std::fprintf(stderr, "uarr(%u,%u) = (%u,%u)\n", x, y, uarr[idx * 2], uarr[idx * 2 + 1]), 1;
          float exp_f = float(x + y) * 0.25f;
          if (farr[idx] != exp_f) return std::fprintf(stderr, "farr(%u,%u) = %g != %g\n", x, y, farr[idx], exp_f), 1;
          if (u2d[idx] != x + 10 + y + 100)
            return std::fprintf(stderr, "u2d(%u,%u) = %u\n", x, y, u2d[idx]), 1;
        }
      }
    }

    // Shared fullscreen vertex shader.
    NSString* vs_src = @R"(
      #include <metal_stdlib>
      using namespace metal;
      vertex float4 fs_vs(uint vid [[vertex_id]]) {
        const float2 xy[3] = {float2(-1,-1), float2(3,-1), float2(-1,3)};
        return float4(xy[vid], 0, 1);
      }
    )";
    id<MTLLibrary> vs_lib = [device newLibraryWithSource:vs_src options:nil error:&error];
    if (!vs_lib) return std::fprintf(stderr, "vs: %s\n", error.description.UTF8String), 1;
    id<MTLFunction> vs_fn = [vs_lib newFunctionWithName:@"fs_vs"];

    // ---- Test 2: Direct-binding Fragment with FragDepth + FragStencilRefEXT
    {
      spirv2air::Options opts;
      opts.graphicsBindingMode = spirv2air::GraphicsBindingMode::DirectFragmentResources;
      opts.pushConstantBuffer = 0;
      opts.bindings = {
          {0, 0, 1, 0},
          {1, 0, 0, 2},
      };
      id<MTLLibrary> lib = compileSpirv(device, argv[2], opts);
      if (!lib) return 1;

      MTLRenderPipelineDescriptor* pdesc = [MTLRenderPipelineDescriptor new];
      pdesc.vertexFunction = vs_fn;
      pdesc.fragmentFunction = [lib newFunctionWithName:@"main"];
      pdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
      pdesc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
      id<MTLRenderPipelineState> pipe = [device newRenderPipelineStateWithDescriptor:pdesc error:&error];
      if (!pipe) return std::fprintf(stderr, "stencil pipe: %s\n", error.description.UTF8String), 1;

      MTLDepthStencilDescriptor* ds_desc = [MTLDepthStencilDescriptor new];
      ds_desc.depthCompareFunction = MTLCompareFunctionAlways;
      ds_desc.depthWriteEnabled = YES;
      MTLStencilDescriptor* st = [MTLStencilDescriptor new];
      st.stencilCompareFunction = MTLCompareFunctionAlways;
      st.depthStencilPassOperation = MTLStencilOperationReplace;
      st.writeMask = 0xFF;
      ds_desc.frontFaceStencil = st;
      ds_desc.backFaceStencil = st;
      id<MTLDepthStencilState> ds_state = [device newDepthStencilStateWithDescriptor:ds_desc];

      MTLTextureDescriptor* src_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                          width:4
                                                                                         height:4
                                                                                      mipmapped:NO];
      src_desc.usage = MTLTextureUsageShaderRead;
      src_desc.storageMode = MTLStorageModeShared;
      id<MTLTexture> src_tex = [device newTextureWithDescriptor:src_desc];
      uint32_t src_data[16];
      for (uint32_t i = 0; i < 16; ++i) src_data[i] = i * 3 + 1;
      [src_tex replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:src_data bytesPerRow:16];

      id<MTLBuffer> buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
      uint32_t* bptr = static_cast<uint32_t*>(buf.contents);
      for (uint32_t i = 0; i < 16; ++i) bptr[i] = 20 + i;

      MTLTextureDescriptor* ds_tex_desc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                             width:4
                                                            height:4
                                                         mipmapped:NO];
      ds_tex_desc.usage = MTLTextureUsageRenderTarget;
      ds_tex_desc.storageMode = MTLStorageModePrivate;
      id<MTLTexture> ds_tex = [device newTextureWithDescriptor:ds_tex_desc];

      id<MTLBuffer> stencil_out = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
      id<MTLBuffer> depth_out = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];

      uint32_t pc[4] = {7, 0, 0, 0};
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.depthAttachment.texture = ds_tex;
      rp.depthAttachment.loadAction = MTLLoadActionClear;
      rp.depthAttachment.storeAction = MTLStoreActionStore;
      rp.depthAttachment.clearDepth = 0.0;
      rp.stencilAttachment.texture = ds_tex;
      rp.stencilAttachment.loadAction = MTLLoadActionClear;
      rp.stencilAttachment.storeAction = MTLStoreActionStore;
      rp.stencilAttachment.clearStencil = 0;

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
      [enc setRenderPipelineState:pipe];
      [enc setDepthStencilState:ds_state];
      [enc setFragmentBytes:pc length:sizeof(pc) atIndex:0];
      [enc setFragmentBuffer:buf offset:0 atIndex:1];
      [enc setFragmentTexture:src_tex atIndex:2];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [enc endEncoding];

      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromTexture:ds_tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(4, 4, 1) toBuffer:depth_out destinationOffset:0
           destinationBytesPerRow:16 destinationBytesPerImage:64 options:MTLBlitOptionDepthFromDepthStencil];
      [blit copyFromTexture:ds_tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(4, 4, 1) toBuffer:stencil_out destinationOffset:0
           destinationBytesPerRow:4 destinationBytesPerImage:16 options:MTLBlitOptionStencilFromDepthStencil];
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return std::fprintf(stderr, "stencil cb: %s\n", cb.error.description.UTF8String), 1;

      const float* depths = static_cast<const float*>(depth_out.contents);
      const uint8_t* stencils = static_cast<const uint8_t*>(stencil_out.contents);
      for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
          uint32_t idx = y * 4 + x;
          float exp_d = (float(x) + 0.5f) * 0.0625f;
          uint8_t exp_s = uint8_t((src_data[idx] + bptr[x + y] + pc[0]) & 0xFFu);
          if (std::fabs(depths[idx] - exp_d) > 1e-5f)
            return std::fprintf(stderr, "depth(%u,%u) = %g != %g\n", x, y, depths[idx], exp_d), 1;
          if (stencils[idx] != exp_s)
            return std::fprintf(stderr, "stencil(%u,%u) = %u != %u\n", x, y, stencils[idx], exp_s), 1;
        }
      }
    }

    // ---- Test 3: Direct-binding Fragment with Float16 half4 bit-exact color output
    {
      spirv2air::Options opts;
      opts.graphicsBindingMode = spirv2air::GraphicsBindingMode::DirectFragmentResources;
      opts.pushConstantBuffer = 0;
      id<MTLLibrary> lib = compileSpirv(device, argv[3], opts);
      if (!lib) return 1;

      MTLRenderPipelineDescriptor* pdesc = [MTLRenderPipelineDescriptor new];
      pdesc.vertexFunction = vs_fn;
      pdesc.fragmentFunction = [lib newFunctionWithName:@"main"];
      pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
      id<MTLRenderPipelineState> pipe = [device newRenderPipelineStateWithDescriptor:pdesc error:&error];
      if (!pipe) return std::fprintf(stderr, "half pipe: %s\n", error.description.UTF8String), 1;

      MTLTextureDescriptor* rt_desc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                             width:2
                                                            height:2
                                                         mipmapped:NO];
      rt_desc.usage = MTLTextureUsageRenderTarget;
      rt_desc.storageMode = MTLStorageModeShared;
      id<MTLTexture> rt = [device newTextureWithDescriptor:rt_desc];

      // 1.0h, -2.5h, 0x0001 (smallest positive subnormal), 0x8000 (-0.0h)
      uint32_t pc[4] = {0x3C00u, 0xC100u, 0x0001u, 0x8000u};
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = rt;
      rp.colorAttachments[0].loadAction = MTLLoadActionClear;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
      [enc setRenderPipelineState:pipe];
      [enc setFragmentBytes:pc length:sizeof(pc) atIndex:0];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return std::fprintf(stderr, "half cb: %s\n", cb.error.description.UTF8String), 1;

      uint16_t pixels[4 * 4] = {};
      [rt getBytes:pixels bytesPerRow:2 * 8 fromRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0];
      for (uint32_t p = 0; p < 4; ++p) {
        for (uint32_t c = 0; c < 4; ++c) {
          if (pixels[p * 4 + c] != uint16_t(pc[c]))
            return std::fprintf(stderr, "half pixel %u ch %u = 0x%04X != 0x%04X\n", p, c, pixels[p * 4 + c], pc[c]), 1;
        }
      }
    }

    // Perform the exchange in one fragment, then read back the old value and the updated buffer.
    {
      spirv2air::Options opts;
      opts.graphicsBindingMode = spirv2air::GraphicsBindingMode::DirectFragmentResources;
      opts.bindings = {{0, 0, 0}};
      id<MTLLibrary> lib = compileSpirv(device, argv[4], opts);
      if (!lib) return 1;

      MTLRenderPipelineDescriptor* pdesc = [MTLRenderPipelineDescriptor new];
      pdesc.vertexFunction = vs_fn;
      pdesc.fragmentFunction = [lib newFunctionWithName:@"main"];
      pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      id<MTLRenderPipelineState> pipe = [device newRenderPipelineStateWithDescriptor:pdesc error:&error];
      if (!pipe) return std::fprintf(stderr, "exchange pipe: %s\n", error.description.UTF8String), 1;

      const uint32_t initial[] = {37, 0};
      id<MTLBuffer> state = [device newBufferWithBytes:initial length:sizeof(initial) options:MTLResourceStorageModeShared];
      MTLTextureDescriptor* rtDesc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                             width:1 height:1 mipmapped:NO];
      rtDesc.usage = MTLTextureUsageRenderTarget;
      id<MTLTexture> rt = [device newTextureWithDescriptor:rtDesc];
      if (!state || !rt) return 1;

      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = rt;
      rp.colorAttachments[0].loadAction = MTLLoadActionClear;
      rp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
      [enc setRenderPipelineState:pipe];
      [enc setFragmentBuffer:state offset:0 atIndex:0];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return std::fprintf(stderr, "exchange cb: %s\n", cb.error.description.UTF8String), 1;

      const auto* result = static_cast<const uint32_t*>(state.contents);
      if (result[0] != 91 || result[1] != initial[0])
        return std::fprintf(stderr, "atomic exchange: stored %u and returned %u\n", result[0], result[1]), 1;
    }

    // Plain Fwidth checks the sum of the absolute derivatives. The explicit derivatives use x*y to distinguish adjacent pixel slopes.
    for (int fixture = 5; fixture < argc - 1; ++fixture) {
      spirv2air::Options opts;
      opts.graphicsBindingMode = spirv2air::GraphicsBindingMode::DirectFragmentResources;
      id<MTLLibrary> lib = compileSpirv(device, argv[fixture], opts);
      if (!lib) return 1;

      MTLRenderPipelineDescriptor* pdesc = [MTLRenderPipelineDescriptor new];
      pdesc.vertexFunction = vs_fn;
      pdesc.fragmentFunction = [lib newFunctionWithName:@"main"];
      pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
      id<MTLRenderPipelineState> pipe = [device newRenderPipelineStateWithDescriptor:pdesc error:&error];
      if (!pipe) return std::fprintf(stderr, "fwidth pipe: %s\n", error.description.UTF8String), 1;

      constexpr unsigned size = 4;
      MTLTextureDescriptor* rtDesc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                             width:size height:size mipmapped:NO];
      rtDesc.usage = MTLTextureUsageRenderTarget;
      rtDesc.storageMode = MTLStorageModeShared;
      id<MTLTexture> rt = [device newTextureWithDescriptor:rtDesc];
      if (!rt) return 1;

      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = rt;
      rp.colorAttachments[0].loadAction = MTLLoadActionClear;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
      [enc setRenderPipelineState:pipe];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return std::fprintf(stderr, "fwidth cb: %s\n", cb.error.description.UTF8String), 1;

      constexpr float implicit[] = {5.f, 2.f, 3.f, 2.f};
      float pixels[size * size][4] = {};
      [rt getBytes:pixels bytesPerRow:size * sizeof(pixels[0])
          fromRegion:MTLRegionMake2D(0, 0, size, size) mipmapLevel:0];
      for (unsigned p = 0; p < size * size; ++p) {
        const unsigned column = p % size, row = p / size;
        const float x = float(column) + 0.5f, y = float(row) + 0.5f;
        const float coarse = float((column & ~1u) + (row & ~1u)) + 1.f;
        const float controlled[] = {y, x, x + y, 2.f * coarse};
        const float* expected = fixture == 5 ? implicit : controlled;
        for (unsigned c = 0; c < 4; ++c) {
          if (pixels[p][c] != expected[c])
            return std::fprintf(stderr, "%s pixel %u channel %u: %g != %g\n",
                                argv[fixture], p, c, pixels[p][c], expected[c]), 1;
        }
      }
    }

    // Bind the first element of the 10-slot array and a separate texture at the next slot.
    {
      MTLTextureDescriptor* inputDesc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                             width:1 height:1 mipmapped:NO];
      inputDesc.usage = MTLTextureUsageShaderRead;
      inputDesc.storageMode = MTLStorageModeShared;
      id<MTLTexture> first = [device newTextureWithDescriptor:inputDesc];
      id<MTLTexture> next = [device newTextureWithDescriptor:inputDesc];
      inputDesc.usage = MTLTextureUsageRenderTarget;
      id<MTLTexture> target = [device newTextureWithDescriptor:inputDesc];
      id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
      if (!first || !next || !target || !sampler) return 1;
      const auto pixel = MTLRegionMake2D(0, 0, 1, 1);
      const uint8_t red[] = {255, 0, 0, 0}, green[] = {0, 255, 0, 255};
      [first replaceRegion:pixel mipmapLevel:0 withBytes:red bytesPerRow:sizeof(red)];
      [next replaceRegion:pixel mipmapLevel:0 withBytes:green bytesPerRow:sizeof(green)];

      for (uint16_t minOS : {10, 14}) {
        spirv2air::Options opts;
        opts.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
        opts.minOsMajor = minOS;
        opts.minOsMinor = minOS == 10 ? 15 : 0;
        opts.bindings = {{0, 0}, {0, 1, 0, 10}, {1, 0}};
        id<MTLLibrary> lib = compileSpirv(device, argv[7], opts);
        if (!lib) return 1;

        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = vs_fn;
        desc.fragmentFunction = [lib newFunctionWithName:@"main"];
        desc.colorAttachments[0].pixelFormat = target.pixelFormat;
        id<MTLRenderPipelineState> pipe = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        if (!pipe) return std::fprintf(stderr, "texture array pipeline: %s\n", error.description.UTF8String), 1;

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:pipe];
        [encoder setFragmentTexture:first atIndex:0];
        [encoder setFragmentTexture:next atIndex:10];
        [encoder setFragmentSamplerState:sampler atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.error)
          return std::fprintf(stderr, "texture array draw: %s\n", commands.error.description.UTF8String), 1;

        uint8_t actual[4] = {};
        const uint8_t expected[] = {255, 255, 0, 255};
        [target getBytes:actual bytesPerRow:sizeof(actual) fromRegion:pixel mipmapLevel:0];
        if (std::memcmp(actual, expected, sizeof(actual)) != 0)
          return std::fprintf(stderr, "texture array pixel: %u %u %u %u\n",
                              actual[0], actual[1], actual[2], actual[3]), 1;
      }
    }

    std::puts("PASS: image_write + direct_stencil + direct_half + fragment_atomic_exchange + fragment_fwidth + fragment_derivative_controls + descriptor_texture_array");
    return 0;
  }
}

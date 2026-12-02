// Compare translated shaders against libraries built with Apple's offline Metal tools.
#import <Metal/Metal.h>

#include <spirv2air.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <string_view>
#include <vector>

namespace {

struct Context {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> reference;
  spirv2air::Options options;
};

id<MTLLibrary> translate(const Context& c, const char* file, const spirv2air::Options& options,
                         std::array<uint32_t, 3>* workgroupSize = nullptr) {
  std::ifstream stream(file, std::ios::binary | std::ios::ate);
  const auto length = stream.tellg();
  if (length < 20 || length % 4) return fprintf(stderr, "Cannot read SPIR-V: %s\n", file), nil;
  std::vector<uint32_t> words(static_cast<size_t>(length) / 4);
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char*>(words.data()), length))
    return fprintf(stderr, "Cannot read SPIR-V: %s\n", file), nil;
  auto result = spirv2air::translate(words.data(), words.size(), options);
  if (!result.ok()) return fprintf(stderr, "%s: %s\n", file, result.error.c_str()), nil;
  if (workgroupSize) *workgroupSize = result.workgroupSize;
  dispatch_data_t data = dispatch_data_create(result.metallib.data(), result.metallib.size(), nullptr, nullptr);
  NSError* error = nil;
  id<MTLLibrary> library = [c.device newLibraryWithData:data error:&error];
  if (!library) fprintf(stderr, "%s: %s\n", file, error.localizedDescription.UTF8String);
  return library;
}

id<MTLComputePipelineState> computePipeline(const Context& c, id<MTLFunction> function) {
  if (!function) return fprintf(stderr, "Missing compute function\n"), nil;
  NSError* error = nil;
  id<MTLComputePipelineState> pipeline = [c.device newComputePipelineStateWithFunction:function error:&error];
  if (!pipeline) fprintf(stderr, "Compute pipeline: %s\n", error.localizedDescription.UTF8String);
  return pipeline;
}

bool complete(id<MTLCommandBuffer> commands) {
  [commands commit];
  [commands waitUntilCompleted];
  if (commands.status == MTLCommandBufferStatusCompleted) return true;
  fprintf(stderr, "GPU commands did not complete: %s\n", commands.error.localizedDescription.UTF8String);
  return false;
}

bool compare(const uint32_t* actual, const uint32_t* expected, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (actual[i] != expected[i]) {
      fprintf(stderr, "GPU readback word %zu: spirv2air = %#x, Apple = %#x\n", i, actual[i], expected[i]);
      return false;
    }
  }
  return true;
}

bool control(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{1, 2, 5}, {0, 7, 3}};
  constexpr unsigned width = 8, groups = 4, count = width * groups;
  std::array<uint32_t, 3> size{};
  auto library = translate(c, file, options, &size);
  if (!library) return false;
  if (size != std::array<uint32_t, 3>{width, 1, 1})
    return fprintf(stderr, "Unexpected workgroup size: %u x %u x %u\n", size[0], size[1], size[2]), false;
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"control"]);
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;

  std::array<uint32_t, count> values;
  for (unsigned i = 0; i < count; ++i) values[i] = (i * 13u) ^ ((i & 3u) << 29);
  const auto input = [c.device newBufferWithBytes:values.data() length:sizeof(values) options:MTLResourceStorageModeShared];
  auto run = [&](id<MTLComputePipelineState> pipeline) -> id<MTLBuffer> {
    auto result = [c.device newBufferWithLength:sizeof(values) options:MTLResourceStorageModeShared];
    if (!input || !result) return fprintf(stderr, "Cannot allocate control buffers\n"), nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:input offset:0 atIndex:5];
    [encoder setBuffer:result offset:0 atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? result : nil;
  };
  const auto expected = run(reference), actual = run(translated);
  const bool equal = expected && actual && compare(static_cast<const uint32_t*>(actual.contents),
                                                   static_cast<const uint32_t*>(expected.contents), count);
  if (equal) printf("Control flow and workgroup memory: %u matching output words\n", count);
  return equal;
}

bool privateFences(const Context& c, const char* file) {
  auto options = c.options;
  options.entryPoint = "privateFences";
  std::array<uint32_t, 3> size{};
  const auto library = translate(c, file, options, &size);
  if (!library || size != std::array<uint32_t, 3>{4, 1, 1}) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"privateFences"]);
  const auto air = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !air) return false;

  auto run = [&](id<MTLComputePipelineState> pipeline) {
    constexpr uint32_t zero = 0;
    const auto marker = [c.device newBufferWithBytes:&zero length:sizeof(zero) options:MTLResourceStorageModeShared];
    if (!marker) return false;
    auto commands = [c.queue commandBuffer];
    auto compute = [commands computeCommandEncoder];
    [compute setComputePipelineState:pipeline];
    [compute dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [compute endEncoding];
    auto blit = [commands blitCommandEncoder];
    [blit fillBuffer:marker range:NSMakeRange(0, sizeof(zero)) value:0x5a];
    [blit endEncoding];
    return complete(commands) && *static_cast<const uint32_t*>(marker.contents) == 0x5a5a5a5a;
  };

  if (!run(reference) || !run(air)) return fprintf(stderr, "Private-fence dispatch did not complete\n"), false;
  printf("Resource-free dispatch: both kernels completed and the subsequent GPU marker was readable\n");
  return true;
}

bool compareFourWorkgroups(const Context& c, const char* file, const char* entry, NSString* referenceName) {
  auto options = c.options;
  options.entryPoint = entry;
  options.bindings = {{0, 0, 0}};
  std::array<uint32_t, 3> size{};
  const auto library = translate(c, file, options, &size);
  if (!library || size != std::array<uint32_t, 3>{1, 1, 1}) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:referenceName]);
  const auto air = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !air) return false;

  const std::array<uint32_t, 4> expected{37, 38, 39, 40};
  auto run = [&](id<MTLComputePipelineState> pipeline) -> id<MTLBuffer> {
    const auto output = [c.device newBufferWithLength:sizeof(expected) options:MTLResourceStorageModeShared];
    if (!output) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(expected.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? output : nil;
  };
  const auto msl = run(reference);
  const auto generated = run(air);
  if (!msl || !generated ||
      !compare(static_cast<const uint32_t*>(msl.contents), expected.data(), expected.size()) ||
      !compare(static_cast<const uint32_t*>(generated.contents), expected.data(), expected.size())) return false;
  printf("%s: matching output from four workgroups\n", referenceName.UTF8String);
  return true;
}

bool aggregate(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 6, 3}};
  auto library = translate(c, file, options);
  if (!library) return false;
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"aggregate"]);
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;
  constexpr unsigned count = 4 * 40;
  std::array<uint32_t, count> initial;
  initial.fill(0x5a5a5a5a);
  auto run = [&](id<MTLComputePipelineState> pipeline) -> id<MTLBuffer> {
    auto result = [c.device newBufferWithBytes:initial.data() length:sizeof(initial) options:MTLResourceStorageModeShared];
    if (!result) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:result offset:0 atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? result : nil;
  };
  const auto expected = run(reference), actual = run(translated);
  const bool equal = expected && actual && compare(static_cast<const uint32_t*>(actual.contents),
                                                   static_cast<const uint32_t*>(expected.contents), count);
  if (equal) printf("Aggregate buffer stores: %u matching words, including padding\n", count);
  return equal;
}

bool scalarLayout(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 2, 5}, {0, 6, 3}};
  auto library = translate(c, file, options);
  if (!library) return false;
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"scalarLayout"]);
  if (!translated || !reference) return false;

  constexpr unsigned width = 4, sourceStride = 23, outputStride = 21;
  constexpr uint32_t guard = 0xa5a5a5a5;
  std::array<float, width * sourceStride> input;
  for (unsigned i = 0; i < input.size(); ++i) input[i] = float(i) - 40.0f;
  auto* bytes = reinterpret_cast<uint8_t*>(input.data());
  for (unsigned i = 0; i < width; ++i) {
    auto* cellBytes = bytes + 4 * i * sourceStride + 29;
    cellBytes[0] = 255;
    cellBytes[1] = 17 + i;
    cellBytes[2] = 100 + i;
  }
  std::array<uint32_t, width * outputStride> initial;
  initial.fill(guard);
  auto source = [c.device newBufferWithBytes:input.data() length:sizeof(input) options:MTLResourceStorageModeShared];
  if (!source) return false;
  auto run = [&](id<MTLComputePipelineState> pipeline) -> id<MTLBuffer> {
    auto result = [c.device newBufferWithBytes:initial.data() length:sizeof(initial) options:MTLResourceStorageModeShared];
    if (!result) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:source offset:0 atIndex:5];
    [encoder setBuffer:result offset:0 atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? result : nil;
  };
  const auto expected = run(reference), actual = run(translated);
  if (!expected || !actual) return false;
  const auto* output = static_cast<const uint32_t*>(actual.contents);
  if (!compare(output, static_cast<const uint32_t*>(expected.contents), initial.size())) return false;
  for (unsigned i = 0; i < width; ++i) {
    const auto* cell = output + i * outputStride;
    const unsigned sourceCell = i ^ 1u;
    const uint32_t packed = ((101u + sourceCell) << 24) | ((18u + sourceCell) << 16) | (guard & 0xff);
    if (cell[0] != guard || cell[7] != packed || cell[20] != guard)
      return fprintf(stderr, "Scalar layout bytes or guards are wrong in cell %u\n", i), false;
  }
  printf("Scalar buffer layout: %zu matching words, including untouched guards\n", initial.size());
  return true;
}

bool storageBufferArray(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{1, 2, 4}};
  auto library = translate(c, file, options);
  if (!library) return false;
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"storageBufferArray"]);
  if (!translated || !reference) return false;

  constexpr size_t offset = 256, firstWord = offset / sizeof(uint32_t);
  constexpr uint32_t guard = 0xa5a5a5a5;
  constexpr size_t words = firstWord + 3;
  auto run = [&](id<MTLComputePipelineState> pipeline, std::array<uint32_t, 3 * words>& output) {
    id<MTLBuffer> buffers[3];
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    for (unsigned i = 0; i < 3; ++i) {
      std::array<uint32_t, words> initial;
      initial.fill(guard);
      initial[firstWord] = 23 * (i + 1);
      buffers[i] = [c.device newBufferWithBytes:initial.data() length:sizeof(initial) options:MTLResourceStorageModeShared];
      if (!buffers[i]) return false;
      [encoder setBuffer:buffers[i] offset:offset atIndex:4 + i];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;
    for (unsigned i = 0; i < 3; ++i) {
      const auto* values = static_cast<const uint32_t*>(buffers[i].contents);
      const auto expected = 23 * (i + 1) + (i + 1) % 3 + 7;
      if (values[firstWord + 1] != expected || values[firstWord + 2] != guard)
        return fprintf(stderr, "Unexpected result in storage buffer descriptor %u\n", i), false;
      std::memcpy(output.data() + i * words, values, words * sizeof(uint32_t));
    }
    return true;
  };
  std::array<uint32_t, 3 * words> expected, actual;
  const bool equal = run(reference, expected) && run(translated, actual) &&
                     compare(actual.data(), expected.data(), actual.size());
  if (equal) printf("Dynamic storage buffer array: three matching bindings and offsets\n");
  return equal;
}

bool arrayLength(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 1, 2}, {0, 3, 4}};
  auto library = translate(c, file, options);
  if (!library) return false;
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"arrayLength"]);
  if (!translated || !reference) return false;

  constexpr size_t offset = 256;
  const std::array<uint64_t, 6> sizes = {0, 0, 16, 56, 0, 0};
  auto input = [c.device newBufferWithLength:512 options:MTLResourceStorageModeShared];
  auto output = [c.device newBufferWithLength:8 options:MTLResourceStorageModeShared];
  if (!input || !output) return false;
  auto* data = static_cast<uint32_t*>(input.contents);
  data[0] = 11;
  data[offset / sizeof(uint32_t)] = 19;
  auto run = [&](id<MTLComputePipelineState> pipeline, std::array<uint32_t, 2>& result) {
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:input offset:0 atIndex:2];
    [encoder setBuffer:input offset:offset atIndex:3];
    [encoder setBuffer:output offset:0 atIndex:4];
    [encoder setBytes:sizes.data() length:sizeof(sizes) atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;
    std::memcpy(result.data(), output.contents, sizeof(result));
    return true;
  };
  std::array<uint32_t, 2> expected, actual;
  return run(reference, expected) && run(translated, actual) &&
         compare(actual.data(), expected.data(), actual.size()) &&
         expected == std::array<uint32_t, 2>{11, 22};
}

bool descriptorAlias(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 2, 4}};
  auto library = translate(c, file, options);
  if (!library) return false;
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"descriptorAlias"]);
  if (!translated || !reference) return false;

  using Words = std::array<uint32_t, 4>;
  constexpr Words initial = {11, 0x1234, 0xdead, 0xcafe};
  auto run = [&](id<MTLComputePipelineState> pipeline, Words& result) {
    auto buffer = [c.device newBufferWithBytes:initial.data() length:sizeof(initial)
                                       options:MTLResourceStorageModeShared];
    if (!buffer) return false;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer offset:0 atIndex:4];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;
    std::memcpy(result.data(), buffer.contents, sizeof(result));
    return true;
  };
  Words expected, actual;
  return run(reference, expected) && run(translated, actual) &&
         compare(actual.data(), expected.data(), actual.size()) &&
         expected == Words{11, 14, 28, 0xcafe};
}

id<MTLTexture> texture(const Context& c, MTLPixelFormat format, NSUInteger side,
                       NSUInteger layers, MTLTextureUsage usage) {
  auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:side height:side mipmapped:NO];
  if (layers > 1) {
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = layers;
  }
  desc.storageMode = MTLStorageModeShared;
  desc.usage = usage;
  auto result = [c.device newTextureWithDescriptor:desc];
  if (!result) fprintf(stderr, "Cannot allocate texture with format %lu\n", static_cast<unsigned long>(format));
  return result;
}

bool variablePointers(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0}, {0, 1, 1}, {0, 2, 2}};
  std::array<uint32_t, 3> size{};
  auto library = translate(c, file, options, &size);
  constexpr unsigned width = 4, stride = 4;
  if (!library || size != std::array<uint32_t, 3>{width, 1, 1}) return false;
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"variablePointers"]);
  if (!translated || !reference) return false;

  using Words = std::array<uint32_t, width * stride>;
  constexpr Words a = {11, 101, 102, 103, 22, 201, 202, 203, 33, 301, 302, 303, 44, 401, 402, 403};
  constexpr Words b = {55, 501, 502, 503, 66, 601, 602, 603, 77, 701, 702, 703, 88, 801, 802, 803};
  auto first = [c.device newBufferWithBytes:a.data() length:sizeof(a) options:MTLResourceStorageModeShared];
  auto second = [c.device newBufferWithBytes:b.data() length:sizeof(b) options:MTLResourceStorageModeShared];
  if (!first || !second) return false;
  auto run = [&](id<MTLComputePipelineState> pipeline, bool aliased) -> id<MTLBuffer> {
    auto output = [c.device newBufferWithLength:sizeof(Words) options:MTLResourceStorageModeShared];
    if (!output) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:first offset:0 atIndex:0];
    [encoder setBuffer:(aliased ? first : second) offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? output : nil;
  };

  for (bool aliased : {false, true}) {
    const auto apple = run(reference, aliased);
    const auto air = run(translated, aliased);
    const uint32_t secondWord = aliased ? 22 : 66;
    const uint32_t oddAlias = aliased ? 1 : 0;
    const Words expected = {
      11, secondWord, uint32_t(-1), 1,
      secondWord, 33, uint32_t(-2), 256 + oddAlias,
      33, 44, uint32_t(-3), 513,
      44, 11, uint32_t(-4), 770 + oddAlias,
    };
    if (!apple || !air ||
        !compare(static_cast<const uint32_t*>(apple.contents), expected.data(), expected.size()) ||
        !compare(static_cast<const uint32_t*>(air.contents), static_cast<const uint32_t*>(apple.contents), expected.size()))
      return false;
  }
  printf("Variable pointers: 32 matching words with distinct and aliased buffers\n");
  return true;
}

bool storage(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 2, 0, 4}, {1, 3, 0, 1}, {0, 9, 0, 5}};
  constexpr unsigned side = 4, layers = 2, area = side * side, count = area * layers;
  auto library = translate(c, file, options);
  if (!library) return false;
  auto reference = computePipeline(c, [c.reference newFunctionWithName:@"storage"]);
  auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;
  auto signedInput = texture(c, MTLPixelFormatR8Sint, side, layers, MTLTextureUsageShaderRead);
  auto unsignedInput = texture(c, MTLPixelFormatR8Uint, side, layers, MTLTextureUsageShaderRead);
  if (!signedInput || !unsignedInput) return false;
  std::array<int8_t, count> signedValues;
  std::array<uint8_t, count> unsignedValues;
  for (unsigned i = 0; i < count; ++i) {
    signedValues[i] = static_cast<int8_t>(int((i * 53u) & 255u) - 128);
    unsignedValues[i] = static_cast<uint8_t>(255 - i * 7u);
  }
  const MTLRegion region = MTLRegionMake2D(0, 0, side, side);
  for (unsigned layer = 0; layer < layers; ++layer) {
    [signedInput replaceRegion:region mipmapLevel:0 slice:layer withBytes:signedValues.data() + layer * area
                   bytesPerRow:side bytesPerImage:area];
    [unsignedInput replaceRegion:region mipmapLevel:0 slice:layer withBytes:unsignedValues.data() + layer * area
                     bytesPerRow:side bytesPerImage:area];
  }
  auto run = [&](id<MTLComputePipelineState> pipeline, std::array<uint32_t, count>& texels) {
    auto target = texture(c, MTLPixelFormatR32Uint, side, layers, MTLTextureUsageShaderWrite);
    if (!target) return false;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:signedInput atIndex:4];
    [encoder setTexture:unsignedInput atIndex:1];
    [encoder setTexture:target atIndex:5];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 2, layers) threadsPerThreadgroup:MTLSizeMake(4, 2, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;
    for (unsigned layer = 0; layer < layers; ++layer) {
      [target getBytes:texels.data() + layer * area bytesPerRow:side * sizeof(uint32_t)
         bytesPerImage:area * sizeof(uint32_t) fromRegion:region mipmapLevel:0 slice:layer];
    }
    return true;
  };
  std::array<uint32_t, count> expected, actual;
  const bool equal = run(reference, expected) && run(translated, actual) && compare(actual.data(), expected.data(), count);
  if (equal) printf("Signed and unsigned storage textures: %u matching texels\n", count);
  return equal;
}

bool volatileImageRead(const Context& c, const char* file) {
  auto options = c.options;
  options.entryPoint = "copy";
  options.bindings = {{0, 0, 0}, {0, 1, 0, 3}};
  const auto library = translate(c, file, options);
  if (!library) return false;

  auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                     width:2 height:1 mipmapped:NO];
  descriptor.usage = MTLTextureUsageShaderRead;
  descriptor.storageMode = MTLStorageModeShared;
  const auto source = [c.device newTextureWithDescriptor:descriptor];
  const auto output = [c.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
  if (!source || !output) return false;

  const std::array<id<MTLFunction>, 2> functions = {
      [c.reference newFunctionWithName:@"readStorageTexel"], [library newFunctionWithName:@"main"]};
  for (id<MTLFunction> function : functions) {
    const auto pipeline = computePipeline(c, function);
    if (!pipeline) return false;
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
      if (!complete(commands) || !compare(static_cast<const uint32_t*>(output.contents), &expected, 1))
        return false;
    }
  }
  return true;
}

bool storageCube(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 2}, {0, 3, 0, 3}};
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"storageCube"]);
  const auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;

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
  const auto check = [&](id<MTLTexture> target, const auto& values) {
    auto result = values;
    for (unsigned face = 0; face < values.size() / area; ++face)
      [target getBytes:result.data() + face * area bytesPerRow:side * sizeof(uint32_t)
         bytesPerImage:area * sizeof(uint32_t) fromRegion:region mipmapLevel:0 slice:face];
    return compare(result.data(), values.data(), values.size());
  };
  upload(arraySource, arrayValues);
  upload(cubeSource, cubeValues);
  const auto run = [&](id<MTLComputePipelineState> pipeline) {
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
    return complete(commands) && check(arrayTarget, arrayValues) && check(cubeTarget, cubeValues);
  };
  return run(reference) && run(translated);
}

bool formatlessStorage(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}};
  auto library = translate(c, file, options);
  if (!library) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"formatlessStorage"]);
  const auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;

  constexpr unsigned side = 4, count = side * side;
  const auto region = MTLRegionMake2D(0, 0, side, side);
  auto inoutImage = texture(c, MTLPixelFormatR32Float, side, 1, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
  auto output = texture(c, MTLPixelFormatRGBA8Unorm, side, 1, MTLTextureUsageShaderWrite);
  if (!inoutImage || !output) return false;
  std::array<float, count> initial;
  for (unsigned i = 0; i < count; ++i) initial[i] = i / 64.0f;
  auto run = [&](id<MTLComputePipelineState> pipeline, std::array<uint32_t, count>& packed) {
    [inoutImage replaceRegion:region mipmapLevel:0 withBytes:initial.data() bytesPerRow:side * sizeof(float)];
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:inoutImage atIndex:0];
    [encoder setTexture:output atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(side, side, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;
    std::array<float, count> updated;
    [inoutImage getBytes:updated.data() bytesPerRow:side * sizeof(float) fromRegion:region mipmapLevel:0];
    [output getBytes:packed.data() bytesPerRow:side * sizeof(uint32_t) fromRegion:region mipmapLevel:0];
    for (unsigned i = 0; i < count; ++i) {
      const float expected = initial[i] + 0.25f;
      const uint32_t pixel = 0xff008000u | uint32_t(std::lround(expected * 255.0f));
      if (updated[i] != expected || packed[i] != pixel)
        return fprintf(stderr, "Formatless storage mismatch at texel %u\n", i), false;
    }
    return true;
  };

  std::array<uint32_t, count> expected, actual;
  return run(reference, expected) && run(translated, actual) && compare(actual.data(), expected.data(), count);
}

bool packedTexelBuffer(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 3, 0, 0}, {0, 7, 0, 1}, {0, 9, 0, 2}, {0, 11, 0, 3}};
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"packedTexelBuffer"]);
  const auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;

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

  const auto run = [&](id<MTLComputePipelineState> pipeline) {
    [textures[3] replaceRegion:region mipmapLevel:0 withBytes:initial.data() bytesPerRow:width * sizeof(uint32_t)];
    const auto commands = [c.queue commandBuffer];
    const auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    for (unsigned i = 0; i < 4; ++i) [encoder setTexture:textures[i] atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(count / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;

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
  };
  return run(reference) && run(translated);
}

bool hlslCounter(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0}, {0, 1, 1}};
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"hlslCounter"]);
  const auto generated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !generated) return false;

  const uint32_t initialCount = 1;
  const std::array<uint32_t, 4> initialOutput = {31, 32, 33, 34};
  const std::array<uint32_t, 4> expected = {31, 77, 33, 34};
  auto run = [&](id<MTLComputePipelineState> pipeline) {
    const auto output = [c.device newBufferWithBytes:initialOutput.data() length:sizeof(initialOutput)
                                             options:MTLResourceStorageModeShared];
    const auto counter = [c.device newBufferWithBytes:&initialCount length:sizeof(initialCount)
                                              options:MTLResourceStorageModeShared];
    if (!output || !counter) return false;
    const auto commands = [c.queue commandBuffer];
    const auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder setBuffer:counter offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    return complete(commands) && *static_cast<const uint32_t*>(counter.contents) == 2 &&
           compare(static_cast<const uint32_t*>(output.contents), expected.data(), expected.size());
  };
  if (!run(reference) || !run(generated)) return false;
  printf("HLSL counter: matching increment and indexed write\n");
  return true;
}

bool intelInteger(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0}, {0, 1, 1}};
  std::array<uint32_t, 3> size{};
  const auto library = translate(c, file, options, &size);
  if (!library || size != std::array<uint32_t, 3>{1, 1, 1}) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"intelInteger"]);
  const auto generated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !generated) return false;

  constexpr std::array<uint32_t, 8> input = {
      0, 0x80000000u, 0x80000000u, 0x7fffffffu, 0xffffffffu, 0x10001u, 0x7fffffffu, 0xffffu};
  // The rows check zero counts, signed and unsigned saturation, odd averages and low-half multiplication.
  constexpr std::array<uint32_t, 56> expected = {
      0x00000020u, 0x00000020u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0xc0000000u,
      0x40000000u, 0xc0000000u, 0x40000000u, 0x7fffffffu, 0x00000000u, 0x00000000u, 0x00000000u,
      0x00000000u, 0x0000001fu, 0xffffffffu, 0x00000001u, 0xffffffffu, 0xffffffffu, 0xffffffffu,
      0x7fffffffu, 0x00000000u, 0x80000000u, 0x80000000u, 0x00000001u, 0x80000000u, 0x80000000u,
      0x00000000u, 0x00000000u, 0x00010002u, 0xfffefffeu, 0x00010000u, 0xffffffffu, 0x00008000u,
      0x80008000u, 0x00008000u, 0x80008000u, 0xfffefffeu, 0xfffefffeu, 0xffffffffu, 0xffffffffu,
      0x00000001u, 0x00000000u, 0x7fff0000u, 0x7fff0000u, 0x7fffffffu, 0x8000fffeu, 0x40007fffu,
      0x40007fffu, 0x40007fffu, 0x40007fffu, 0x7fff0000u, 0x7fff0000u, 0x80000001u, 0x7fff0001u,
  };
  const auto source = [c.device newBufferWithBytes:input.data() length:sizeof(input) options:MTLResourceStorageModeShared];
  if (!source) return false;
  auto run = [&](id<MTLComputePipelineState> pipeline) -> id<MTLBuffer> {
    const auto output = [c.device newBufferWithLength:sizeof(expected) options:MTLResourceStorageModeShared];
    if (!output) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:source offset:0 atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(input.size() / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? output : nil;
  };
  const auto msl = run(reference);
  const auto air = run(generated);
  if (!msl || !air ||
      !compare(static_cast<const uint32_t*>(msl.contents), expected.data(), expected.size()) ||
      !compare(static_cast<const uint32_t*>(air.contents), expected.data(), expected.size())) return false;
  printf("Intel integer operations: %zu matching results\n", expected.size());
  return true;
}

bool bitfields(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0}, {0, 1, 1}};
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"bitfields"]);
  const auto generated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !generated) return false;

  constexpr std::array<uint32_t, 16> operands = {
      0xdeadbeef, 0x11223344, 4, 8,
      0x80000000, 0xffffffff, 31, 1,
      0, 0xffffffff, 0, 32,
      0xffffffff, 0, 5, 0};
  constexpr uint32_t minusOne = 0xffffffff;
  constexpr std::array<uint32_t, 32> expected = {
      0xf77db57b, 24, 0xffffffee, 0xee, 0xdeadb44f, 29, 31, 0,
      1, 1, minusOne, 1, 0x80000000, 30, 31, 31,
      0, 0, 0, 0, minusOne, minusOne, minusOne, minusOne,
      minusOne, 32, 0, 0, minusOne, minusOne, 31, 0};
  const auto input = [c.device newBufferWithBytes:operands.data() length:sizeof(operands)
                                          options:MTLResourceStorageModeShared];
  if (!input) return false;
  auto run = [&](id<MTLComputePipelineState> pipeline) {
    const auto output = [c.device newBufferWithLength:sizeof(expected) options:MTLResourceStorageModeShared];
    if (!output) return false;
    auto commands = [c.queue commandBuffer];
    auto compute = [commands computeCommandEncoder];
    [compute setComputePipelineState:pipeline];
    [compute setBuffer:input offset:0 atIndex:0];
    [compute setBuffer:output offset:0 atIndex:1];
    [compute dispatchThreadgroups:MTLSizeMake(operands.size() / 4, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [compute endEncoding];
    return complete(commands) &&
           compare(static_cast<const uint32_t*>(output.contents), expected.data(), expected.size());
  };
  if (!run(reference) || !run(generated)) return false;
  printf("Integer bit operations: %zu matching output words\n", expected.size());
  return true;
}

bool standardMath(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0}, {0, 1, 1}};
  const auto library = translate(c, file, options);
  const auto metal = computePipeline(c, [c.reference newFunctionWithName:@"standardMath"]);
  const auto air = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!metal || !air) return false;

  const std::array<float, 16> matrix = {2, 1, 1, 0, 0, -3, -2.5f, 4, 0, 0, 4, 1, 0, 0, 0, 5};
  const std::array<uint32_t, 6> initial = {17, 0, 0, 0, 0, 0};
  const std::array<uint32_t, 6> expected = {9, 17, 0xc2f00000, 0xc0000000, 0xbf000000, 0xc0000000};
  const auto input = [c.device newBufferWithBytes:matrix.data() length:sizeof(matrix) options:MTLResourceStorageModeShared];
  auto run = [&](id<MTLComputePipelineState> pipeline) -> id<MTLBuffer> {
    const auto output = [c.device newBufferWithBytes:initial.data() length:sizeof(initial) options:MTLResourceStorageModeShared];
    if (!input || !output) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:input offset:0 atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? output : nil;
  };
  const auto reference = run(metal);
  const auto generated = run(air);
  return reference && generated &&
         compare(static_cast<const uint32_t*>(reference.contents), expected.data(), expected.size()) &&
         compare(static_cast<const uint32_t*>(generated.contents), expected.data(), expected.size());
}

bool emptyCompute(const Context& c, const char* file) {
  auto options = c.options;
  options.entryPoint = "dead";
  options.bindings = {{0, 0, 0}};
  const auto library = translate(c, file, options);
  if (!library) return false;

  const std::array<id<MTLFunction>, 2> functions = {
      [c.reference newFunctionWithName:@"emptyCompute"], [library newFunctionWithName:@"main"]};
  for (id<MTLFunction> function : functions) {
    const auto pipeline = computePipeline(c, function);
    if (!pipeline) return false;
    const auto commands = [c.queue commandBuffer];
    const auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;
  }
  return true;
}

bool pixelInterlock(const Context& c, const char* file) {
  auto options = c.options;
  options.entryPoint = "ordered";
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  options.bindings = {{0, 2, 3}, {1, 4, 5}, {0, 6, 7}};
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto vertex = [c.reference newFunctionWithName:@"interlockVertex"];
  if (!vertex) return false;

  constexpr unsigned width = 4, fragments = 17;
  const std::array<uint32_t, width> empty{};
  const std::array<uint32_t, width * (fragments + 1)> emptyScratch{};
  std::array<uint32_t, width * (fragments + 1)> expectedScratch{};
  for (unsigned token = 1; token <= fragments; ++token)
    for (unsigned x = 0; x < width; ++x)
      expectedScratch[token * width + x] = token * 10 + x + 7;
  std::array<uint32_t, width> expectedCounts, expectedTrace;
  expectedCounts.fill(fragments);
  uint32_t trace = 0;
  for (unsigned i = 0; i < fragments; ++i) trace = trace * 3 + i * 2 + (i + 1);
  expectedTrace.fill(trace);

  auto run = [&](id<MTLFunction> fragment) {
    if (!fragment) return false;
    auto descriptor = [MTLRenderPipelineDescriptor new];
    descriptor.vertexFunction = vertex;
    descriptor.fragmentFunction = fragment;
    descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError* error = nil;
    const auto pipeline = [c.device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) return fprintf(stderr, "Pixel interlock pipeline: %s\n", error.localizedDescription.UTF8String), false;
    auto surface = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:width height:1 mipmapped:NO];
    surface.usage = MTLTextureUsageRenderTarget;
    surface.storageMode = MTLStorageModePrivate;
    const auto attachment = [c.device newTextureWithDescriptor:surface];
    const auto counts = [c.device newBufferWithBytes:empty.data() length:sizeof(empty) options:MTLResourceStorageModeShared];
    const auto values = [c.device newBufferWithBytes:empty.data() length:sizeof(empty) options:MTLResourceStorageModeShared];
    const auto scratch = [c.device newBufferWithBytes:emptyScratch.data()
                                              length:sizeof(emptyScratch) options:MTLResourceStorageModeShared];
    if (!attachment || !counts || !values || !scratch) return false;
    auto commands = [c.queue commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = attachment;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionDontCare;
    auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:pipeline];
    [encoder setFragmentBuffer:counts offset:0 atIndex:3];
    [encoder setFragmentBuffer:values offset:0 atIndex:5];
    [encoder setFragmentBuffer:scratch offset:0 atIndex:7];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:fragments];
    [encoder endEncoding];
    return complete(commands) &&
           compare(static_cast<const uint32_t*>(counts.contents), expectedCounts.data(), width) &&
           compare(static_cast<const uint32_t*>(values.contents), expectedTrace.data(), width) &&
           compare(static_cast<const uint32_t*>(scratch.contents), expectedScratch.data(), expectedScratch.size());
  };

  if (!run([c.reference newFunctionWithName:@"interlockBuffers"]) || !run([library newFunctionWithName:@"main"]))
    return false;
  printf("Ordered pixel interlock: matching primitive order and independently indexed writes outside the region\n");
  return true;
}

bool samplePosition(const Context& c, const char* file, const char* storage) {
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto vertex = [c.reference newFunctionWithName:@"textureVertex"];
  const auto resolve = computePipeline(c, [c.reference newFunctionWithName:@"readSamplePositions"]);
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0}, {0, 2, 0, 1}};
  const auto storageLibrary = translate(c, storage, options);
  if (!storageLibrary) return false;
  const auto storageReference = computePipeline(c, [c.reference newFunctionWithName:@"readStorageSamples"]);
  const auto storageTranslated = computePipeline(c, [storageLibrary newFunctionWithName:@"main"]);
  constexpr unsigned samples = 4;
  auto run = [&](id<MTLFunction> fragment, id<MTLComputePipelineState> resolve, bool query = false) -> id<MTLBuffer> {
    if (!vertex || !resolve || !fragment) return nil;
    auto p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = vertex;
    p.fragmentFunction = fragment;
    p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    p.rasterSampleCount = samples;
    NSError* error = nil;
    auto pipeline = [c.device newRenderPipelineStateWithDescriptor:p error:&error];
    if (!pipeline)
      return fprintf(stderr, "Sample position pipeline: %s\n", error.localizedDescription.UTF8String), nil;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:1 height:1
                                                          mipmapped:NO];
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = samples;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    const auto target = [c.device newTextureWithDescriptor:d];
    const auto result = [c.device newBufferWithLength:samples * 4 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!target || !result) return nil;

    auto commands = [c.queue commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto render = [commands renderCommandEncoderWithDescriptor:pass];
    [render setRenderPipelineState:pipeline];
    [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [render endEncoding];
    auto compute = [commands computeCommandEncoder];
    [compute setComputePipelineState:resolve];
    [compute setTexture:target atIndex:0];
    if (query) [compute setTexture:target atIndex:1];
    [compute setBuffer:result offset:0 atIndex:0];
    [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(samples, 1, 1)];
    [compute endEncoding];
    return complete(commands) ? result : nil;
  };
  const auto referenceFragment = [c.reference newFunctionWithName:@"samplePosition"];
  const auto expected = run(referenceFragment, resolve);
  const auto actual = run([library newFunctionWithName:@"main"], resolve);
  if (!expected || !actual ||
      !compare(static_cast<const uint32_t*>(actual.contents),
               static_cast<const uint32_t*>(expected.contents), samples * 4)) return false;
  std::array<MTLSamplePosition, samples> positions{};
  [c.device getDefaultSamplePositions:positions.data() count:positions.size()];
  const auto* values = static_cast<const float*>(actual.contents);
  for (unsigned sample = 0; sample < samples; ++sample) {
    const auto* value = values + sample * 4;
    const auto position = positions[sample];
    if (value[0] != position.x || value[1] != position.y || value[2] != position.x ||
        value[3] != static_cast<float>(sample)) return fprintf(stderr, "Incorrect position for sample %u\n", sample), false;
  }
  const auto expectedStorage = run(referenceFragment, storageReference, true);
  const auto actualStorage = run(referenceFragment, storageTranslated, true);
  if (!expectedStorage || !actualStorage ||
      !compare(static_cast<const uint32_t*>(actualStorage.contents),
               static_cast<const uint32_t*>(expectedStorage.contents), samples * 4)) return false;
  const auto* storageValues = static_cast<const float*>(actualStorage.contents);
  for (unsigned sample = 0; sample < samples; ++sample) {
    const auto* texel = storageValues + sample * 4;
    if (texel[0] != values[sample * 4] || texel[1] != values[sample * 4 + 1] ||
        texel[2] != samples || texel[3] != sample)
      return fprintf(stderr, "Incorrect storage image read or query for sample %u\n", sample), false;
  }
  printf("Sample position and storage image read: matching values for all four MSAA samples\n");
  return true;
}

bool floatControls(const Context& c, const char* file, const char* entry) {
  struct Values {
    std::array<float, 20> single{};
    std::array<uint16_t, 4> narrow{};
  };
  static_assert(sizeof(Values) == 88);

  auto options = c.options;
  options.entryPoint = entry;
  options.bindings = {{0, 0, 0}, {0, 1, 1}};
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto metal = computePipeline(c, [c.reference newFunctionWithName:@"floatControls"]);
  const auto air = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!metal || !air) return false;

  Values initial;
  const float x = 0x1.7ffffep-1f, y = 0x1.19999ap-1f;
  initial.single = {x, y, -static_cast<float>(static_cast<double>(x) * y), -0.0f, -1.0f};
  initial.narrow[0] = 0x3800;  // 0.5 in binary16.
  const auto input = [c.device newBufferWithBytes:&initial length:sizeof(initial) options:MTLResourceStorageModeShared];
  auto run = [&](id<MTLComputePipelineState> pipeline, Values& values) {
    const auto output = [c.device newBufferWithLength:sizeof(values) options:MTLResourceStorageModeShared];
    if (!input || !output) return false;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:input offset:0 atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    if (!complete(commands)) return false;
    std::memcpy(&values, output.contents, sizeof(values));
    return true;
  };

  Values reference, result;
  if (!run(metal, reference) || !run(air, result)) return false;
  for (size_t i = 0; i < 17; ++i) {
    const float expected = reference.single[i], actual = result.single[i];
    if (std::isnan(expected) ? !std::isnan(actual) : std::memcmp(&expected, &actual, sizeof(actual)) != 0)
      return fprintf(stderr, "Float control lane %zu: AIR %g, Apple %g\n", i, actual, expected), false;
  }
  if (result.narrow != reference.narrow || result.single[13] != 0 ||
      result.single[14] != -INFINITY || !std::isnan(result.single[15]) ||
      result.single[16] != 0 || !std::signbit(result.single[16]))
    return fprintf(stderr, "Float controls did not preserve the expected IEEE results\n"), false;
  printf("%s: matching FP32 and FP16 math, separate rounding and IEEE special values\n", entry);
  return true;
}

bool matrixInverse(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0}, {0, 1, 1}};
  const auto library = translate(c, file, options);
  if (!library) return false;
  const auto metal = computePipeline(c, [c.reference newFunctionWithName:@"matrixInverse"]);
  const auto air = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!metal || !air) return false;

  const std::array<float, 32> matrices = {
      2, 0, 1, 4,  // 2x2, in column-major order
      4, 1, 0, 0, 0, 2, 1, 0, 2, 0, 8, 0,  // 3x3, with column padding
      2, 0, 0, 0, 1, 4, 0, 0, 0, 2, 8, 0, 0, 0, 4, 16,
  };
  auto run = [&](id<MTLComputePipelineState> pipeline, const std::array<float, 32>& values) -> id<MTLBuffer> {
    const auto input = [c.device newBufferWithBytes:values.data() length:sizeof(values)
                                           options:MTLResourceStorageModeShared];
    const auto output = [c.device newBufferWithLength:sizeof(matrices) options:MTLResourceStorageModeShared];
    if (!input || !output) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder setBuffer:input offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? output : nil;
  };
  const auto reference = run(metal, matrices);
  const auto generated = run(air, matrices);
  if (!reference || !generated) return false;
  const auto* expected = static_cast<const float*>(reference.contents);
  const auto* actual = static_cast<const float*>(generated.contents);

  constexpr float tolerance = 2e-6f;
  constexpr std::array<unsigned, 3> offsets = {0, 4, 16};
  for (unsigned size = 2; size <= 4; ++size) {
    unsigned offset = offsets[size - 2];
    unsigned stride = size == 2 ? 2 : 4;
    for (unsigned col = 0; col < size; ++col) {
      for (unsigned row = 0; row < size; ++row) {
        unsigned index = offset + col * stride + row;
        float product = 0;
        for (unsigned k = 0; k < size; ++k)
          product += matrices[offset + k * stride + row] * actual[offset + col * stride + k];
        if (!(std::abs(expected[index] - actual[index]) <= tolerance) ||
            !(std::abs(product - (col == row ? 1.0f : 0.0f)) <= tolerance)) {
          return fprintf(stderr, "Inverse of %ux%u matrix, column %u row %u: AIR %g, Apple %g, product %g\n",
                         size, size, col, row, actual[index], expected[index], product), false;
        }
      }
    }
  }
  auto singular = matrices;
  for (unsigned size = 2; size <= 4; ++size) {
    unsigned stride = size == 2 ? 2 : 4;
    std::fill_n(singular.data() + offsets[size - 2] + (size - 1) * stride, stride, 0.0f);
  }
  const auto referenceSingular = run(metal, singular);
  const auto generatedSingular = run(air, singular);
  if (!referenceSingular || !generatedSingular) return false;
  const auto* expectedSingular = static_cast<const float*>(referenceSingular.contents);
  const auto* actualSingular = static_cast<const float*>(generatedSingular.contents);
  for (unsigned size = 2; size <= 4; ++size) {
    unsigned stride = size == 2 ? 2 : 4;
    for (unsigned col = 0; col < size; ++col) {
      for (unsigned row = 0; row < size; ++row) {
        unsigned index = offsets[size - 2] + col * stride + row;
        if (actualSingular[index] != singular[index] || expectedSingular[index] != singular[index])
          return fprintf(stderr, "Singular matrix %ux%u did not preserve its input\n", size, size), false;
      }
    }
  }
  printf("Matrix inverse: matching nonsingular and singular 2x2, 3x3 and 4x4 matrices\n");
  return true;
}

bool standardTexture(const Context& c, const char* file) {
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 2}, {0, 3, 0, 0, 0},
                      {0, 4, 0, 4}, {0, 5, 0, 5}};
  const auto library = translate(c, file, options);
  if (!library) return false;

  constexpr unsigned side = 8;
  std::array<uint8_t, side> pixels{};
  std::array<int32_t, side> signed1D{};
  std::array<int32_t, side * side> signed2D{};
  for (unsigned x = 0; x < side; ++x) {
    pixels[x] = x & 1 ? 255 : 0;
    signed1D[x] = -static_cast<int32_t>(x);
    for (unsigned y = 0; y < side; ++y) signed2D[y * side + x] = -static_cast<int32_t>(y);
  }
  auto make1D = [&](MTLPixelFormat format, const void* bytes, NSUInteger stride) -> id<MTLTexture> {
    auto desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType1D;
    desc.pixelFormat = format;
    desc.width = side;
    desc.usage = MTLTextureUsageShaderRead;
    const auto image = [c.device newTextureWithDescriptor:desc];
    [image replaceRegion:MTLRegionMake1D(0, side) mipmapLevel:0 withBytes:bytes bytesPerRow:stride];
    return image;
  };
  const auto f1 = make1D(MTLPixelFormatR8Unorm, pixels.data(), sizeof(pixels));
  const auto i1 = make1D(MTLPixelFormatR32Sint, signed1D.data(), sizeof(signed1D));
  const auto i2 = texture(c, MTLPixelFormatR32Sint, side, 1, MTLTextureUsageShaderRead);
  [i2 replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:0 withBytes:signed2D.data() bytesPerRow:side * 4];
  const auto sampler = [c.device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
  if (!f1 || !i1 || !i2 || !sampler) return false;

  auto layersDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Sint
                                                                     width:side height:side mipmapped:NO];
  layersDesc.textureType = MTLTextureType2DArray;
  layersDesc.arrayLength = 2;
  layersDesc.usage = MTLTextureUsageShaderRead;
  const auto layers = [c.device newTextureWithDescriptor:layersDesc];
  auto volumeDesc = [MTLTextureDescriptor new];
  volumeDesc.textureType = MTLTextureType3D;
  volumeDesc.pixelFormat = MTLPixelFormatR32Uint;
  volumeDesc.width = volumeDesc.height = side;
  volumeDesc.depth = 2;
  volumeDesc.usage = MTLTextureUsageShaderRead;
  const auto volume = [c.device newTextureWithDescriptor:volumeDesc];
  if (!layers || !volume) return false;
  std::array<int32_t, side * side> layer0, layer1;
  layer0.fill(-7);
  layer1.fill(-13);
  [layers replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:0 slice:0
              withBytes:layer0.data() bytesPerRow:side * 4 bytesPerImage:sizeof(layer0)];
  [layers replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:0 slice:1
              withBytes:layer1.data() bytesPerRow:side * 4 bytesPerImage:sizeof(layer1)];
  std::array<uint32_t, side * side * 2> volumePixels;
  std::fill_n(volumePixels.begin(), side * side, 23);
  std::fill_n(volumePixels.begin() + side * side, side * side, 29);
  [volume replaceRegion:MTLRegionMake3D(0, 0, 0, side, side, 2) mipmapLevel:0 slice:0
              withBytes:volumePixels.data() bytesPerRow:side * 4 bytesPerImage:side * side * 4];

  auto run = [&](id<MTLFunction> fragment) -> id<MTLBuffer> {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [c.reference newFunctionWithName:@"textureVertex"];
    desc.fragmentFunction = fragment;
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    NSError* error = nil;
    auto pipeline = [c.device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) return fprintf(stderr, "Standard texture pipeline: %s\n", error.localizedDescription.UTF8String), nil;
    const auto output = texture(c, MTLPixelFormatRGBA32Float, side, 1, MTLTextureUsageRenderTarget);
    const NSUInteger rowBytes = side * sizeof(float) * 4;
    const auto readback = [c.device newBufferWithLength:side * rowBytes options:MTLResourceStorageModeShared];
    if (!output || !readback) return nil;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = output;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(19, 19, 19, 19);
    auto commands = [c.queue commandBuffer];
    auto renderer = [commands renderCommandEncoderWithDescriptor:pass];
    [renderer setRenderPipelineState:pipeline];
    [renderer setFragmentTexture:f1 atIndex:0];
    [renderer setFragmentTexture:i1 atIndex:1];
    [renderer setFragmentTexture:i2 atIndex:2];
    [renderer setFragmentTexture:layers atIndex:4];
    [renderer setFragmentTexture:volume atIndex:5];
    [renderer setFragmentSamplerState:sampler atIndex:0];
    [renderer drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [renderer endEncoding];
    auto blit = [commands blitCommandEncoder];
    [blit copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(side, side, 1) toBuffer:readback destinationOffset:0
      destinationBytesPerRow:rowBytes destinationBytesPerImage:rowBytes * side];
    [blit endEncoding];
    return complete(commands) ? readback : nil;
  };
  const auto reference = run([c.reference newFunctionWithName:@"standardTexture"]);
  const auto generated = run([library newFunctionWithName:@"main"]);
  if (!reference || !generated) return false;
  std::array<float, side * side * 4> expected{};
  for (unsigned y = 0; y < side; ++y) {
    for (unsigned x = 0; x < side; ++x) {
      float* p = &expected[(y * side + x) * 4];
      if (!y) {
        std::fill_n(p, 4, 19.0f);
      } else {
        p[0] = static_cast<float>(x & 1);
        p[1] = -static_cast<float>(x + y) - (x & 1 ? 13 : 7) + (y & 1 ? 29 : 23);
        p[2] = float((x & ~1u) + (y & ~1u) + 1);
        p[3] = float(x + y + 1);
      }
    }
  }
  std::array<uint32_t, expected.size()> expectedBits{};
  std::memcpy(expectedBits.data(), expected.data(), sizeof(expected));
  return compare(static_cast<const uint32_t*>(reference.contents), expectedBits.data(), expected.size()) &&
         compare(static_cast<const uint32_t*>(generated.contents), expectedBits.data(), expected.size());
}

bool standardSubgroup(const Context& c, const char* file) {
  auto options = c.options;
  options.bindings = {{0, 0, 0}};
  const auto library = translate(c, file, options);
  const auto reference = computePipeline(c, [c.reference newFunctionWithName:@"standardSubgroup"]);
  const auto translated = computePipeline(c, [library newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;
  constexpr unsigned lanes = 32;
  constexpr unsigned words = lanes * 4;
  auto run = [&](id<MTLComputePipelineState> pipeline) -> id<MTLBuffer> {
    const auto output = [c.device newBufferWithLength:words * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!output) return nil;
    auto commands = [c.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    [encoder endEncoding];
    return complete(commands) ? output : nil;
  };
  const auto apple = run(reference), air = run(translated);
  if (!apple || !air) return false;
  const auto* values = static_cast<const uint32_t*>(apple.contents);
  const unsigned width = reference.threadExecutionWidth;
  for (unsigned index = 0; index < lanes; ++index) {
    const unsigned lane = index % width;
    const uint32_t expected[] = {width, 7, 1u << (lane / 2), (lane + 1) * (lane + 2) / 2};
    if (!compare(values + index * 4, expected, 4)) return false;
  }
  return compare(static_cast<const uint32_t*>(air.contents), values, words);
}

bool dualSource(const Context& c, const char* file) {
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  const auto library = translate(c, file, options);
  if (!library) return false;

  constexpr unsigned side = 4;
  auto run = [&](id<MTLFunction> fragment) -> id<MTLBuffer> {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [c.reference newFunctionWithName:@"textureVertex"];
    desc.fragmentFunction = fragment;
    auto color = desc.colorAttachments[0];
    color.pixelFormat = MTLPixelFormatRGBA8Unorm;
    color.blendingEnabled = YES;
    color.sourceRGBBlendFactor = MTLBlendFactorSource1Color;
    color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSource1Color;
    color.sourceAlphaBlendFactor = MTLBlendFactorSource1Alpha;
    color.destinationAlphaBlendFactor = MTLBlendFactorZero;
    NSError* error = nil;
    auto pipeline = [c.device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) return fprintf(stderr, "Dual-source pipeline: %s\n", error.localizedDescription.UTF8String), nil;
    auto output = texture(c, MTLPixelFormatRGBA8Unorm, side, 1, MTLTextureUsageRenderTarget);
    auto readback = [c.device newBufferWithLength:side * side * 4 options:MTLResourceStorageModeShared];
    if (!output || !readback) return nil;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = output;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 1.0, 0.0);
    auto commands = [c.queue commandBuffer];
    auto renderer = [commands renderCommandEncoderWithDescriptor:pass];
    [renderer setRenderPipelineState:pipeline];
    [renderer drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [renderer endEncoding];
    auto blit = [commands blitCommandEncoder];
    [blit copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(side, side, 1) toBuffer:readback destinationOffset:0
      destinationBytesPerRow:side * 4 destinationBytesPerImage:side * side * 4];
    [blit endEncoding];
    return complete(commands) ? readback : nil;
  };
  const auto reference = run([c.reference newFunctionWithName:@"dualSource"]);
  const auto generated = run([library newFunctionWithName:@"main"]);
  if (!reference || !generated) return false;
  std::array<uint32_t, side * side> expected;
  expected.fill(0x80ff4040u);  // (0.25, 0.25, 1, 0.5) in RGBA8.
  return compare(static_cast<const uint32_t*>(reference.contents), expected.data(), expected.size()) &&
         compare(static_cast<const uint32_t*>(generated.contents), expected.data(), expected.size());
}

bool integerSampling(const Context& c, const char* fragment) {
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  options.bindings = {{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 2, 0, 0, 0}};
  const auto library = translate(c, fragment, options);
  const auto vertex = [c.reference newFunctionWithName:@"textureVertex"];
  if (!library || !vertex) return false;

  constexpr auto format = MTLPixelFormatRGBA32Sint;
  const auto signedSource = texture(c, format, 2, 1, MTLTextureUsageShaderRead);
  const auto unsignedSource = texture(c, MTLPixelFormatRGBA32Uint, 2, 1, MTLTextureUsageShaderRead);
  auto targetDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:1 height:1 mipmapped:NO];
  targetDesc.usage = MTLTextureUsageRenderTarget;
  targetDesc.storageMode = MTLStorageModePrivate;
  const auto output = [c.device newTextureWithDescriptor:targetDesc];
  auto samplerDesc = [MTLSamplerDescriptor new];
  samplerDesc.minFilter = samplerDesc.magFilter = MTLSamplerMinMagFilterNearest;
  const auto sampler = [c.device newSamplerStateWithDescriptor:samplerDesc];
  constexpr size_t rowBytes = 256;
  const auto readback = [c.device newBufferWithLength:rowBytes options:MTLResourceStorageModeShared];
  if (!signedSource || !unsignedSource || !output || !sampler || !readback) return false;

  using Pixel = std::array<uint32_t, 4>;
  const Pixel signedPixel = {uint32_t(-37), uint32_t(-11), 3, 7};
  const Pixel unsignedPixel = {4096, 12, 12345, 0x80000003u};
  const Pixel expected = {signedPixel[0], signedPixel[1], unsignedPixel[0], unsignedPixel[3]};
  const auto upload = [](id<MTLTexture> source, const Pixel& pixel) {
    std::array<Pixel, 4> texels;
    texels.fill(pixel);
    [source replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:texels.data()
              bytesPerRow:2 * sizeof(Pixel)];
  };
  upload(signedSource, signedPixel);
  upload(unsignedSource, unsignedPixel);

  const auto run = [&](id<MTLFunction> fragmentFunction) {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = vertex;
    desc.fragmentFunction = fragmentFunction;
    desc.colorAttachments[0].pixelFormat = format;
    NSError* error = nil;
    const auto pipeline = [c.device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) return fprintf(stderr, "Integer sampling pipeline: %s\n", error.localizedDescription.UTF8String), false;
    auto renderPass = [MTLRenderPassDescriptor renderPassDescriptor];
    renderPass.colorAttachments[0].texture = output;
    renderPass.colorAttachments[0].loadAction = MTLLoadActionClear;
    renderPass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto commands = [c.queue commandBuffer];
    auto render = [commands renderCommandEncoderWithDescriptor:renderPass];
    [render setRenderPipelineState:pipeline];
    [render setFragmentTexture:signedSource atIndex:0];
    [render setFragmentTexture:unsignedSource atIndex:1];
    [render setFragmentSamplerState:sampler atIndex:0];
    [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [render endEncoding];
    auto blit = [commands blitCommandEncoder];
    [blit copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(1, 1, 1) toBuffer:readback destinationOffset:0
      destinationBytesPerRow:rowBytes destinationBytesPerImage:rowBytes];
    [blit endEncoding];
    return complete(commands) && compare(static_cast<const uint32_t*>(readback.contents), expected.data(), expected.size());
  };
  return run([c.reference newFunctionWithName:@"integerSampling"]) && run([library newFunctionWithName:@"main"]);
}

bool readUintFragment(const Context& c, id<MTLFunction> vertex, id<MTLFunction> fragment,
                      const std::array<uint32_t, 4>& expected) {
  constexpr auto format = MTLPixelFormatRGBA32Uint;
  constexpr unsigned rowBytes = 256;
  auto textureDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:1 height:1 mipmapped:NO];
  textureDesc.storageMode = MTLStorageModePrivate;
  textureDesc.usage = MTLTextureUsageRenderTarget;
  const auto output = [c.device newTextureWithDescriptor:textureDesc];
  const auto result = [c.device newBufferWithLength:rowBytes options:MTLResourceStorageModeShared];
  if (!vertex || !fragment || !output || !result) return false;
  auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
  pass.colorAttachments[0].texture = output;
  pass.colorAttachments[0].loadAction = MTLLoadActionClear;
  pass.colorAttachments[0].storeAction = MTLStoreActionStore;

  auto desc = [MTLRenderPipelineDescriptor new];
  desc.vertexFunction = vertex;
  desc.fragmentFunction = fragment;
  desc.colorAttachments[0].pixelFormat = format;
  NSError* error = nil;
  const auto pipeline = [c.device newRenderPipelineStateWithDescriptor:desc error:&error];
  if (!pipeline) return fprintf(stderr, "Integer fragment pipeline: %s\n", error.localizedDescription.UTF8String), false;
  auto commands = [c.queue commandBuffer];
  auto render = [commands renderCommandEncoderWithDescriptor:pass];
  [render setRenderPipelineState:pipeline];
  [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [render endEncoding];
  auto blit = [commands blitCommandEncoder];
  [blit copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(1, 1, 1) toBuffer:result destinationOffset:0
    destinationBytesPerRow:rowBytes destinationBytesPerImage:rowBytes];
  [blit endEncoding];
  return complete(commands) && compare(static_cast<const uint32_t*>(result.contents), expected.data(), expected.size());
}

bool integerVarying(const Context& c, const char* fragment) {
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  const auto library = translate(c, fragment, options);
  const auto vertex = [c.reference newFunctionWithName:@"integerVaryingVertex"];
  const std::array<uint32_t, 4> expected{40321, 62001, 247, 129};
  return library &&
         readUintFragment(c, vertex, [c.reference newFunctionWithName:@"integerVarying"], expected) &&
         readUintFragment(c, vertex, [library newFunctionWithName:@"main"], expected);
}

bool viewIndex(const Context& c, const char* fragment) {
  const auto vertex = [c.reference newFunctionWithName:@"textureVertex"];
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  const auto library = translate(c, fragment, options);
  const std::array<uint32_t, 4> expected{1, 0, 13, 1};
  return library &&
         readUintFragment(c, vertex, [c.reference newFunctionWithName:@"viewZero"], expected) &&
         readUintFragment(c, vertex, [library newFunctionWithName:@"main"], expected);
}

bool drawParameters(const Context& c, const char* vertex) {
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  options.vertexIndexRelativeToBase = false;
  const auto native = translate(c, vertex, options);
  options.vertexIndexRelativeToBase = true;
  const auto relative = translate(c, vertex, options);
  if (!native || !relative) return false;

  constexpr auto format = MTLPixelFormatRGBA32Uint;
  constexpr size_t rowBytes = 256;
  using Pixel = std::array<uint32_t, 4>;
  using Draws = std::array<Pixel, 2>;
  const uint16_t indices[] = {6, 7, 8};
  const auto indexBuffer =
      [c.device newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
  auto textureDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:1 height:1 mipmapped:NO];
  textureDesc.usage = MTLTextureUsageRenderTarget;
  textureDesc.storageMode = MTLStorageModePrivate;
  const auto output = [c.device newTextureWithDescriptor:textureDesc];
  const auto readback = [c.device newBufferWithLength:2 * rowBytes options:MTLResourceStorageModeShared];
  if (!indexBuffer || !output || !readback) return false;
  auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
  pass.colorAttachments[0].texture = output;
  pass.colorAttachments[0].loadAction = MTLLoadActionClear;
  pass.colorAttachments[0].storeAction = MTLStoreActionStore;

  auto run = [&](id<MTLFunction> function, const Draws& expected) {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = function;
    desc.fragmentFunction = [c.reference newFunctionWithName:@"drawParametersFragment"];
    desc.colorAttachments[0].pixelFormat = format;
    NSError* error = nil;
    const auto pipeline = [c.device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) return fprintf(stderr, "Draw parameters pipeline: %s\n", error.localizedDescription.UTF8String), false;

    auto commands = [c.queue commandBuffer];
    for (unsigned draw = 0; draw < expected.size(); ++draw) {
      auto renderer = [commands renderCommandEncoderWithDescriptor:pass];
      [renderer setRenderPipelineState:pipeline];
      if (draw == 0) {
        [renderer drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:6 vertexCount:3 instanceCount:1 baseInstance:5];
      } else {
        [renderer drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:indexBuffer indexBufferOffset:0 instanceCount:1 baseVertex:-3 baseInstance:11];
      }
      [renderer endEncoding];
      auto blit = [commands blitCommandEncoder];
      [blit copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(1, 1, 1) toBuffer:readback destinationOffset:draw * rowBytes
        destinationBytesPerRow:rowBytes destinationBytesPerImage:rowBytes];
      [blit endEncoding];
    }
    if (!complete(commands)) return false;
    const auto* bytes = static_cast<const uint8_t*>(readback.contents);
    for (unsigned draw = 0; draw < expected.size(); ++draw)
      if (!compare(reinterpret_cast<const uint32_t*>(bytes + draw * rowBytes), expected[draw].data(), 4))
        return false;
    return true;
  };

  const Draws expected = {{{2, 5, 6, 5}, {1, 11, uint32_t(-3), 11}}};
  const Draws expectedRelative = {{{0, 5, 6, 5}, {2, 11, uint32_t(-3), 11}}};
  return run([c.reference newFunctionWithName:@"drawParametersVertex"], expected) &&
         run([native newFunctionWithName:@"main"], expected) &&
         run([relative newFunctionWithName:@"main"], expectedRelative);
}

bool render(const Context& c, const char* vertex, const char* fragment) {
  auto options = c.options;
  options.graphicsBindingMode = spirv2air::GraphicsBindingMode::Direct;
  options.vertexIndexRelativeToBase = false;
  const auto vertexLibrary = translate(c, vertex, options);
  options.bindings = {{2, 5, 0, 2}, {2, 7, 0, 0, 4}, {2, 8, 0, 6, 3}, {2, 9, 0, 7},
                      {2, 10, 0, 8}, {2, 11, 0, 9}, {2, 12, 0, 0, 5}, {2, 13, 0, 10}};
  const auto fragmentLibrary = translate(c, fragment, options);
  if (!vertexLibrary || !fragmentLibrary) return false;
  auto pipeline = [&](id<MTLFunction> vtx, id<MTLFunction> frag, MTLPixelFormat format = MTLPixelFormatRGBA32Uint,
                      NSUInteger samples = 1) -> id<MTLRenderPipelineState> {
    if (!vtx || !frag) return fprintf(stderr, "Missing render function\n"), nil;
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = vtx;
    desc.fragmentFunction = frag;
    desc.colorAttachments[0].pixelFormat = format;
    desc.rasterSampleCount = samples;
    NSError* error = nil;
    auto result = [c.device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!result) fprintf(stderr, "Render pipeline: %s\n", error.localizedDescription.UTF8String);
    return result;
  };
  const auto referenceVertex = [c.reference newFunctionWithName:@"textureVertex"];
  const auto reference = pipeline(referenceVertex, [c.reference newFunctionWithName:@"textureFragment"]);
  const auto translated = pipeline([vertexLibrary newFunctionWithName:@"main"],
                                   [fragmentLibrary newFunctionWithName:@"main"]);
  if (!reference || !translated) return false;
  constexpr unsigned side = 8, area = side * side, channels = 4;
  auto input = texture(c, MTLPixelFormatR8Unorm, side, 1, MTLTextureUsageShaderRead);
  auto descriptor = [MTLSamplerDescriptor new];
  descriptor.minFilter = descriptor.magFilter = MTLSamplerMinMagFilterNearest;
  auto sampler = [c.device newSamplerStateWithDescriptor:descriptor];
  descriptor.compareFunction = MTLCompareFunctionLess;
  auto comparisonSampler = [c.device newSamplerStateWithDescriptor:descriptor];
  auto clear = [c.queue commandBuffer];
  auto depthPass = [MTLRenderPassDescriptor renderPassDescriptor];
  depthPass.depthAttachment.loadAction = MTLLoadActionClear;
  depthPass.depthAttachment.storeAction = MTLStoreActionStore;
  auto makeDepth = [&](MTLTextureType type, unsigned layers, unsigned faces, unsigned height) -> id<MTLTexture> {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                   width:side height:height mipmapped:NO];
    desc.textureType = type;
    desc.arrayLength = layers;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    auto depth = [c.device newTextureWithDescriptor:desc];
    if (!depth) return nil;
    depthPass.depthAttachment.texture = depth;
    for (unsigned layer = 0; layer < layers; ++layer) {
      for (unsigned face = 0; face < faces; ++face) {
        const bool deep = (layer == 1) != (faces == 6 && face == 0);
        depthPass.depthAttachment.slice = layer * faces + face;
        depthPass.depthAttachment.clearDepth = type == MTLTextureType2D ? 0.5 : deep ? 0.75 : 0.25;
        [[clear renderCommandEncoderWithDescriptor:depthPass] endEncoding];
      }
    }
    return depth;
  };
  auto depth = makeDepth(MTLTextureType2D, 1, 1, side);
  auto depthArray = makeDepth(MTLTextureType2DArray, 2, 1, side / 2);
  auto depthCube = makeDepth(MTLTextureTypeCube, 1, 6, side);
  auto depthCubeArray = makeDepth(MTLTextureTypeCubeArray, 2, 6, side);
  if (!input || !sampler || !comparisonSampler || !depth || !depthArray || !depthCube || !depthCubeArray) return false;
  constexpr unsigned samples = 4;
  const auto fill = pipeline(referenceVertex, [c.reference newFunctionWithName:@"fillMultisample"],
                             MTLPixelFormatRGBA8Uint, samples);
  auto msDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint
                                                                   width:side height:side mipmapped:NO];
  msDesc.textureType = MTLTextureType2DMultisample;
  msDesc.sampleCount = samples;
  msDesc.storageMode = MTLStorageModePrivate;
  msDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  auto multisampled = [c.device newTextureWithDescriptor:msDesc];
  if (!fill || !multisampled) return false;
  auto msPass = [MTLRenderPassDescriptor renderPassDescriptor];
  msPass.colorAttachments[0].texture = multisampled;
  msPass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
  msPass.colorAttachments[0].storeAction = MTLStoreActionStore;
  auto msEncoder = [clear renderCommandEncoderWithDescriptor:msPass];
  [msEncoder setRenderPipelineState:fill];
  [msEncoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [msEncoder endEncoding];
  if (!complete(clear)) return false;
  std::array<uint8_t, area> texels;
  for (unsigned i = 0; i < area; ++i) texels[i] = static_cast<uint8_t>(3 * i + 7);
  const MTLRegion region = MTLRegionMake2D(0, 0, side, side);
  [input replaceRegion:region mipmapLevel:0 withBytes:texels.data() bytesPerRow:side];
  auto run = [&](id<MTLRenderPipelineState> state, std::array<uint32_t, area * channels>& pixels) {
    auto target = texture(c, MTLPixelFormatRGBA32Uint, side, 1, MTLTextureUsageRenderTarget);
    if (!target) return false;
    auto commands = [c.queue commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:state];
    [encoder setFragmentTexture:input atIndex:2];
    [encoder setFragmentSamplerState:sampler atIndex:4];
    [encoder setFragmentTexture:depth atIndex:6];
    [encoder setFragmentSamplerState:comparisonSampler atIndex:3];
    [encoder setFragmentTexture:depthArray atIndex:7];
    [encoder setFragmentTexture:depthCube atIndex:8];
    [encoder setFragmentTexture:depthCubeArray atIndex:9];
    [encoder setFragmentSamplerState:comparisonSampler atIndex:5];
    [encoder setFragmentTexture:multisampled atIndex:10];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    if (!complete(commands)) return false;
    [target getBytes:pixels.data() bytesPerRow:side * channels * sizeof(uint32_t) fromRegion:region mipmapLevel:0];
    return true;
  };
  std::array<uint32_t, area * channels> expected, actual;
  if (!run(reference, expected) || !run(translated, actual) || !compare(actual.data(), expected.data(), actual.size()))
    return false;
  unsigned drawn = 0;
  uint32_t anyPassing = 0, allPassing = 15;
  constexpr uint32_t extents = ((3 * side) << 8) | ((2 * side + side / 2) << 16) | (5 << 24);
  for (unsigned i = 0; i < area; ++i) {
    const auto* pixel = actual.data() + i * channels;
    if ((pixel[3] & 255u) != 1) continue;
    ++drawn;
    if ((pixel[2] & ~255u) != extents) return fprintf(stderr, "Incorrect depth texture extents\n"), false;
    const uint32_t sampleValue = i + area * ((i % side) & (samples - 1));
    if ((pixel[3] >> 8) != (sampleValue | (samples << 8)))
      return fprintf(stderr, "Incorrect multisample read at pixel %u\n", i), false;
    const uint32_t compareBits = (pixel[1] >> 8) & 15u;
    anyPassing |= compareBits;
    allPassing &= compareBits;
  }
  if (drawn != area * 3 / 4) return fprintf(stderr, "Unexpected pixel coverage: %u of %u drawn\n", drawn, area), false;
  if (anyPassing != 15 || allPassing != 0)
    return fprintf(stderr, "Each depth shape must yield both comparison outcomes\n"), false;
  printf("Texture sampling, gather, MSAA fetch, interpolants and discard: %u matching pixels (%u discarded)\n",
         area, area - drawn);
  return true;
}

}  // namespace

int main(int argc, const char** argv) {
  @autoreleasepool {
    if (argc >= 7) {
      const std::string_view scenario = argv[1], platform = argv[2];
      spirv2air::Options options;
      options.minOsMajor = std::atoi(argv[3]);
      options.minOsMinor = std::atoi(argv[4]);
      if (platform == "ios") options.platform = spirv2air::Platform::IOS;
      else if (platform != "macos") return fprintf(stderr, "Unknown platform: %s\n", argv[2]), 2;
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device) return fprintf(stderr, "No Metal device\n"), 2;
      NSError* error = nil;
      auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[5]]];
      auto reference = [device newLibraryWithURL:url error:&error];
      if (!reference) return fprintf(stderr, "Apple reference: %s\n", error.localizedDescription.UTF8String), 2;
      Context context{device, [device newCommandQueue], reference, options};
      if (!context.queue) return fprintf(stderr, "Cannot create Metal command queue\n"), 2;
      if (scenario == "control" && argc == 7) return control(context, argv[6]) ? 0 : 1;
      if (scenario == "local_copy" && argc == 7)
        return compareFourWorkgroups(context, argv[6], "main", @"localCopy") ? 0 : 1;
      if (scenario == "expect_assume" && argc == 7)
        return compareFourWorkgroups(context, argv[6], "main", @"expectAssume") ? 0 : 1;
      if (scenario == "device_index" && argc == 7)
        return compareFourWorkgroups(context, argv[6], "main", @"deviceIndex") ? 0 : 1;
      if (scenario == "private_fences" && argc == 7) return privateFences(context, argv[6]) ? 0 : 1;
      if (scenario == "entry_fence" && argc == 7) return compareFourWorkgroups(context, argv[6], "localStores", @"entryFence") ? 0 : 1;
      if (scenario == "aggregate" && argc == 7) return aggregate(context, argv[6]) ? 0 : 1;
      if (scenario == "scalar_layout" && argc == 7) return scalarLayout(context, argv[6]) ? 0 : 1;
      if (scenario == "storage_buffer_array" && argc == 7) return storageBufferArray(context, argv[6]) ? 0 : 1;
      if (scenario == "array_length" && argc == 7) return arrayLength(context, argv[6]) ? 0 : 1;
      if (scenario == "descriptor_alias" && argc == 7) return descriptorAlias(context, argv[6]) ? 0 : 1;
      if (scenario == "variable_pointers" && argc == 7) return variablePointers(context, argv[6]) ? 0 : 1;
      if (scenario == "storage" && argc == 7) return storage(context, argv[6]) ? 0 : 1;
      if (scenario == "volatile_image_read" && argc == 7) return volatileImageRead(context, argv[6]) ? 0 : 1;
      if (scenario == "storage_cube" && argc == 7) return storageCube(context, argv[6]) ? 0 : 1;
      if (scenario == "formatless_storage" && argc == 7) {
        if (device.readWriteTextureSupport == MTLReadWriteTextureTierNone) return 77;
        return formatlessStorage(context, argv[6]) ? 0 : 1;
      }
      if (scenario == "packed_texel_buffer" && argc == 7) return packedTexelBuffer(context, argv[6]) ? 0 : 1;
      if (scenario == "subgroup" && argc == 7) return standardSubgroup(context, argv[6]) ? 0 : 1;
      if (scenario == "dual_source" && argc == 7) return dualSource(context, argv[6]) ? 0 : 1;
      if (scenario == "empty_compute" && argc == 7) return emptyCompute(context, argv[6]) ? 0 : 1;
      if (scenario == "pixel_interlock" && argc == 7) {
        if (!device.rasterOrderGroupsSupported) return 77;
        return pixelInterlock(context, argv[6]) ? 0 : 1;
      }
      if (scenario == "sample_position" && argc == 8) return samplePosition(context, argv[6], argv[7]) ? 0 : 1;
      if (scenario == "float_controls" && argc == 8) return floatControls(context, argv[6], argv[7]) ? 0 : 1;
      if (scenario == "matrix_inverse" && argc == 7) return matrixInverse(context, argv[6]) ? 0 : 1;
      if (scenario == "hlsl_counter" && argc == 7) return hlslCounter(context, argv[6]) ? 0 : 1;
      if (scenario == "intel_integer" && argc == 7) return intelInteger(context, argv[6]) ? 0 : 1;
      if (scenario == "bitfields" && argc == 7) return bitfields(context, argv[6]) ? 0 : 1;
      if (scenario == "standard_math" && argc == 7) return standardMath(context, argv[6]) ? 0 : 1;
      if (scenario == "standard_texture" && argc == 7) return standardTexture(context, argv[6]) ? 0 : 1;
      if (scenario == "integer_sampling" && argc == 7) return integerSampling(context, argv[6]) ? 0 : 1;
      if (scenario == "integer_varying" && argc == 7) return integerVarying(context, argv[6]) ? 0 : 1;
      if (scenario == "view_index" && argc == 7) return viewIndex(context, argv[6]) ? 0 : 1;
      if (scenario == "draw_parameters" && argc == 7) return drawParameters(context, argv[6]) ? 0 : 1;
      if (scenario == "render" && argc == 8) return render(context, argv[6], argv[7]) ? 0 : 1;
    }
    return fprintf(stderr, "usage: offline_gpu CASE macos|ios MAJOR MINOR REFERENCE.metallib SPIR-V [ENTRY | FRAGMENT.spv]\n"), 2;
  }
}

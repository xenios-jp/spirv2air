#include <metal_stdlib>
using namespace metal;

static uint transform(uint value, uint lane) {
    uint adjustment = 19u + 2u;
    if ((value & 7u) == 0u) return value ^ adjustment;
    uint acc = value;
    for (uint i = 0; i < (value & 3u) + 1u; ++i) acc = (acc * 13u + i) ^ adjustment;
    return acc + lane;
}

[[max_total_threads_per_threadgroup(8)]]
kernel void control(device const uint* input [[buffer(5)]], device atomic_uint* output [[buffer(3)]],
                    uint index [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint scratch[8];
    uint mixed = transform(input[index], lane);
    atomic_store_explicit(&scratch[lane], mixed, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint neighbor = atomic_load_explicit(&scratch[(lane + 1u) & 7u], memory_order_relaxed);
    atomic_store_explicit(&output[index], mixed, memory_order_relaxed);
    atomic_fetch_add_explicit(&output[index], neighbor, memory_order_relaxed);
    atomic_fetch_sub_explicit(&output[index], 1u, memory_order_relaxed);
}

[[max_total_threads_per_threadgroup(1)]]
kernel void expectAssume(device uint* output [[buffer(0)]], uint group [[threadgroup_position_in_grid]]) {
    output[group] = 37u + group;
}

[[max_total_threads_per_threadgroup(1)]]
kernel void localCopy(device uint* output [[buffer(0)]], uint group [[threadgroup_position_in_grid]]) {
    uint2 source = uint2(37, group);
    uint2 copy = source;
    output[group] = copy.x + copy.y;
}

[[max_total_threads_per_threadgroup(1)]]
kernel void deviceIndex(device uint* output [[buffer(0)]], uint group [[threadgroup_position_in_grid]]) {
    constexpr uint deviceIndex = 0;
    output[group] = 37u + group + deviceIndex;
}

[[max_total_threads_per_threadgroup(4)]]
kernel void privateFences() {
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

[[max_total_threads_per_threadgroup(1)]]
kernel void entryFence(device uint* output [[buffer(0)]], uint index [[threadgroup_position_in_grid]]) {
    struct Cell {
        bool3 flags;
        uint value;
    };
    threadgroup Cell scratch;
    scratch.flags = bool3(true, false, true);
    scratch.value = 37u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool3 flags = scratch.flags;
    output[index] = flags.x && !scratch.flags.y ? scratch.value + index : 0u;
}

[[max_total_threads_per_threadgroup(4)]]
kernel void aggregate(device uint* output [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    for (uint record = 0; record < 2; ++record) {
        device uint* cell = output + 40 * index + 20 * record;
        for (uint row = 0; row < 3; ++row) {
            cell[row * 4] = as_type<uint>(float(index + row));
            cell[row * 4 + 1] = as_type<uint>(float(index + row + 6));
        }
        cell[12] = index;
        cell[16] = index + 7;
    }
}

[[max_total_threads_per_threadgroup(8)]]
kernel void storage(texture2d_array<int, access::read> signedImage [[texture(4)]],
                    texture2d_array<uint, access::read> unsignedImage [[texture(1)]],
                    texture2d_array<uint, access::write> output [[texture(5)]],
                    uint3 position [[thread_position_in_grid]]) {
    int a = signedImage.read(position.xy, position.z).r;
    uint b = unsignedImage.read(position.xy, position.z).r;
    uint packed = (signedImage.get_array_size() << 16) | (uint(a + 128) << 8) | b;
    output.write(uint4(packed, 0, 0, 0), position.xy, position.z);
}

struct ScalarCell {
    uint header;
    packed_float3 vectors[2];
    uchar paddingByte;
    packed_uchar3 bytes;
    packed_float3 columns[2];
    packed_float2 rows[3];
    uint tail;
};

struct ScalarInput {
    ScalarCell cell;
    uint padding[2];
};

static_assert(sizeof(ScalarCell) == 84 && sizeof(ScalarInput) == 92, "scalar array strides");
static_assert(__builtin_offsetof(ScalarCell, vectors) == 4 &&
              __builtin_offsetof(ScalarCell, columns) == 32 &&
              __builtin_offsetof(ScalarCell, rows) == 56 &&
              __builtin_offsetof(ScalarCell, tail) == 80, "scalar member offsets");

kernel void scalarLayout(constant ScalarInput* input [[buffer(5)]],
                         device ScalarCell* output [[buffer(3)]],
                         uint index [[thread_position_in_grid]]) {
    constant ScalarCell& src = input[index ^ 1u].cell;
    device ScalarCell& dst = output[index];
    uint column = index & 1u;
    float3 replacement = src.vectors[column];
    dst.bytes = packed_uchar3(uchar3(src.bytes) + uchar3(1));
    dst.vectors[0] = replacement;
    dst.vectors[1] = packed_float3(src.rows[0][column], src.rows[1][column], src.rows[2][column]);
    for (uint c = 0; c < 2; ++c)
        dst.columns[c] = packed_float3(src.rows[0][c], src.rows[1][c], src.rows[2][c]);
    for (uint r = 0; r < 3; ++r) {
        float2 row = float2(src.columns[0][r], src.columns[1][r]);
        row[column] = replacement[r];
        dst.rows[r] = row;
    }
}

struct RasterData {
    float4 position [[position]];
    float2 uv [[user(locn0), center_no_perspective]];
    float2 secondaryUV [[user(locn1), center_no_perspective]];
    uint tag [[user(locn2), flat]];
};

struct ArrayRecord { uint source; uint target; };

kernel void storageBufferArray(device ArrayRecord* first [[buffer(4)]],
                               device ArrayRecord* second [[buffer(5)]],
                               device ArrayRecord* third [[buffer(6)]],
                               uint3 group [[threadgroup_position_in_grid]]) {
    device ArrayRecord* descriptors[3] = {first, second, third};
    device ArrayRecord& record = *descriptors[(group.x + 2u) % 3u];
    record.target = record.source + group.x + 7u;
}

vertex RasterData textureVertex(uint index [[vertex_id]]) {
    const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
    float2 xy = positions[index];
    float2 uv = (xy + 1) * 0.5;
    return {float4(xy, 0.5, 1), uv, float2(1 - uv.x, uv.y), index + 23};
}

struct NarrowIntegerVaryings {
    float4 position [[position]];
    uchar2 small [[user(locn0)]];
    ushort2 large [[user(locn1)]];
};

vertex NarrowIntegerVaryings integerVaryingVertex(uint index [[vertex_id]]) {
    const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
    return {float4(positions[index], 0.5, 1),
            uchar2(247u - index * 20u, 129u + index * 7u),
            ushort2(40321u + index * 200u, 62001u - index * 300u)};
}

fragment uint4 integerVarying(NarrowIntegerVaryings in [[stage_in]]) {
    return uint4(uint2(in.large), uint2(in.small));
}

kernel void emptyCompute() {}

struct InterlockRasterData {
    float4 position [[position]];
    uint token [[user(locn0), flat]];
};
vertex InterlockRasterData interlockVertex(uint index [[vertex_id]], uint instance [[instance_id]]) {
    const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
    return {float4(positions[index], 0.5, 1), instance + 1};
}

fragment void interlockBuffers(InterlockRasterData in [[stage_in]],
                               device uint* counts [[buffer(3), raster_order_group(0)]],
                               device uint* trace [[buffer(5), raster_order_group(0)]],
                               device uint* scratch [[buffer(7)]]) {
    uint x = uint(in.position.x);
    uint index = in.token * 4u + x;
    scratch[index] = in.token * 10u + x;
    uint count = counts[x];
    trace[x] = trace[x] * 3u + (count * 2u + in.token);
    counts[x] = count + 1u;
    scratch[index] += 7u;
}

fragment float4 samplePosition(float4 position [[position]], uint sample [[sample_id]]) {
    float2 coordinate = get_sample_position(sample);
    return float4(coordinate, fract(position.x + (coordinate.x - 0.5f)), float(sample));
}

kernel void readSamplePositions(texture2d_ms<float, access::read> source [[texture(0)]],
                                device float4* output [[buffer(0)]],
                                uint sample [[thread_position_in_grid]]) {
    output[sample] = source.read(uint2(0), sample);
}

kernel void packedTexelBuffer(texture2d<uint> source [[texture(0)]],
                             texture2d<int, access::read> signedSource [[texture(1)]],
                             texture2d<float, access::write> target [[texture(2)]],
                             texture2d<uint, access::read_write> readWrite [[texture(3)]],
                             uint index [[thread_position_in_grid]]) {
    uint2 pixel = uint2(index % 4096u, index / 4096u);
    uint4 value = source.read(pixel) + readWrite.read(pixel);
    readWrite.write(value, pixel);
    readWrite.fence();
    target.write(float4(float(signedSource.read(pixel).x) + float(readWrite.read(pixel).x), 0, 0, 0), pixel);
}

kernel void readStorageSamples(texture2d_ms<float, access::read> source [[texture(0)]],
                               texture2d_ms<float, access::read> query [[texture(1)]],
                               device float4* output [[buffer(0)]],
                               uint sample [[thread_position_in_grid]]) {
    float4 value = source.read(uint2(0), sample);
    value.z = float(query.get_num_samples());
    output[sample] = value;
}

fragment int4 integerSampling(texture2d<int> signedTexture [[texture(0)]],
                              texture2d<uint> unsignedTexture [[texture(1)]],
                              sampler nearestSampler [[sampler(0)]]) {
    const float2 uv(0.5f);
    int x = signedTexture.sample(nearestSampler, uv, level(0)).r;
    int y = signedTexture.gather(nearestSampler, uv, int2(0), component::y).y;
    uint z = unsignedTexture.sample(nearestSampler, uv, level(0)).r;
    uint w = unsignedTexture.gather(nearestSampler, uv, int2(0), component::w).z;
    return int4(x, y, as_type<int>(z), as_type<int>(w));
}

fragment uint4 fillMultisample(float4 position [[position]], uint sampleIndex [[sample_id]]) {
    uint2 xy = uint2(position.xy);
    return uint4(xy.x + 8u * xy.y + 64u * sampleIndex, 0, 0, 0);
}

fragment uint4 textureFragment(RasterData in [[stage_in]], texture2d<float> source [[texture(2)]],
                               sampler sourceSampler [[sampler(4)]],
                               depth2d<float> depth [[texture(6)]], sampler compare [[sampler(3)]],
                               depth2d_array<float> depthArray [[texture(7)]],
                               depthcube<float> depthCube [[texture(8)]],
                               depthcube_array<float> depthCubeArray [[texture(9)]],
                               sampler compareShapes [[sampler(5)]],
                               texture2d_ms<uint> multisampled [[texture(10)]]) {
    uint sum = uint(in.position.x) + uint(in.position.y);
    if ((sum & 3u) == 2u) discard_fragment();
    float red = (source.sample(sourceSampler, in.uv / 2, level(0)).r +
                 source.sample(sourceSampler, in.secondaryUV, level(0)).r) * 0.5;
    uint2 xy = uint2(in.position.xy);
    float fetched = source.read(xy, 0).r;
    uint comparison = uint(depth.sample_compare(compare, in.uv / 2, 0.6 / 2)) * 64 +
                      uint(depth.sample_compare(compare, in.uv, 0.7, level(0))) * 128;
    uint layer = uint(in.position.x) & 1u;
    float3 direction = float3((uint(in.position.y) & 1u) ? 1.0 : -1.0, 0.0, 0.0);
#if defined(__METAL_MACOS__) && __METAL_VERSION__ < 230
    comparison |= uint(depthArray.sample_compare(compareShapes, in.uv, layer, 0.5, level(0), int2(1, 0))) << 8;
#else
    comparison |= uint(depthArray.sample_compare(compareShapes, in.uv, layer, 0.5,
                                                  gradient2d(float2(0), float2(0)), int2(1, 0))) << 8;
#endif
    comparison |= uint(depthCube.sample_compare(compareShapes, direction, 0.5)) << 9;
    comparison |= uint(depthCubeArray.sample_compare(compareShapes, direction, layer, 0.5, level(0))) << 10;
    comparison |= uint(depthCubeArray.gather_compare(compareShapes, direction, layer, 0.5).x) << 11;

    uint3 extents = uint3(depthArray.get_width(0), depthArray.get_height(0), depthArray.get_array_size()) +
                    uint3(depthCube.get_width(0), depthCube.get_height(0), depthCube.get_num_mip_levels()) +
                    uint3(depthCubeArray.get_width(0), depthCubeArray.get_height(0), depthCubeArray.get_array_size());
    uint packedSize = (extents.x << 8) | (extents.y << 16) | (extents.z << 24);
    float4 gathered = float4(source.gather(sourceSampler, in.uv, int2(0, 0)).w,
                             source.gather(sourceSampler, in.uv, int2(1, 0)).w,
                             source.gather(sourceSampler, in.uv, int2(0, 1)).w,
                             source.gather(sourceSampler, in.uv, int2(-1, 0)).w);
    uint4 gatherBytes = uint4(gathered * 255 + 0.5);
    uint gatherRG = (gatherBytes.x << 16) | (gatherBytes.y << 24);
    uint gatherBA = (gatherBytes.z << 16) | (gatherBytes.w << 24);
    uint sampleValue = multisampled.read(xy, xy.x & 3u).x;
    uint packedSamples = 1u | (sampleValue << 8) | (multisampled.get_num_samples() << 16);
    return uint4((uint(red * 255 + 0.5) + 37) | gatherRG, (in.tag + comparison) | gatherBA,
                 uint(fetched * 255 + 0.5) | packedSize, packedSamples);
}

kernel void arrayLength(const device uint* first [[buffer(2)]],
                        const device uint* second [[buffer(3)]],
                        device uint* output [[buffer(4)]],
                        constant uint2* sizes [[buffer(0)]],
                        uint index [[threadgroup_position_in_grid]]) {
  const device uint* selected = index == 0 ? first : second;
  const ulong size = as_type<ulong>(sizes[2 + index]);
  const ulong bytes = size > 16 ? size - 16 : 0;
  output[index] = selected[0] + uint(bytes / 12);
}

fragment float4 inputAttachment(float4 position [[position]],
                                texture2d<float> source [[texture(0)]],
                                texture2d_ms<float> sourceMS [[texture(1)]],
                                uint sample [[sample_id]]) {
  const uint2 pixel = uint2(position.xy);
  return (source.read(pixel) + sourceMS.read(pixel, sample)) + sourceMS.read(pixel, 2);
}

kernel void descriptorAlias(device uint* data [[buffer(4)]]) {
  data[1] = data[0] + 3;
  data[2] = data[1] * 2;
}

fragment float4 descriptorImageAlias(float4 position [[position]],
                                     texture2d<float> image [[texture(2)]],
                                     sampler state [[sampler(3)]]) {
  const float4 value = image.sample(state, position.xy * 0.5);
  return value + value;
}

struct PaddedWord {
    uint value;
    uint padding[3];
};

[[max_total_threads_per_threadgroup(4)]]
kernel void variablePointers(device const uchar* rawA [[buffer(0)]],
                             device const uchar* rawB [[buffer(1)]],
                             device uint4* output [[buffer(2)]],
                             uint lane [[thread_index_in_threadgroup]]) {
    device const PaddedWord* a = reinterpret_cast<device const PaddedWord*>(rawA);
    device const PaddedWord* b = reinterpret_cast<device const PaddedWord*>(rawB);
    device const PaddedWord* selected = (lane & 1u) ? b + lane : a + lane;
    device const PaddedWord* nullable = lane == 3u ? nullptr : selected;
    device const PaddedWord* chosen = lane < 2u ? selected : a + lane;
    device const PaddedWord* next = a + lane + 1u;
    uint word = chosen->value;
    uint flags = (selected == a + lane ? 1u : 0u) |
                 (nullable == nullptr ? 2u : 0u) |
                 (next - 1 != a + lane ? 4u : 0u);

    threadgroup uint scratch[4];
    threadgroup uint* here = scratch + lane;
    *here = word;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sharedLane = uint(here - (scratch + 3) + 3);
    output[lane] = uint4(word, scratch[(lane + 1u) & 3u], uint(a - next), flags | (sharedLane << 8));
}

fragment float4 standardTexture(float4 position [[position]],
                                texture1d<float> source [[texture(0)]],
                                texture1d<int> signed1D [[texture(1)]],
                                texture2d<int> signed2D [[texture(2)]],
                                sampler nearestSampler [[sampler(0)]],
                                texture2d_array<int> layers [[texture(4)]],
                                texture3d<uint> volume [[texture(5)]]) {
    float v = position.x * position.y;
    float2 pixel = floor(position.xy);
    bool right = (uint(pixel.x) & 1u) != 0;
    bool bottom = (uint(pixel.y) & 1u) != 0;
    float dx = quad_shuffle(v, 1) - quad_shuffle(v, 0);
    float dy = quad_shuffle(v, 2) - quad_shuffle(v, 0);
    float fineDx = bottom ? quad_shuffle(v, 3) - quad_shuffle(v, 2) : dx;
    float fineDy = right ? quad_shuffle(v, 3) - quad_shuffle(v, 1) : dy;
    float value = source.sample(nearestSampler, position.x / 8.0f).x;
    int a = signed1D.read(uint(pixel.x)).x;
    int b = signed2D.read(uint2(pixel)).x;
    int arrayValue = layers.read(uint2(pixel), uint(pixel.x) & 1u).x;
    int volumeValue = int(volume.read(uint3(uint2(pixel), uint(pixel.y) & 1u)).x);
    if (pixel.y == 0) discard_fragment();
    return float4(value, float(a + b + arrayValue + volumeValue), abs(dx) + abs(dy), abs(fineDx) + abs(fineDy));
}

[[max_total_threads_per_threadgroup(1)]]
kernel void hlslCounter(device uint* output [[buffer(0)]], device atomic_uint* counter [[buffer(1)]]) {
    uint index = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    output[index] = 77u;
}

[[max_total_threads_per_threadgroup(1)]]
kernel void intelInteger(device const uint2* input [[buffer(0)]], device uint* output [[buffer(1)]],
                         uint group [[threadgroup_position_in_grid]]) {
    const uint a = input[group].x, b = input[group].y;
    const int x = as_type<int>(a), y = as_type<int>(b);
    output += 14 * group;
    output[0] = clz(a);
    output[1] = ctz(a);
    output[2] = absdiff(x, y);
    output[3] = absdiff(a, b);
    output[4] = as_type<uint>(addsat(x, y));
    output[5] = addsat(a, b);
    output[6] = as_type<uint>(hadd(x, y));
    output[7] = hadd(a, b);
    output[8] = as_type<uint>(rhadd(x, y));
    output[9] = rhadd(a, b);
    output[10] = as_type<uint>(subsat(x, y));
    output[11] = subsat(a, b);
    output[12] = a * as_type<uint>(int(short(b)));
    output[13] = a * uint(ushort(b));
}

[[max_total_threads_per_threadgroup(1)]]
kernel void bitfields(device const uint4* input [[buffer(0)]], device uint4* output [[buffer(1)]],
                      uint index [[thread_position_in_grid]]) {
    const uint4 row = input[index];
    const int signedBase = as_type<int>(row.x);
    const int signedExtract = row.w ? extract_bits(signedBase, row.z, row.w) : 0;
    const uint unsignedExtract = row.w ? extract_bits(row.x, row.z, row.w) : 0u;
    const uint inserted = row.w ? insert_bits(row.x, row.y, row.z, row.w) : row.x;
    const uint signFolded = signedBase < 0 ? ~row.x : row.x;
    output[2 * index] = uint4(reverse_bits(row.x), popcount(row.x), as_type<uint>(signedExtract), unsignedExtract);
    output[2 * index + 1] = uint4(inserted, 31u - clz(signFolded), 31u - clz(row.x),
                                  row.x ? ctz(row.x) : 0xffffffffu);
}

struct StandardMathResult {
    atomic_int counter;
    int oldValue;
    float det;
    float fused;
    float fraction;
    float whole;
};
kernel void standardMath(device const float4x4& m [[buffer(0)]],
                         device StandardMathResult& out [[buffer(1)]]) {
    out.oldValue = atomic_exchange_explicit(&out.counter, 9, memory_order_relaxed);
    out.det = determinant(m);
    out.fused = fma(m[0][0], m[1][1], m[2][2]);
    float whole;
    out.fraction = modf(m[1][2], whole);
    out.whole = whole;
}

struct FloatControlValues {
    float single[20];
    half narrow[4];
};

kernel void floatControls(device const FloatControlValues& in [[buffer(0)]],
                          device FloatControlValues& out [[buffer(1)]]) {
#pragma clang fp contract(off)
    const float x = in.single[0], y = in.single[1];
    const float signedZero = in.single[3];
    // Use precise float intrinsics before narrowing to preserve the sign of zero.
    const float h = float(in.narrow[0]);
    out.single[0] = cos(x);
    out.single[1] = sin(x);
    out.single[2] = tan(x);
    out.single[3] = acos(x);
    out.single[4] = asin(x);
    out.single[5] = atan(x);
    out.single[6] = exp(x);
    out.single[7] = exp2(x);
    out.single[8] = log(x);
    out.single[9] = log2(x);
    out.single[10] = sqrt(x);
    out.single[11] = rsqrt(x);
    out.single[12] = pow(x, y);
    out.single[13] = x * y + in.single[2];
    out.single[14] = 1.0f / signedZero;
    out.single[15] = sqrt(in.single[4]);
    out.single[16] = sin(signedZero);
    out.narrow[0] = half(cos(h));
    out.narrow[1] = half(sin(h));
    out.narrow[2] = half(cosh(h));
    out.narrow[3] = half(sinh(h));
}

struct InverseMatrices {
    float2x2 m2;
    float3x3 m3;
    float4x4 m4;
};

// The reference uses Gauss-Jordan elimination for inputs with nonzero diagonal pivots.
template <typename Matrix, uint N>
Matrix inverseByElimination(Matrix m) {
    Matrix original = m;
    Matrix result(1.0f);
    for (uint row = 0; row < N; ++row) {
        const float pivot = m[row][row];
        if (pivot == 0.0f) return original;
        for (uint col = 0; col < N; ++col) {
            m[col][row] /= pivot;
            result[col][row] /= pivot;
        }
        for (uint other = 0; other < N; ++other) {
            if (other == row) continue;
            const float factor = m[row][other];
            for (uint col = 0; col < N; ++col) {
                m[col][other] -= factor * m[col][row];
                result[col][other] -= factor * result[col][row];
            }
        }
    }
    return result;
}

kernel void matrixInverse(device InverseMatrices& out [[buffer(0)]],
                          device const InverseMatrices& in [[buffer(1)]]) {
    out.m2 = inverseByElimination<float2x2, 2>(in.m2);
    out.m3 = inverseByElimination<float3x3, 3>(in.m3);
    out.m4 = inverseByElimination<float4x4, 4>(in.m4);
}

struct DualSourceOutput {
    float4 primary [[color(0), index(0)]];
    float4 secondary [[color(0), index(1)]];
};
fragment DualSourceOutput dualSource() {
    return {float4(0.25f, 0.5f, 1.0f, 1.0f), float4(1.0f, 0.5f, 0.0f, 0.5f)};
}

#if __METAL_VERSION__ >= 220
kernel void standardSubgroup(device uint4* output [[buffer(0)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint width [[threads_per_simdgroup]],
                             uint index [[thread_index_in_threadgroup]]) {
    bool vote = simd_any(lane == 2) && !simd_all(lane == 4);
    uint ballot = uint((simd_vote::vote_t)simd_ballot(lane < 3));
    uint product = simd_prefix_exclusive_product(lane % 2 + 1);
    uint sum = simd_prefix_inclusive_sum(lane + 1);
    output[index] = uint4(width, vote ? ballot : 0, product, sum);
}
#endif

struct StandardImmediates {
    uint index;
    alignas(16) uint2 multiplier;
};

kernel void standardImmediates(device uint* output [[buffer(0)]],
                               constant StandardImmediates& data [[buffer(1)]],
                               constant uint2* bufferSizes [[buffer(2)]]) {
    output[data.index] = data.multiplier.x * 10 + data.multiplier.y + uint(as_type<ulong>(bufferSizes[0]) / 4);
}

kernel void readStorageTexel(device uint& result [[buffer(0)]],
                             texture2d<uint, access::read> source [[texture(3)]]) {
    result = source.read(uint2(1, 0)).x;
}

kernel void storageCube(texturecube_array<float, access::read> arraySource [[texture(0)]],
                        texturecube_array<float, access::write> arrayTarget [[texture(1)]],
                        texturecube<uint, access::read> cubeSource [[texture(2)]],
                        texturecube<uint, access::write> cubeTarget [[texture(3)]],
                        uint3 at [[thread_position_in_grid]]) {
    uint face = at.z % 6u;
    uint layer = at.z / 6u;
    arrayTarget.write(arraySource.read(at.xy, face, layer), at.xy, face, layer);
    if (at.z < 6u) cubeTarget.write(cubeSource.read(at.xy, at.z), at.xy, at.z);
}

kernel void formatlessStorage(texture2d<float, access::read_write> inoutImage [[texture(0)]],
                              texture2d<float, access::write> output [[texture(1)]],
                              uint3 position [[thread_position_in_grid]]) {
    float next = inoutImage.read(position.xy).r + 0.25f;
    inoutImage.write(float4(next), position.xy);
    inoutImage.fence();
    output.write(float4(next, 0.5f, 0.0f, 1.0f), position.xy);
}

fragment uint4 viewZero() { return uint4(1, 0, 13, 1); }

struct DrawParametersOutput {
    float4 position [[position]];
    uint4 values [[user(locn0), flat]];
};

vertex DrawParametersOutput drawParametersVertex(uint vertexIndex [[vertex_id]], uint instance [[instance_id]],
                                                 uint baseVertex [[base_vertex]], uint baseInstance [[base_instance]]) {
    float2 p = float2(vertexIndex % 3u == 1u ? 3.0f : -1.0f,
                      vertexIndex % 3u == 2u ? 3.0f : -1.0f);
    return {float4(p, 0, 1), uint4(vertexIndex / 3u, instance, baseVertex, baseInstance)};
}

fragment uint4 drawParametersFragment(DrawParametersOutput in [[stage_in]]) { return in.values; }

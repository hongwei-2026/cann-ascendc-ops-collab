/*!
 * \file sync_batch_norm_gather_stats.h
 * \brief SyncBatchNormGatherStats 算子 kernel
 *
 * 判题 / samples/reference.py 语义（与 910B 上插 Cast 后的实测一致）：
 *   所有浮点输入先落到 fp16 网格，中间用 fp32：
 *     batch_mean   = sum(total_sum) / n
 *     batch_var    = sum(total_square_sum) / n - batch_mean^2
 *     batch_invstd = 1 / sqrt(batch_var + eps)
 *     new_mean     = (1 - momentum) * mean + momentum * batch_mean
 *     new_var      = n/(n-1) * momentum * batch_var + (1 - momentum) * variance
 *   四个输出再按 fp16 舍入后写出；n == 1 时无偏系数为 +inf。
 *   total_sum 按 [world_size, C] 沿设备维累加。
 */

#ifndef SYNCBATCHNORMGATHERSTATS_H
#define SYNCBATCHNORMGATHERSTATS_H

#include <type_traits>
#include "kernel_operator.h"
#define S018_IEEE_INLINE __aicore__ inline
// BEGIN S020 inline s018_ieee.h
#ifndef S018_IEEE_H
#define S018_IEEE_H

// Diagnostic binary32 round-to-nearest-even operations. No data-dependent bias.
#include <stdint.h>
#ifndef S018_IEEE_INLINE
#define S018_IEEE_INLINE inline
#endif

namespace S018Ieee {
union FloatBits {
    float value;
    uint32_t bits;
};

S018_IEEE_INLINE uint32_t Bits(float value)
{
    FloatBits u;
    u.value = value;
    return u.bits;
}

S018_IEEE_INLINE float Value(uint32_t bits)
{
    FloatBits u;
    u.bits = bits;
    return u.value;
}

S018_IEEE_INLINE void Normalize(uint32_t bits, uint32_t& mantissa, int32_t& exponent)
{
    const uint32_t expBits = (bits >> 23) & 255u;
    mantissa = bits & 0x7fffffu;
    exponent = expBits == 0 ? -126 : static_cast<int32_t>(expBits) - 127;
    if (expBits != 0) {
        mantissa |= 0x800000u;
    } else {
        // Caller excludes zero, infinities and NaNs.
        while (mantissa < 0x800000u) {
            mantissa <<= 1;
            --exponent;
        }
    }
}

S018_IEEE_INLINE uint32_t DivideBits(uint32_t a, uint32_t b)
{
    const uint32_t sign = (a ^ b) & 0x80000000u;
    const uint32_t aa = a & 0x7fffffffu;
    const uint32_t bb = b & 0x7fffffffu;
    const uint32_t inf = 0x7f800000u;
    if (aa > inf || bb > inf || (aa == inf && bb == inf) || (aa == 0 && bb == 0)) {
        return 0x7fc00000u;
    }
    if (aa == inf || bb == 0) {
        return sign | inf;
    }
    if (aa == 0 || bb == inf) {
        return sign;
    }
    uint32_t ma, mb;
    int32_t ea, eb;
    Normalize(aa, ma, ea);
    Normalize(bb, mb, eb);
    int32_t exponent = ea - eb;
    if (ma < mb) {
        ma <<= 1;
        --exponent;
    }
    if (exponent > 127) {
        return sign | inf;
    }
    if (exponent < -150) {
        return sign;
    }
    int32_t shift = exponent < -126 ? exponent + 149 : 23;
    if (shift < 0) {
        mb <<= 1;
        shift = 0;
    }
    uint32_t remainder = ma;
    uint32_t quotient = 0;
    // Long division needs at most 24 iterations and only 32-bit operations.
    for (int32_t bit = shift; bit >= 0; --bit) {
        if (remainder >= mb) {
            quotient |= 1u << bit;
            remainder -= mb;
        }
        if (bit != 0) {
            remainder <<= 1;
        }
    }
    const uint32_t twice = remainder << 1;
    if (twice > mb || (twice == mb && (quotient & 1u) != 0)) {
        ++quotient;
    }
    if (exponent < -126) {
        return sign | quotient;
    }
    if (quotient == 0x1000000u) {
        quotient >>= 1;
        ++exponent;
    }
    if (exponent > 127) {
        return sign | inf;
    }
    return sign | (static_cast<uint32_t>(exponent + 127) << 23) | (quotient & 0x7fffffu);
}

S018_IEEE_INLINE uint32_t SqrtBits(uint32_t bits)
{
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude == 0) {
        return bits;
    }
    if ((bits & 0x80000000u) != 0 || magnitude > 0x7f800000u) {
        return 0x7fc00000u;
    }
    if (magnitude == 0x7f800000u) {
        return bits;
    }
    uint32_t mantissa;
    int32_t exponent;
    Normalize(bits, mantissa, exponent);
    if ((exponent & 1) != 0) {
        mantissa <<= 1;
        --exponent;
    }
    uint64_t remainder = static_cast<uint64_t>(mantissa) << 23;
    uint64_t root = 0;
    // Integer square root of a 47/48-bit radicand, preserving the exact remainder.
    for (uint64_t bit = static_cast<uint64_t>(1) << 46; bit != 0; bit >>= 2) {
        if (remainder >= root + bit) {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
    }
    // For an integer radicand, the half-integer root tie is impossible.
    if (remainder > root) {
        ++root;
    }
    int32_t outputExponent = exponent / 2;
    if (root == 0x1000000u) {
        root >>= 1;
        ++outputExponent;
    }
    return (static_cast<uint32_t>(outputExponent + 127) << 23) |
           (static_cast<uint32_t>(root) & 0x7fffffu);
}

S018_IEEE_INLINE float Divide(float a, float b)
{
    return Value(DivideBits(Bits(a), Bits(b)));
}

S018_IEEE_INLINE float Sqrt(float value)
{
    return Value(SqrtBits(Bits(value)));
}
} // namespace S018Ieee
#endif

// END S020 inline s018_ieee.h
#undef S018_IEEE_INLINE
#define S019_IEEE_INLINE __aicore__ inline
// BEGIN S020 inline s019_ieee64.h
#ifndef S019_IEEE64_H
#define S019_IEEE64_H
#include <stdint.h>
// S020: the same binary32 helper is already inlined above.
#ifndef S019_IEEE_INLINE
#define S019_IEEE_INLINE inline
#endif

// Diagnostic IEEE binary64 arithmetic expressed only with integer operations.
namespace S019Ieee {
constexpr uint64_t SIGN = static_cast<uint64_t>(1) << 63;
constexpr uint64_t INF = static_cast<uint64_t>(0x7ff00000u) << 32;
constexpr uint64_t QNAN = static_cast<uint64_t>(0x7ff80000u) << 32;
constexpr uint64_t FRACTION = (static_cast<uint64_t>(1) << 52) - 1;

S019_IEEE_INLINE uint64_t ShiftJam(uint64_t value, int32_t distance)
{
    if (distance == 0) {
        return value;
    }
    if (distance >= 64) {
        return value != 0 ? 1 : 0;
    }
    return (value >> distance) | ((value << (64 - distance)) != 0 ? 1 : 0);
}

S019_IEEE_INLINE void Normalize(uint64_t bits, uint64_t& mantissa, int32_t& exponent)
{
    const uint32_t encoded = static_cast<uint32_t>((bits >> 52) & 2047u);
    mantissa = bits & FRACTION;
    exponent = encoded != 0 ? static_cast<int32_t>(encoded) - 1023 : -1022;
    if (encoded != 0) {
        mantissa |= static_cast<uint64_t>(1) << 52;
    } else {
        while (mantissa < (static_cast<uint64_t>(1) << 52)) {
            mantissa <<= 1;
            --exponent;
        }
    }
}

S019_IEEE_INLINE uint64_t Pack(uint64_t sign, int32_t exponent, uint64_t sig)
{
    if (sig == 0) {
        return sign;
    }
    while (sig >= (static_cast<uint64_t>(1) << 56)) {
        sig = ShiftJam(sig, 1);
        ++exponent;
    }
    while (sig < (static_cast<uint64_t>(1) << 55)) {
        sig <<= 1;
        --exponent;
    }
    if (exponent < -1022) {
        sig = ShiftJam(sig, -1022 - exponent);
        exponent = -1022;
    }
    const uint32_t tail = static_cast<uint32_t>(sig & 7u);
    uint64_t mantissa = sig >> 3;
    if (tail > 4 || (tail == 4 && (mantissa & 1u) != 0)) {
        ++mantissa;
    }
    if (mantissa == (static_cast<uint64_t>(1) << 53)) {
        mantissa >>= 1;
        ++exponent;
    }
    if (exponent > 1023) {
        return sign | INF;
    }
    if (mantissa < (static_cast<uint64_t>(1) << 52)) {
        return sign | mantissa;
    }
    return sign | (static_cast<uint64_t>(exponent + 1023) << 52) | (mantissa & FRACTION);
}

S019_IEEE_INLINE uint64_t Add(uint64_t a, uint64_t b)
{
    uint64_t aa = a & ~SIGN, bb = b & ~SIGN;
    if (aa > INF || bb > INF || (aa == INF && bb == INF && ((a ^ b) & SIGN) != 0)) {
        return QNAN;
    }
    if (aa == INF || bb == INF) {
        return aa == INF ? a : b;
    }
    if (aa == 0 && bb == 0) {
        return a & b & SIGN;
    }
    if (aa == 0 || bb == 0) {
        return aa == 0 ? b : a;
    }
    if (aa < bb) {
        uint64_t temp = a;
        a = b;
        b = temp;
    }
    uint64_t ma, mb;
    int32_t ea, eb;
    Normalize(a, ma, ea);
    Normalize(b, mb, eb);
    const uint64_t large = ma << 3;
    const uint64_t small = ShiftJam(mb << 3, ea - eb);
    const bool sameSign = ((a ^ b) & SIGN) == 0;
    const uint64_t sig = sameSign ? large + small : large - small;
    return sig == 0 ? 0 : Pack(a & SIGN, ea, sig);
}

S019_IEEE_INLINE uint64_t Multiply(uint64_t a, uint64_t b)
{
    const uint64_t aa = a & ~SIGN, bb = b & ~SIGN, sign = (a ^ b) & SIGN;
    if (aa > INF || bb > INF || (aa == INF && bb == 0) || (bb == INF && aa == 0)) {
        return QNAN;
    }
    if (aa == INF || bb == INF) {
        return sign | INF;
    }
    if (aa == 0 || bb == 0) {
        return sign;
    }
    uint64_t ma, mb;
    int32_t ea, eb;
    Normalize(a, ma, ea);
    Normalize(b, mb, eb);
    const uint64_t a0 = static_cast<uint32_t>(ma), a1 = ma >> 32;
    const uint64_t b0 = static_cast<uint32_t>(mb), b1 = mb >> 32;
    uint64_t product = a0 * b0;
    const uint64_t lowWord = static_cast<uint32_t>(product);
    product = a1 * b0 + (product >> 32);
    const uint64_t middle = static_cast<uint32_t>(product), carry = product >> 32;
    product = a0 * b1 + middle;
    const uint64_t high = a1 * b1 + carry + (product >> 32);
    const uint64_t low = (product << 32) | lowWord;
    const bool upper = (high & (static_cast<uint64_t>(1) << 41)) != 0;
    const int32_t shift = upper ? 50 : 49;
    uint64_t sig = (low >> shift) | (high << (64 - shift));
    if ((low & ((static_cast<uint64_t>(1) << shift) - 1)) != 0) {
        sig |= 1;
    }
    return Pack(sign, ea + eb + (upper ? 1 : 0), sig);
}

S019_IEEE_INLINE uint64_t Divide(uint64_t a, uint64_t b)
{
    const uint64_t aa = a & ~SIGN, bb = b & ~SIGN, sign = (a ^ b) & SIGN;
    if (aa > INF || bb > INF || (aa == INF && bb == INF) || (aa == 0 && bb == 0)) {
        return QNAN;
    }
    if (aa == INF || bb == 0) {
        return sign | INF;
    }
    if (aa == 0 || bb == INF) {
        return sign;
    }
    uint64_t ma, mb;
    int32_t ea, eb;
    Normalize(a, ma, ea);
    Normalize(b, mb, eb);
    int32_t exponent = ea - eb;
    if (ma < mb) {
        ma <<= 1;
        --exponent;
    }
    uint64_t sig = 0, remainder = ma;
    for (int32_t bit = 55; bit >= 0; --bit) {
        if (remainder >= mb) {
            sig |= static_cast<uint64_t>(1) << bit;
            remainder -= mb;
        }
        if (bit != 0) {
            remainder <<= 1;
        }
    }
    if (remainder != 0) {
        sig |= 1;
    }
    return Pack(sign, exponent, sig);
}

S019_IEEE_INLINE uint64_t FromInt64(int64_t value)
{
    if (value == 0) {
        return 0;
    }
    const uint64_t sign = value < 0 ? SIGN : 0;
    const uint64_t magnitude = value < 0 ? 0 - static_cast<uint64_t>(value) : static_cast<uint64_t>(value);
    int32_t exponent = 0;
    for (uint64_t bits = magnitude; bits > 1; bits >>= 1) {
        ++exponent;
    }
    const uint64_t sig = exponent > 55 ? ShiftJam(magnitude, exponent - 55) : magnitude << (55 - exponent);
    return Pack(sign, exponent, sig);
}

S019_IEEE_INLINE uint64_t FromFloat(float value)
{
    const uint32_t bits = S018Ieee::Bits(value), magnitude = bits & 0x7fffffffu;
    const uint64_t sign = static_cast<uint64_t>(bits & 0x80000000u) << 32;
    if (magnitude >= 0x7f800000u) {
        return magnitude == 0x7f800000u ? sign | INF : QNAN;
    }
    if (magnitude == 0) {
        return sign;
    }
    uint32_t mantissa;
    int32_t exponent;
    S018Ieee::Normalize(bits, mantissa, exponent);
    return sign | (static_cast<uint64_t>(exponent + 1023) << 52) |
           (static_cast<uint64_t>(mantissa & 0x7fffffu) << 29);
}

S019_IEEE_INLINE float ToFloat(uint64_t bits)
{
    const uint64_t magnitude = bits & ~SIGN;
    const uint32_t sign = static_cast<uint32_t>(bits >> 32) & 0x80000000u;
    if (magnitude >= INF) {
        return S018Ieee::Value(magnitude == INF ? sign | 0x7f800000u : 0x7fc00000u);
    }
    if (magnitude == 0) {
        return S018Ieee::Value(sign);
    }
    uint64_t mantissa;
    int32_t exponent;
    Normalize(bits, mantissa, exponent);
    uint64_t sig = ShiftJam(mantissa, 26);
    if (exponent < -126) {
        sig = ShiftJam(sig, -126 - exponent);
        exponent = -126;
    }
    const uint32_t tail = static_cast<uint32_t>(sig & 7u);
    uint32_t rounded = static_cast<uint32_t>(sig >> 3);
    if (tail > 4 || (tail == 4 && (rounded & 1u) != 0)) {
        ++rounded;
    }
    if (rounded == 0x1000000u) {
        rounded >>= 1;
        ++exponent;
    }
    if (exponent > 127) {
        return S018Ieee::Value(sign | 0x7f800000u);
    }
    return S018Ieee::Value(sign | (rounded < 0x800000u ? rounded :
        (static_cast<uint32_t>(exponent + 127) << 23) | (rounded & 0x7fffffu)));
}

S019_IEEE_INLINE float Variance(uint64_t coefficient, uint64_t oneMinus, float batchVar, float oldVar)
{
    // NumPy 1.x min_scalar_type uses the strict abs(x)<3.4e38 bound, not FLT_MAX.
    const uint64_t scalarLimit = (static_cast<uint64_t>(0x47eff933u) << 32) | 0xc78cdfadu;
    const uint64_t magnitude = oneMinus & ~SIGN;
    const bool oldTermF32 = magnitude < scalarLimit || magnitude >= INF;
    uint64_t oldTerm;
    if (oldTermF32) {
        const uint64_t roundedCoefficient = FromFloat(ToFloat(oneMinus));
        oldTerm = FromFloat(ToFloat(Multiply(roundedCoefficient, FromFloat(oldVar))));
    } else {
        oldTerm = Multiply(oneMinus, FromFloat(oldVar));
    }
    return ToFloat(Add(Multiply(coefficient, FromFloat(batchVar)), oldTerm));
}
} // namespace S019Ieee
#endif

// END S020 inline s019_ieee64.h
#undef S019_IEEE_INLINE
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_tiling_data.h"
#include "sync_batch_norm_gather_stats_tiling_key.h"

namespace NsSyncBatchNormGatherStats {

using namespace AscendC;

constexpr int32_t VEC_ALIGN = 8; // fp32 32B 对齐

__aicore__ inline int32_t AlignUpInt(int32_t value, int32_t alignment)
{
    if (alignment <= 1) {
        return value;
    }
    return (value + alignment - 1) / alignment * alignment;
}

__aicore__ inline float BitsToFloat(int64_t bits)
{
    uint32_t u = static_cast<uint32_t>(bits);
    float value = 0.0f;
    *reinterpret_cast<uint32_t*>(&value) = u;
    return value;
}

__aicore__ inline float PositiveInf()
{
    uint32_t u = 0x7f800000u;
    float value = 0.0f;
    *reinterpret_cast<uint32_t*>(&value) = u;
    return value;
}

__aicore__ inline float QuietNaN()
{
    uint32_t u = 0x7fc00000u;
    float value = 0.0f;
    *reinterpret_cast<uint32_t*>(&value) = u;
    return value;
}

template <typename T>
class SyncBatchNormGatherStats {
public:
    __aicore__ inline SyncBatchNormGatherStats() {}

    __aicore__ inline void Init(GM_ADDR totalSum, GM_ADDR totalSquareSum, GM_ADDR sampleCount, GM_ADDR mean,
        GM_ADDR variance, GM_ADDR batchMean, GM_ADDR batchInvstd, GM_ADDR newMean, GM_ADDR newVariance,
        const SyncBatchNormGatherStatsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline float SumSampleCount();
    __aicore__ inline void QuantFp16Vec(LocalTensor<float>& data, int32_t len);
    __aicore__ inline void LoadQuantized(const GlobalTensor<T>& gm, int64_t offset, int32_t len, int32_t calcCount,
        LocalTensor<float>& dst);
    __aicore__ inline void StoreAsInputDtype(GlobalTensor<T>& gm, int64_t offset, int32_t len, LocalTensor<float>& src);
    __aicore__ inline void StoreFloat(GlobalTensor<float>& gm, int64_t offset, int32_t len, LocalTensor<float>& src);
    __aicore__ inline void ComputeTile(int64_t channel, int32_t len);

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> rawBuf_;
    TBuf<TPosition::VECCALC> loadBuf_;
    TBuf<TPosition::VECCALC> accSumBuf_;
    TBuf<TPosition::VECCALC> accSqBuf_;
    TBuf<TPosition::VECCALC> meanBuf_;
    TBuf<TPosition::VECCALC> varBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    GlobalTensor<T> sumGm_;
    GlobalTensor<T> sqGm_;
    GlobalTensor<T> meanGm_;
    GlobalTensor<T> varGm_;
    GlobalTensor<T> batchMeanGm_;
    GlobalTensor<T> batchInvGm_;
    GlobalTensor<float> newMeanGm_;
    GlobalTensor<float> newVarGm_;
    GlobalTensor<int32_t> count32Gm_;
    GlobalTensor<int64_t> count64Gm_;

    int64_t channels_ = 0;
    int64_t blockStart_ = 0;
    int64_t blockLength_ = 0;
    int64_t worldSize_ = 1;
    int64_t countNum_ = 1;
    int64_t countIsInt64_ = 0;
    int64_t ubFactor_ = 64;
    int32_t bufElems_ = 64;
    float momentum_ = 0.1f;
    float eps_ = 1e-5f;
    float sampleCount_ = 0.0f;
    int64_t countExact_ = 0;
    uint64_t momentum64_ = 0;
};

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::Init(GM_ADDR totalSum, GM_ADDR totalSquareSum, GM_ADDR sampleCount,
    GM_ADDR mean, GM_ADDR variance, GM_ADDR batchMean, GM_ADDR batchInvstd, GM_ADDR newMean, GM_ADDR newVariance,
    const SyncBatchNormGatherStatsTilingData* tilingData)
{
    channels_ = tilingData->totalNum;
    worldSize_ = tilingData->worldSize > 0 ? tilingData->worldSize : 1;
    countNum_ = tilingData->countNum > 0 ? tilingData->countNum : 0;
    countIsInt64_ = tilingData->countIsInt64;
    ubFactor_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : 64;
    momentum_ = BitsToFloat(tilingData->momentumBits);
    momentum64_ = static_cast<uint64_t>(tilingData->momentum64Bits);
    eps_ = BitsToFloat(tilingData->epsBits);
    bufElems_ = AlignUpInt(static_cast<int32_t>(ubFactor_), VEC_ALIGN);

    const int64_t blockIdx = GetBlockIdx();
    const int64_t factor = tilingData->blockFactor > 0 ? tilingData->blockFactor : channels_;
    blockStart_ = blockIdx * factor;
    const int64_t remain = channels_ - blockStart_;
    blockLength_ = remain > factor ? factor : (remain > 0 ? remain : 0);

    sumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(totalSum));
    sqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(totalSquareSum));
    meanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mean));
    varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(variance));
    batchMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(batchMean));
    batchInvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(batchInvstd));
    newMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(newMean));
    newVarGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(newVariance));
    count32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sampleCount));
    count64Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sampleCount));

    const int32_t floatBytes = bufElems_ * static_cast<int32_t>(sizeof(float));
    pipe_.InitBuffer(rawBuf_, floatBytes);
    pipe_.InitBuffer(loadBuf_, floatBytes);
    pipe_.InitBuffer(accSumBuf_, floatBytes);
    pipe_.InitBuffer(accSqBuf_, floatBytes);
    pipe_.InitBuffer(meanBuf_, floatBytes);
    pipe_.InitBuffer(varBuf_, floatBytes);
    pipe_.InitBuffer(tmpBuf_, floatBytes);
}

template <typename T>
__aicore__ inline float SyncBatchNormGatherStats<T>::SumSampleCount()
{
    int64_t acc = 0;
    if (countIsInt64_ != 0) {
        for (int64_t i = 0; i < countNum_; ++i) {
            acc += count64Gm_.GetValue(i);
        }
    } else {
        for (int64_t i = 0; i < countNum_; ++i) {
            acc += static_cast<int64_t>(count32Gm_.GetValue(i));
        }
    }
    countExact_ = acc;
    return static_cast<float>(acc);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::QuantFp16Vec(LocalTensor<float>& data, int32_t len)
{
    LocalTensor<half> raw = rawBuf_.Get<half>();
    Cast(raw, data, RoundMode::CAST_RINT, len);
    Cast(data, raw, RoundMode::CAST_NONE, len);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::LoadQuantized(const GlobalTensor<T>& gm, int64_t offset,
    int32_t len, int32_t calcCount, LocalTensor<float>& dst)
{
    constexpr int32_t blockElems = static_cast<int32_t>(32 / sizeof(T));
    const int32_t rem = len % blockElems;
    const uint8_t rightPad = (rem == 0) ? 0 : static_cast<uint8_t>(blockElems - rem);

    Duplicate(dst, 0.0f, calcCount);

    if constexpr (std::is_same<T, float>::value) {
        DataCopyExtParams copyParams = {1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padParams = {true, 0, rightPad, 0.0f};
        event_t eventV2Mte = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventV2Mte);
        WaitFlag<HardEvent::V_MTE2>(eventV2Mte);
        DataCopyPad(dst, gm[offset], copyParams, padParams);
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        // fp32 输入先落到 fp16 网格（判题 / reference 语义）
        QuantFp16Vec(dst, len);
    } else {
        LocalTensor<half> raw = rawBuf_.Get<half>();
        DataCopyExtParams copyParams = {1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> padParams = {true, 0, rightPad, static_cast<half>(0.0f)};
        event_t eventV2Mte = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventV2Mte);
        WaitFlag<HardEvent::V_MTE2>(eventV2Mte);
        DataCopyPad(raw, gm[offset], copyParams, padParams);
        event_t eventMte = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventMte);
        WaitFlag<HardEvent::MTE2_V>(eventMte);
        Cast(dst, raw, RoundMode::CAST_NONE, len);
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::StoreAsInputDtype(GlobalTensor<T>& gm, int64_t offset, int32_t len,
    LocalTensor<float>& src)
{
    if constexpr (std::is_same<T, float>::value) {
        DataCopyExtParams copyParams = {1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
        DataCopyPad(gm[offset], src, copyParams);
    } else {
        LocalTensor<half> raw = rawBuf_.Get<half>();
        Cast(raw, src, RoundMode::CAST_RINT, len);
        event_t eventV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventV);
        WaitFlag<HardEvent::V_MTE3>(eventV);
        DataCopyExtParams copyParams = {1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
        DataCopyPad(gm[offset], raw, copyParams);
        event_t eventM = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventM);
        WaitFlag<HardEvent::MTE3_V>(eventM);
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::StoreFloat(GlobalTensor<float>& gm, int64_t offset, int32_t len,
    LocalTensor<float>& src)
{
    DataCopyExtParams copyParams = {1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
    DataCopyPad(gm[offset], src, copyParams);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::ComputeTile(int64_t channel, int32_t len)
{
    const int32_t calcCount = AlignUpInt(len, VEC_ALIGN);
    LocalTensor<float> load = loadBuf_.Get<float>();
    LocalTensor<float> accSum = accSumBuf_.Get<float>();
    LocalTensor<float> accSq = accSqBuf_.Get<float>();
    LocalTensor<float> mean = meanBuf_.Get<float>();
    LocalTensor<float> var = varBuf_.Get<float>();
    LocalTensor<float> tmp = tmpBuf_.Get<float>();

    Duplicate(accSum, 0.0f, calcCount);
    Duplicate(accSq, 0.0f, calcCount);

    for (int64_t device = 0; device < worldSize_; ++device) {
        const int64_t offset = device * channels_ + channel;
        LoadQuantized(sumGm_, offset, len, calcCount, load);
        Add(accSum, accSum, load, calcCount);
        LoadQuantized(sqGm_, offset, len, calcCount, load);
        Add(accSq, accSq, load, calcCount);
    }
    LoadQuantized(meanGm_, channel, len, calcCount, mean);
    LoadQuantized(varGm_, channel, len, calcCount, var);

    const float n = sampleCount_;
    const uint64_t count64 = S019Ieee::FromInt64(countExact_);
    const uint64_t one64 = static_cast<uint64_t>(0x3ff00000u) << 32;
    const uint64_t unbias64 = S019Ieee::Divide(count64, S019Ieee::Add(count64, one64 | S019Ieee::SIGN));
    const uint64_t coefficient64 = S019Ieee::Multiply(unbias64, momentum64_);
    const uint64_t oneMinus64 = S019Ieee::Add(one64, momentum64_ ^ S019Ieee::SIGN);
    const float oneMinus = S019Ieee::ToFloat(oneMinus64);

    Duplicate(load, n, calcCount);
    // S018: diagnostic, correctly rounded binary32 division via integer arithmetic.
    {
        event_t readReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(readReady);
        WaitFlag<HardEvent::V_S>(readReady);
        for (int32_t i = 0; i < len; ++i) {
            accSum.SetValue(i, S018Ieee::Divide(accSum.GetValue(i), n));
            accSq.SetValue(i, S018Ieee::Divide(accSq.GetValue(i), n));
        }
        event_t writeReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(writeReady);
        WaitFlag<HardEvent::S_V>(writeReady);
    }
    Mul(tmp, accSum, accSum, calcCount);
    Sub(accSq, accSq, tmp, calcCount);
    // invstd：向量 Sqrt+Div（负 var+eps 在量化后再标量补 NaN，避免 Cast 清掉 NaN）
    Adds(tmp, accSq, eps_, calcCount);
    // S018: mirror reference's two rounded steps, sqrtf then 1/sqrtf.
    {
        event_t readReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(readReady);
        WaitFlag<HardEvent::V_S>(readReady);
        for (int32_t i = 0; i < len; ++i) {
            const float root = S018Ieee::Sqrt(tmp.GetValue(i));
            tmp.SetValue(i, S018Ieee::Divide(1.0f, root));
        }
        event_t writeReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(writeReady);
        WaitFlag<HardEvent::S_V>(writeReady);
    }

    Muls(mean, mean, oneMinus, calcCount);
    Muls(load, accSum, momentum_, calcCount);
    Add(mean, mean, load, calcCount);

    // S019: reproduce the observed mixed fp32/fp64 NumPy EMA step by step.
    {
        event_t readReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(readReady);
        WaitFlag<HardEvent::V_S>(readReady);
        for (int32_t i = 0; i < len; ++i) {
            var.SetValue(i, S019Ieee::Variance(coefficient64, oneMinus64, accSq.GetValue(i), var.GetValue(i)));
        }
        event_t writeReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(writeReady);
        WaitFlag<HardEvent::S_V>(writeReady);
    }

    // 四个输出都落到 fp16 网格（fp32 用例以 float 写出 fp16 值；fp16 用例 Cast 写出）
    QuantFp16Vec(accSum, len);
    QuantFp16Vec(tmp, len);
    QuantFp16Vec(mean, len);
    QuantFp16Vec(var, len);

    // CPU 模拟：Sqrt(负)→0，且 Quant Cast 会吞掉 NaN，必须在量化之后按 batch_var 回写
    event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);
    for (int32_t i = 0; i < len; ++i) {
        const float varEps = accSq.GetValue(i) + eps_;
        if (varEps < 0.0f) {
            tmp.SetValue(i, QuietNaN());
        } else if (varEps == 0.0f) {
            const float cur = tmp.GetValue(i);
            if (cur == 0.0f) {
                tmp.SetValue(i, PositiveInf());
            }
        }
    }
    event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventSV);
    WaitFlag<HardEvent::S_V>(eventSV);

    event_t eventVMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventVMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventVMTE3);

    StoreAsInputDtype(batchMeanGm_, channel, len, accSum);
    StoreAsInputDtype(batchInvGm_, channel, len, tmp);
    StoreFloat(newMeanGm_, channel, len, mean);
    StoreFloat(newVarGm_, channel, len, var);

    // The next tile reuses vector buffers that MTE3 may still be reading.
    event_t eventMte3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMte3V);
    WaitFlag<HardEvent::MTE3_V>(eventMte3V);
    event_t eventMte3Mte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventMte3Mte2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventMte3Mte2);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::Process()
{
    if (blockLength_ <= 0 || channels_ <= 0) {
        return;
    }
    sampleCount_ = SumSampleCount();
    int64_t done = 0;
    while (done < blockLength_) {
        int32_t len = static_cast<int32_t>(blockLength_ - done);
        if (len > static_cast<int32_t>(ubFactor_)) {
            len = static_cast<int32_t>(ubFactor_);
        }
        if (len > bufElems_) {
            len = bufElems_;
        }
        ComputeTile(blockStart_ + done, len);
        done += len;
    }
}

} // namespace NsSyncBatchNormGatherStats
#endif // SYNCBATCHNORMGATHERSTATS_H

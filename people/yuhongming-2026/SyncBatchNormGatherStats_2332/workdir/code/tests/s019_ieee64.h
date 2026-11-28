#ifndef S019_IEEE64_H
#define S019_IEEE64_H
#include <stdint.h>
#include "s018_ieee.h"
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

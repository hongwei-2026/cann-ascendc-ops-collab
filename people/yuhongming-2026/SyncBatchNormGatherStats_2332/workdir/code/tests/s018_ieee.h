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

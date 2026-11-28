#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include "s018_ieee.h"

static bool Same(uint32_t a, uint32_t b)
{
    return a == b || ((a & 0x7fffffffU) > 0x7f800000U && (b & 0x7fffffffU) > 0x7f800000U);
}

int main()
{
    std::fesetround(FE_TONEAREST);
    uint32_t state = 0x12345678U;
    auto random = [&state]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    uint64_t divisions = 0, squareRoots = 0, failures = 0;
    auto check = [&](uint32_t a, uint32_t b) {
        volatile float va = S018Ieee::Value(a), vb = S018Ieee::Value(b);
        volatile float nativeDiv = va / vb;
        volatile float nativeSqrt = std::sqrt(static_cast<float>(va));
        const uint32_t gotDiv = S018Ieee::DivideBits(a, b);
        const uint32_t gotSqrt = S018Ieee::SqrtBits(a);
        const uint32_t refDiv = S018Ieee::Bits(nativeDiv), refSqrt = S018Ieee::Bits(nativeSqrt);
        ++divisions;
        ++squareRoots;
        if (!Same(gotDiv, refDiv) || !Same(gotSqrt, refSqrt)) {
            if (failures < 12) {
                std::printf("FAIL a=%08x b=%08x div=%08x/%08x sqrt=%08x/%08x\n",
                            a, b, gotDiv, refDiv, gotSqrt, refSqrt);
            }
            ++failures;
        }
    };
    const uint32_t boundaries[] = {0, 1, 2, 0x3fffff, 0x7fffff, 0x800000, 0x800001,
        0x00800002, 0x3f000000, 0x3f7fffff, 0x3f800000, 0x3f800001, 0x40000000,
        0x7f7ffffe, 0x7f7fffff, 0x7f800000, 0x7fc00000, 0x7f800001};
    for (uint32_t a : boundaries) {
        for (uint32_t b : boundaries) {
            for (uint32_t sign = 0; sign < 4; ++sign) {
                check(a | ((sign & 1U) << 31), b | ((sign >> 1) << 31));
            }
        }
    }
    for (uint32_t exponent = 0; exponent < 255; ++exponent) {
        for (uint32_t fraction : {0U, 1U, 0x3fffffU, 0x400000U, 0x7ffffeU, 0x7fffffU}) {
            check((exponent << 23) | fraction, 0x42c80000U); // divide by the original n=100
            check((exponent << 23) | fraction | 0x80000000U, random());
        }
    }
    for (int i = 0; i < 250000; ++i) {
        check(random(), random());
    }
    std::printf("HOST IEEE TEST divisions=%llu sqrt=%llu failures=%llu; NO NPU CALLS\n",
                static_cast<unsigned long long>(divisions), static_cast<unsigned long long>(squareRoots),
                static_cast<unsigned long long>(failures));
    return failures == 0 ? 0 : 2;
}

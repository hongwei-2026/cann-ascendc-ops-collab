#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include "s019_ieee64.h"
#include "s019_attr.h"

static uint64_t Bits(double value) { uint64_t bits; std::memcpy(&bits, &value, 8); return bits; }
static double Value(uint64_t bits) { double value; std::memcpy(&value, &bits, 8); return value; }
static bool Same(uint64_t a, uint64_t b)
{
    return a == b || ((a & ~S019Ieee::SIGN) > S019Ieee::INF && (b & ~S019Ieee::SIGN) > S019Ieee::INF);
}

int main(int argc, char** argv)
{
    std::fesetround(FE_TONEAREST);
    uint64_t state = 0x123456789abcdef0ULL, cases = 0, failures = 0;
    auto random = [&state]() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; };
    auto check = [&](uint64_t a, uint64_t b) {
        volatile double va = Value(a), vb = Value(b);
        volatile double sum = va + vb, product = va * vb, quotient = va / vb;
        volatile float narrow = static_cast<float>(va);
        volatile int64_t integer = static_cast<int64_t>(a);
        volatile double fromInteger = static_cast<double>(integer);
        volatile float single = S018Ieee::Value(static_cast<uint32_t>(a));
        volatile double fromSingle = static_cast<double>(single);
        const uint64_t got[] = {S019Ieee::Add(a,b), S019Ieee::Multiply(a,b), S019Ieee::Divide(a,b),
            S019Ieee::FromInt64(integer), S019Ieee::FromFloat(single)};
        const uint64_t expected[] = {Bits(sum), Bits(product), Bits(quotient), Bits(fromInteger), Bits(fromSingle)};
        ++cases;
        for (int j=0; j<5; ++j) {
            if (!Same(got[j], expected[j])) {
                if (failures < 12) std::printf("FAIL op=%d a=%016llx b=%016llx got=%016llx expected=%016llx\n", j,
                    static_cast<unsigned long long>(a), static_cast<unsigned long long>(b),
                    static_cast<unsigned long long>(got[j]), static_cast<unsigned long long>(expected[j]));
                ++failures;
            }
        }
        const uint32_t gotNarrow = S018Ieee::Bits(S019Ieee::ToFloat(a));
        const uint32_t expectedNarrow = S018Ieee::Bits(narrow);
        if (gotNarrow != expectedNarrow && !((gotNarrow & 0x7fffffffU)>0x7f800000U &&
                                            (expectedNarrow & 0x7fffffffU)>0x7f800000U)) {
            if (failures < 12) std::printf("FAIL narrow a=%016llx got=%08x expected=%08x\n",
                static_cast<unsigned long long>(a), gotNarrow, expectedNarrow);
            ++failures;
        }
    };
    const uint64_t boundary[] = {0, 1, 2, 0xfffffffffffffULL, 0x10000000000000ULL,
        0x3fefffffffffffffULL, 0x3ff0000000000000ULL, 0x3ff0000000000001ULL,
        0x7fefffffffffffffULL, 0x7ff0000000000000ULL, 0x7ff0000000000001ULL, 0x7ff8000000000000ULL};
    for (uint64_t a: boundary) for (uint64_t b: boundary) for (uint64_t s=0;s<4;++s)
        check(a|((s&1)<<63), b|((s>>1)<<63));
    for (uint64_t e=0;e<2047;++e) for (uint64_t f: {0ULL,1ULL,0x7ffffffffffffULL,0x8000000000000ULL,0xfffffffffffffULL}) {
        const uint64_t a = (e<<52)|f;
        check(a, a ^ S019Ieee::SIGN);
        check(a, 0x4059000000000000ULL); // n=100
    }
    for (int i=0;i<100000;++i) check(random(),random());
    for (float m : {0.1f, 0.3f, 0.9f, 0.999999f, 1.000001f, -0.1f}) {
        std::printf("ATTR f32=%08x api=%016llx shortest=%016llx\n", S018Ieee::Bits(m),
            static_cast<unsigned long long>(S019Attr::MomentumBits(m,false)),
            static_cast<unsigned long long>(S019Attr::MomentumBits(m,true)));
    }
    uint64_t fixtureCases=0;
    if (argc==3 && std::strcmp(argv[1],"--fixture")==0) {
        std::ifstream file(argv[2],std::ios::binary);
        if (!file) return 3;
        uint32_t varBits,oldBits,expected;
        int64_t n;
        uint64_t m;
        while (file.read(reinterpret_cast<char*>(&varBits),4)) {
            file.read(reinterpret_cast<char*>(&oldBits),4);
            file.read(reinterpret_cast<char*>(&n),8);
            file.read(reinterpret_cast<char*>(&m),8);
            file.read(reinterpret_cast<char*>(&expected),4);
            if (!file) return 4;
            const uint64_t count=S019Ieee::FromInt64(n);
            const uint64_t unbias=S019Ieee::Divide(count,S019Ieee::Add(count,0xbff0000000000000ULL));
            const uint64_t coefficient=S019Ieee::Multiply(unbias,m);
            const uint64_t oneMinus=S019Ieee::Add(0x3ff0000000000000ULL,m ^ S019Ieee::SIGN);
            const uint32_t got=S018Ieee::Bits(S019Ieee::Variance(coefficient,oneMinus,
                S018Ieee::Value(varBits),S018Ieee::Value(oldBits)));
            ++fixtureCases;
            if (got!=expected && !((got&0x7fffffffU)>0x7f800000U && (expected&0x7fffffffU)>0x7f800000U)) {
                if (failures < 12) std::printf("FAIL NumPy fixture i=%llu got=%08x expected=%08x\n",
                    static_cast<unsigned long long>(fixtureCases),got,expected);
                ++failures;
            }
        }
    }
    std::printf("HOST F64 TEST cases=%llu operations_per_case=6 numpy_fixtures=%llu failures=%llu; NO NPU CALLS\n",
        static_cast<unsigned long long>(cases),static_cast<unsigned long long>(fixtureCases),
        static_cast<unsigned long long>(failures));
    return failures ? 2 : 0;
}

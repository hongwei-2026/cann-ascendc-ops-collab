#ifndef S019_ATTR_H
#define S019_ATTR_H
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace S019Attr {
// A diagnostic interpretation of a float attribute, not recovery of lost Python bits.
inline double ShortestDecimal(float value)
{
    if (!std::isfinite(value)) return static_cast<double>(value);
    char text[64];
    uint32_t original;
    std::memcpy(&original, &value, 4);
    for (int precision = 1; precision <= 9; ++precision) {
        std::snprintf(text, sizeof(text), "%.*g", precision, static_cast<double>(value));
        const float back = std::strtof(text, nullptr);
        uint32_t converted;
        std::memcpy(&converted, &back, 4);
        if (original == converted) return std::strtod(text, nullptr);
    }
    return static_cast<double>(value);
}
inline uint64_t MomentumBits(float value, bool shortest)
{
    const double result = shortest ? ShortestDecimal(value) : static_cast<double>(value);
    uint64_t bits;
    std::memcpy(&bits, &result, 8);
    return bits;
}
} // namespace S019Attr
#endif

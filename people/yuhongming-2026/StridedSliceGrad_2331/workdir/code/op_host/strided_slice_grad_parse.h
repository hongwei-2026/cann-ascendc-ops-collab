/*!
 * \file strided_slice_grad_parse.h
 * \brief TF 风格 StridedSlice 参数归一化（含 mask）。
 */

#ifndef STRIDED_SLICE_GRAD_PARSE_H
#define STRIDED_SLICE_GRAD_PARSE_H

#include <cstdint>

#ifndef SSG_PARSE_SCOPE
#define SSG_PARSE_SCOPE
#endif

namespace ops {

constexpr int64_t kSsgMaxRank = 8;

struct SsgNorm {
    SSG_PARSE_SCOPE inline SsgNorm() {}
    int64_t rank = 0;
    int64_t outShape[kSsgMaxRank] = {};
    int64_t begin[kSsgMaxRank] = {};
    int64_t stride[kSsgMaxRank] = {};
    int64_t size[kSsgMaxRank] = {};
    int64_t isShrink[kSsgMaxRank] = {};
    int64_t totalY = 0;
    int64_t totalDy = 0;
};

SSG_PARSE_SCOPE inline int64_t SsgCeilDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

SSG_PARSE_SCOPE inline int64_t SsgClamp(int64_t v, int64_t lo, int64_t hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

SSG_PARSE_SCOPE inline bool NormalizeStridedSlice(
    const int64_t* shape, int64_t inputRank, const int64_t* beginIn, const int64_t* endIn, const int64_t* stridesIn,
    int64_t numSpecs, int64_t beginMask, int64_t endMask, int64_t ellipsisMask, int64_t newAxisMask,
    int64_t shrinkAxisMask, SsgNorm& out)
{
    if (inputRank < 0 || inputRank > kSsgMaxRank || numSpecs < 0 || numSpecs > kSsgMaxRank) {
        return false;
    }
    for (int64_t i = 0; i < kSsgMaxRank; ++i) {
        out.outShape[i] = 0;
        out.begin[i] = 0;
        out.stride[i] = 1;
        out.size[i] = 0;
        out.isShrink[i] = 0;
    }
    if (inputRank == 0) {
        out.rank = 0;
        out.totalY = 1;
        out.totalDy = 1;
        return true;
    }

    int ellipsisBit = -1;
    for (int i = 0; i < 32; ++i) {
        if ((ellipsisMask >> i) & 1) {
            if (ellipsisBit >= 0) {
                return false;
            }
            ellipsisBit = i;
        }
    }

    int64_t effectiveSpecs = 0;
    for (int64_t i = 0; i < numSpecs; ++i) {
        if (!((newAxisMask >> i) & 1)) {
            effectiveSpecs++;
        }
    }
    if (ellipsisBit >= 0) {
        effectiveSpecs -= 1;
    }
    const int64_t ellipsisDims = (ellipsisBit >= 0) ? (inputRank - effectiveSpecs) : 0;
    if (ellipsisDims < 0) {
        return false;
    }

    int64_t finalBegin[kSsgMaxRank] = {};
    int64_t finalEnd[kSsgMaxRank] = {};
    int64_t finalStride[kSsgMaxRank] = {};
    bool isShrink[kSsgMaxRank] = {};
    for (int64_t d = 0; d < inputRank; ++d) {
        finalBegin[d] = 0;
        finalEnd[d] = shape[d];
        finalStride[d] = 1;
        isShrink[d] = false;
    }

    int64_t inDim = 0;
    for (int64_t spec = 0; spec < numSpecs; ++spec) {
        if ((newAxisMask >> spec) & 1) {
            continue;
        }
        if (ellipsisBit >= 0 && spec == ellipsisBit) {
            inDim += ellipsisDims;
            continue;
        }
        if (inDim >= inputRank) {
            return false;
        }
        int64_t b = beginIn[spec];
        int64_t e = endIn[spec];
        int64_t s = stridesIn[spec];
        if (s == 0) {
            return false;
        }
        const int64_t dimSize = shape[inDim];
        if ((beginMask >> spec) & 1) {
            b = (s > 0) ? 0 : (dimSize - 1);
        }
        if ((endMask >> spec) & 1) {
            e = (s > 0) ? dimSize : -1;
        }
        if (b < 0) {
            b += dimSize;
        }
        if (!((endMask >> spec) & 1) && e < 0) {
            e += dimSize;
        }
        if ((shrinkAxisMask >> spec) & 1) {
            b = SsgClamp(b, 0, dimSize > 0 ? dimSize - 1 : 0);
            finalBegin[inDim] = b;
            finalEnd[inDim] = b + 1;
            finalStride[inDim] = 1;
            isShrink[inDim] = true;
        } else {
            if (s > 0) {
                b = SsgClamp(b, 0, dimSize);
                e = SsgClamp(e, 0, dimSize);
            } else {
                b = SsgClamp(b, -1, dimSize - 1);
                e = SsgClamp(e, -1, dimSize - 1);
            }
            finalBegin[inDim] = b;
            finalEnd[inDim] = e;
            finalStride[inDim] = s;
            isShrink[inDim] = false;
        }
        inDim++;
    }

    out.rank = inputRank;
    out.totalY = (inputRank == 0) ? 1 : 1;
    for (int64_t d = 0; d < inputRank; ++d) {
        out.outShape[d] = shape[d];
        out.begin[d] = finalBegin[d];
        out.isShrink[d] = isShrink[d] ? 1 : 0;
        if (isShrink[d]) {
            out.stride[d] = 0;
            out.size[d] = 1;
        } else {
            out.stride[d] = finalStride[d];
            const int64_t s = finalStride[d];
            int64_t sz = 0;
            if (s > 0) {
                if (finalEnd[d] > finalBegin[d]) {
                    sz = SsgCeilDiv(finalEnd[d] - finalBegin[d], s);
                }
            } else if (s < 0) {
                if (finalBegin[d] > finalEnd[d]) {
                    sz = SsgCeilDiv(finalBegin[d] - finalEnd[d], -s);
                }
            }
            out.size[d] = sz;
        }
        out.totalY *= (shape[d] > 0 ? shape[d] : 0);
    }
    if (inputRank > 0) {
        bool empty = false;
        for (int64_t d = 0; d < inputRank; ++d) {
            if (shape[d] == 0) {
                empty = true;
            }
        }
        if (empty) {
            out.totalY = 0;
        }
    }

    out.totalDy = 1;
    bool dyEmpty = false;
    bool hasActive = false;
    for (int64_t d = 0; d < inputRank; ++d) {
        if (out.isShrink[d]) {
            continue;
        }
        hasActive = true;
        if (out.size[d] == 0) {
            dyEmpty = true;
        }
        out.totalDy *= out.size[d];
    }
    if (!hasActive) {
        // 全 shrink：dy 是标量
        out.totalDy = 1;
    }
    if (dyEmpty) {
        out.totalDy = 0;
    }
    return true;
}

} // namespace ops

#endif

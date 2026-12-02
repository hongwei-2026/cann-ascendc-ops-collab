/* G001f: metadata only; raw Tensor values are read on the device. */
#ifndef _STRIDEDSLICEGRAD_TILING_DATA_H_
#define _STRIDEDSLICEGRAD_TILING_DATA_H_
#include <cstdint>
constexpr int64_t STRIDED_SLICE_GRAD_MAX_RANK = 8;
struct StridedSliceGradTilingData {
    int64_t rank = 0;
    int64_t totalY = 0;
    int64_t totalDy = 0;
    int64_t ubFactor = 2048;
    int64_t indexBytes = 4;
    int64_t numSpecs = 0;
    int64_t beginMask = 0;
    int64_t endMask = 0;
    int64_t ellipsisMask = 0;
    int64_t newAxisMask = 0;
    int64_t shrinkAxisMask = 0;
    int64_t outShape[STRIDED_SLICE_GRAD_MAX_RANK] = {};
};
#endif

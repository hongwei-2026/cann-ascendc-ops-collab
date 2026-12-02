/*!
 * \file strided_slice_grad_tiling_data.h
 * \brief Host 归一化后的 scatter 参数。
 */

#ifndef _STRIDEDSLICEGRAD_TILING_DATA_H_
#define _STRIDEDSLICEGRAD_TILING_DATA_H_

constexpr int64_t STRIDED_SLICE_GRAD_MAX_RANK = 8;

struct StridedSliceGradTilingData {
    int64_t rank = 0;
    int64_t totalY = 0;
    int64_t totalDy = 0;
    int64_t usedCores = 1;
    int64_t dyPerCore = 0;
    int64_t dyRemain = 0;
    int64_t clearPerCore = 0;
    int64_t clearRemain = 0;
    int64_t ubFactor = 0;
    int64_t dtypeBytes = 4;
    int64_t outShape[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t outStride[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t begin[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t stride[STRIDED_SLICE_GRAD_MAX_RANK] = {}; // shrink 维为 0
    int64_t size[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t selStride[STRIDED_SLICE_GRAD_MAX_RANK] = {}; // 非 shrink 选取空间步长；shrink 为 0
    int64_t isShrink[STRIDED_SLICE_GRAD_MAX_RANK] = {};
};
#endif

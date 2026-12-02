/*!
 * \file strided_slice_grad.cpp
 * \brief schMode: 0=fp16 1=fp32 2=bf16
 */

#include "strided_slice_grad.h"

enum class StridedSliceGradTilingKey : uint32_t {
    TILING_KEY_STRIDEDSLICEGRAD_MODE_0 = 0,
    TILING_KEY_STRIDEDSLICEGRAD_MODE_1 = 1,
    TILING_KEY_STRIDEDSLICEGRAD_MODE_2 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void strided_slice_grad(
    GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(StridedSliceGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(StridedSliceGradTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(StridedSliceGradTilingKey::TILING_KEY_STRIDEDSLICEGRAD_MODE_0)) {
        NsStridedSliceGrad::StridedSliceGrad<half> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(StridedSliceGradTilingKey::TILING_KEY_STRIDEDSLICEGRAD_MODE_1)) {
        NsStridedSliceGrad::StridedSliceGrad<float> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(StridedSliceGradTilingKey::TILING_KEY_STRIDEDSLICEGRAD_MODE_2)) {
        NsStridedSliceGrad::StridedSliceGrad<bfloat16_t> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    }
}

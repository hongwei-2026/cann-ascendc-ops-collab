/*!
 * \file concat_d.cpp
 * \brief ConcatD 算子 kernel 入口
 */

#include "concat_d.h"

enum class ConcatDTilingKey : uint32_t {
    TILING_KEY_CONCATD_MODE_0 = 0, // 2B
    TILING_KEY_CONCATD_MODE_1 = 1, // 4B
    TILING_KEY_CONCATD_MODE_2 = 2, // 1B
    TILING_KEY_CONCATD_MODE_3 = 3, // 8B
};

template <uint32_t schMode>
__global__ __aicore__ void concat_d(GM_ADDR input_values, GM_ADDR output_data, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConcatDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(ConcatDTilingKey::TILING_KEY_CONCATD_MODE_0)) {
        NsConcatD::ConcatD<half> op;
        op.Init(input_values, output_data, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ConcatDTilingKey::TILING_KEY_CONCATD_MODE_1)) {
        NsConcatD::ConcatD<float> op;
        op.Init(input_values, output_data, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ConcatDTilingKey::TILING_KEY_CONCATD_MODE_2)) {
        NsConcatD::ConcatD<int8_t> op;
        op.Init(input_values, output_data, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ConcatDTilingKey::TILING_KEY_CONCATD_MODE_3)) {
        NsConcatD::ConcatD<int64_t> op;
        op.Init(input_values, output_data, &tilingData);
        op.Process();
    }
}

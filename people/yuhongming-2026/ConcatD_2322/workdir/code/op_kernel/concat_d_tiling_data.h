/*!
 * \file concat_d_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CONCATD_TILING_DATA_H_
#define _CONCATD_TILING_DATA_H_

constexpr int64_t CONCAT_D_MAX_INPUT = 32;

struct ConcatDTilingData {
    int64_t totalNum = 0;       // 输出总元素数
    int64_t blockFactor = 1;    // 每核处理量（flat=元素，非flat=outer行）
    int64_t ubFactor = 0;       // 每次 UB 搬运元素数
    int64_t inputNum = 0;       // 输入张量个数（host 侧统计，kernel 以 ListTensor 为准）
    int64_t outerSize = 1;      // concat 轴之前维度乘积
    int64_t innerSize = 1;      // concat 轴之后维度乘积
    int64_t outConcatSize = 0;  // 输出在 concat 轴上的长度
    int64_t usedCoreNum = 1;
    int64_t isFlat = 1;         // outerSize==1
    int64_t dtypeSize = 4;
    int64_t concatDim = 0;      // 规范化后的 concat 轴（非负）
    int64_t concatSize[CONCAT_D_MAX_INPUT] = {0};
    int64_t concatOffset[CONCAT_D_MAX_INPUT] = {0};
};
#endif

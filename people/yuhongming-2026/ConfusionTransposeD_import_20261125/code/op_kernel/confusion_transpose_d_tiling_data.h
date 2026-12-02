/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

constexpr int64_t CONFUSION_TRANSPOSE_D_MAX_DIM = 8;

struct ConfusionTransposeDTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t dimNum = 0;       // 逻辑维度数
    int64_t isIdentity = 0;   // 是否恒等变换（可直拷）
    int64_t srcShape[CONFUSION_TRANSPOSE_D_MAX_DIM] = {0};
    int64_t dstShape[CONFUSION_TRANSPOSE_D_MAX_DIM] = {0};
    int64_t perm[CONFUSION_TRANSPOSE_D_MAX_DIM] = {0};
    int64_t srcStrides[CONFUSION_TRANSPOSE_D_MAX_DIM] = {0};
};
#endif

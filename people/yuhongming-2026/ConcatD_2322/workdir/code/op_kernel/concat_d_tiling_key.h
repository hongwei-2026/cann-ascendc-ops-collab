/*!
 * \file concat_d_tiling_key.h
 * \brief Tiling 模板参数定义
 *
 * schMode 按元素字节宽选择拷贝类型：
 *   0 -> 2B (fp16/bf16/int16/uint16)
 *   1 -> 4B (fp32/int32/uint32)
 *   2 -> 1B (int8/uint8)
 *   3 -> 8B (int64/uint64)
 */

#ifndef __CONCATD_TILING_KEY_H__
#define __CONCATD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CONCATD_TPL_SCH_MODE_0 0
#define CONCATD_TPL_SCH_MODE_1 1
#define CONCATD_TPL_SCH_MODE_2 2
#define CONCATD_TPL_SCH_MODE_3 3

ASCENDC_TPL_ARGS_DECL(
    ConcatD,
    ASCENDC_TPL_UINT_DECL(
        schMode, 2, ASCENDC_TPL_UI_LIST, CONCATD_TPL_SCH_MODE_0, CONCATD_TPL_SCH_MODE_1, CONCATD_TPL_SCH_MODE_2,
        CONCATD_TPL_SCH_MODE_3));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(
    schMode, ASCENDC_TPL_UI_LIST, CONCATD_TPL_SCH_MODE_0, CONCATD_TPL_SCH_MODE_1, CONCATD_TPL_SCH_MODE_2,
    CONCATD_TPL_SCH_MODE_3)));

#endif

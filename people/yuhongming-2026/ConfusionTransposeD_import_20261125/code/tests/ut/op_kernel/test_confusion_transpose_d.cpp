/*!
 * \file test_confusion_transpose_d.cpp
 * \brief ConfusionTransposeD 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "confusion_transpose_d_tiling.h"
#include "../../../op_kernel/confusion_transpose_d.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class ConfusionTransposeDKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "ConfusionTransposeDKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "ConfusionTransposeDKernelTest TearDown" << endl;
    }
};

TEST_F(ConfusionTransposeDKernelTest, test_kernel_run)
{
    constexpr size_t size = 120;
    constexpr size_t tilingDataSize = sizeof(ConfusionTransposeDTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 120 * 4;
    constexpr size_t yByteSize = 120 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 480); ASSERT_EQ(f.gcount(), 480); }
    
    ConfusionTransposeDTilingData* tilingData = reinterpret_cast<ConfusionTransposeDTilingData*>(tiling);
    std::memset(tilingData, 0, sizeof(ConfusionTransposeDTilingData));
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    tilingData->dimNum = 4;
    tilingData->isIdentity = 0;
    tilingData->srcShape[0] = 2;
    tilingData->srcShape[1] = 3;
    tilingData->srcShape[2] = 4;
    tilingData->srcShape[3] = 5;
    tilingData->dstShape[0] = 2;
    tilingData->dstShape[1] = 4;
    tilingData->dstShape[2] = 3;
    tilingData->dstShape[3] = 5;
    tilingData->perm[0] = 0;
    tilingData->perm[1] = 2;
    tilingData->perm[2] = 1;
    tilingData->perm[3] = 3;
    tilingData->srcStrides[0] = 60;
    tilingData->srcStrides[1] = 20;
    tilingData->srcStrides[2] = 5;
    tilingData->srcStrides[3] = 1;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((confusion_transpose_d<1>), numBlocks, x, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

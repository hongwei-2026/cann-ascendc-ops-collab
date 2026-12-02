// CPU source-level tests of the actual kernel header, not an NPU simulator.
#include <iostream>
#include <limits>
#include "kernel_operator.h"
#define __STRIDEDSLICEGRAD_TILING_KEY_H__
#define private public
#include "strided_slice_grad.h"
#undef private

template <typename I>
std::vector<int64_t> Run(const int64_t* shape, const int64_t* begin, const int64_t* end, const int64_t* stride,
                         const StridedSliceGradTilingData& metadata)
{
    std::vector<I> shapeValues(metadata.rank), beginValues(metadata.numSpecs), endValues(metadata.numSpecs),
                   strideValues(metadata.numSpecs);
    for (int64_t i=0; i<metadata.rank; ++i) shapeValues[i] = static_cast<I>(shape[i]);
    for (int64_t i=0; i<metadata.numSpecs; ++i) {
        beginValues[i]=static_cast<I>(begin[i]); endValues[i]=static_cast<I>(end[i]); strideValues[i]=static_cast<I>(stride[i]);
    }
    const bool full = metadata.totalY <= 4096 && metadata.totalDy <= 4096;
    std::vector<float> dy(full ? metadata.totalDy+1 : 1, 0);
    std::vector<float> y(full ? metadata.totalY+2 : 2, -98765.0f);
    if (full) for (int64_t i=0; i<metadata.totalDy; ++i) dy[i] = static_cast<float>(i+1);
    auto tiling = metadata;
    tiling.indexBytes = sizeof(I);
    NsStridedSliceGrad::StridedSliceGrad<float> kernel;
    kernel.Init(reinterpret_cast<GM_ADDR>(shapeValues.data()), reinterpret_cast<GM_ADDR>(beginValues.data()),
                reinterpret_cast<GM_ADDR>(endValues.data()), reinterpret_cast<GM_ADDR>(strideValues.data()),
                reinterpret_cast<GM_ADDR>(dy.data()), reinterpret_cast<GM_ADDR>(y.data()+1), &tiling);
    if (!kernel.valid_) throw std::runtime_error("actual kernel Init rejected independent metadata");
    std::vector<int64_t> mapping;
    if (metadata.totalDy <= 4096) {
        for (int64_t i=0; i<metadata.totalDy; ++i) { mapping.push_back(i); mapping.push_back(kernel.MapDyToY(i)); }
    } else {
        for (int64_t i=0; i<65; ++i) {
            const int64_t selected=i*(metadata.totalDy-1)/64;
            mapping.push_back(selected); mapping.push_back(kernel.MapDyToY(selected));
        }
    }
    if (full) {
        kernel.Process();
        std::vector<float> expected(metadata.totalY, 0);
        for (int64_t i=0; i<metadata.totalDy; ++i) expected.at(mapping[2*i+1]) = dy[i];
        if (y.front()!=-98765.0f || y.back()!=-98765.0f || !std::equal(expected.begin(),expected.end(),y.begin()+1))
            throw std::runtime_error("CPU source ClearY/scatter or guard mismatch");
    }
    return mapping;
}

int main()
{
    try {
        int64_t id;
        StridedSliceGradTilingData data;
        while (std::cin >> id >> data.rank >> data.numSpecs >> data.beginMask >> data.endMask >> data.ellipsisMask
                        >> data.newAxisMask >> data.shrinkAxisMask) {
            int64_t shape[8]{}, begin[8]{}, end[8]{}, strides[8]{};
            data.totalY=1;
            for (int64_t i=0; i<data.rank; ++i) {
                std::cin >> shape[i]; data.outShape[i]=shape[i]; data.totalY*=shape[i];
            }
            for (int64_t i=0; i<data.numSpecs; ++i) std::cin >> begin[i];
            for (int64_t i=0; i<data.numSpecs; ++i) std::cin >> end[i];
            for (int64_t i=0; i<data.numSpecs; ++i) std::cin >> strides[i];
            std::cin >> data.totalDy; // Independent NumPy oracle supplies the dy element count.
            if (!std::cin) return 3;
            const auto mapping = Run<int64_t>(shape,begin,end,strides,data);
            bool fits32=true;
            for (int64_t i=0; i<data.numSpecs; ++i) {
                for (auto value : {begin[i],end[i],strides[i]})
                    fits32 = fits32 && value>=std::numeric_limits<int32_t>::min() && value<=std::numeric_limits<int32_t>::max();
            }
            if (fits32 && mapping != Run<int32_t>(shape,begin,end,strides,data))
                throw std::runtime_error("INT32/INT64 CPU source path difference");
            std::cout << "CASE " << id << " 1 " << data.rank << ' ' << data.totalY << ' ' << data.totalDy << ' ' << mapping.size()/2;
            for (auto value : mapping) std::cout << ' ' << value;
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl; return 4;
    }
}


#include <cstdint>
#include <iostream>
#include <vector>
#include "strided_slice_grad_parse.h"
#include "strided_slice_grad_tiling_data.h"
constexpr int64_t kUbElems = 2048;
struct MapState {
    int64_t rank_ = 0;
    int64_t outStride_[8]{}, begin_[8]{}, stride_[8]{}, selStride_[8]{}, isShrink_[8]{};
    int64_t MapDyToY(int64_t dyIndex) const;
};
int64_t MapState::MapDyToY(int64_t dyIndex) const
{
    int64_t rem = dyIndex;
    int64_t outLinear = 0;
    for (int64_t d = 0; d < rank_; ++d) {
        int64_t coord = begin_[d];
        if (isShrink_[d] == 0) {
            const int64_t step = selStride_[d] > 0 ? selStride_[d] : 1;
            const int64_t idx = rem / step;
            rem = rem % step;
            coord = begin_[d] + idx * stride_[d];
        }
        outLinear += coord * outStride_[d];
    }
    return outLinear;
}
int main() {
    int64_t id, rank, specs, bm, em, ell, na, sh;
    while (std::cin >> id >> rank >> specs >> bm >> em >> ell >> na >> sh) {
        int64_t shape[8]{}, begin[8]{}, end[8]{}, strides[8]{};
        for (int64_t i=0;i<rank;++i) std::cin >> shape[i];
        for (int64_t i=0;i<specs;++i) std::cin >> begin[i];
        for (int64_t i=0;i<specs;++i) std::cin >> end[i];
        for (int64_t i=0;i<specs;++i) std::cin >> strides[i];
        if (!std::cin) return 3;
        ops::SsgNorm norm;
        if (!ops::NormalizeStridedSlice(shape,rank,begin,end,strides,specs,bm,em,ell,na,sh,norm)) {
            std::cout << "CASE " << id << " 0\n";
            continue;
        }
        StridedSliceGradTilingData data;
        auto* tiling = &data;
    tiling->rank = norm.rank;
    tiling->totalY = norm.totalY;
    tiling->totalDy = norm.totalDy;
    tiling->usedCores = 1;
    tiling->dyPerCore = norm.totalDy;
    tiling->dyRemain = 0;
    tiling->clearPerCore = norm.totalY;
    tiling->clearRemain = 0;
    tiling->ubFactor = kUbElems;
    for (int64_t i = 0; i < ops::kSsgMaxRank; ++i) {
        tiling->outShape[i] = 0;
        tiling->outStride[i] = 0;
        tiling->begin[i] = 0;
        tiling->stride[i] = 0;
        tiling->size[i] = 0;
        tiling->selStride[i] = 0;
        tiling->isShrink[i] = 0;
    }
    for (int64_t i = 0; i < norm.rank; ++i) {
        tiling->outShape[i] = norm.outShape[i];
        tiling->begin[i] = norm.begin[i];
        tiling->stride[i] = norm.stride[i];
        tiling->size[i] = norm.size[i];
        tiling->isShrink[i] = norm.isShrink[i];
    }
    // outStride
    if (norm.rank > 0) {
        tiling->outStride[norm.rank - 1] = 1;
        for (int64_t i = norm.rank - 2; i >= 0; --i) {
            tiling->outStride[i] = tiling->outStride[i + 1] * tiling->outShape[i + 1];
        }
    }
    // selStride：仅非 shrink 维，从尾到头
    int64_t running = 1;
    for (int64_t i = norm.rank - 1; i >= 0; --i) {
        if (tiling->isShrink[i]) {
            tiling->selStride[i] = 0;
        } else {
            tiling->selStride[i] = running;
            running *= (tiling->size[i] > 0 ? tiling->size[i] : 1);
        }
    }


        MapState state;
        state.rank_ = data.rank;
        for (int i=0;i<8;++i) {
            state.outStride_[i]=data.outStride[i]; state.begin_[i]=data.begin[i];
            state.stride_[i]=data.stride[i]; state.selStride_[i]=data.selStride[i];
            state.isShrink_[i]=data.isShrink[i];
        }
        std::vector<int64_t> samples;
        if (norm.totalDy <= 4096) {
            for (int64_t i=0;i<norm.totalDy;++i) samples.push_back(i);
        } else {
            for (int64_t i=0;i<65;++i) samples.push_back(i*(norm.totalDy-1)/64);
        }
        std::cout << "CASE " << id << " 1 " << data.rank << ' ' << data.totalY << ' '
                  << data.totalDy << ' ' << samples.size();
        for (auto i:samples) std::cout << ' ' << i << ' ' << state.MapDyToY(i);
        std::cout << '\n';
    }
}

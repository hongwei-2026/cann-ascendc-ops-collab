// CPU source tests only. This does not model NPU instructions, caches, or pipes.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#define __aicore__
#define __gm__
using GM_ADDR = unsigned char*;
namespace AscendC {
enum class TPosition { VECCALC };
enum class HardEvent { MTE3_S };
using event_t = int;
constexpr int PIPE_ALL = 0;
inline int GetBlockIdx() { return 0; }
template <int> inline void PipeBarrier() {}
template <HardEvent> inline void SetFlag(event_t) {}
template <HardEvent> inline void WaitFlag(event_t) {}
template <typename T> struct LocalTensor {
    T* data;
    size_t size;
};
template <TPosition> struct TBuf {
    std::vector<uint64_t> memory;
    template <typename T> LocalTensor<T> Get() { return {reinterpret_cast<T*>(memory.data()), memory.size()*8/sizeof(T)}; }
};
struct TPipe {
    template <TPosition P> void InitBuffer(TBuf<P>& buffer, int64_t bytes) { buffer.memory.resize((bytes+7)/8); }
    event_t FetchEventID(HardEvent) { return 0; }
};
inline TPipe* GetTPipePtr() { static TPipe pipe; return &pipe; }
template <typename T> class GlobalTensor {
public:
    void SetGlobalBuffer(T* data, int64_t count) { data_ = data; count_ = count; }
    T GetValue(int64_t index) const { Check(index); return data_[index]; }
    void SetValue(int64_t index, T value) { Check(index); data_[index] = value; }
    GlobalTensor operator[](int64_t index) const {
        Check(index);
        GlobalTensor result; result.SetGlobalBuffer(data_+index, count_-index); return result;
    }
private:
    void Check(int64_t index) const { if (index < 0 || index >= count_) throw std::out_of_range("CPU stub GM bounds"); }
    T* data_ = nullptr;
    int64_t count_ = 0;
};
struct DataCopyExtParams { uint16_t blockCount; uint32_t blockLen, srcStride, dstStride, rsv; };
template <typename T> void Duplicate(LocalTensor<T> buffer, T value, uint32_t count) {
    if (count > buffer.size) throw std::out_of_range("CPU stub UB bounds");
    std::fill(buffer.data, buffer.data+count, value);
}
template <typename T> void DataCopyPad(GlobalTensor<T> output, LocalTensor<T> input, DataCopyExtParams params) {
    if (params.blockCount != 1 || params.blockLen % sizeof(T)) throw std::runtime_error("CPU stub copy protocol");
    const size_t count = params.blockLen / sizeof(T);
    if (count > input.size) throw std::out_of_range("CPU stub copy bounds");
    for (size_t i=0; i<count; ++i) output.SetValue(i, input.data[i]);
}
} // namespace AscendC

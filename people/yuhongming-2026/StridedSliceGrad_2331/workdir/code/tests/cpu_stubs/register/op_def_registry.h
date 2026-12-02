// Metadata-only Host API stubs. No Tensor/GetData/GetInputTensor API exists here.
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>
namespace ge {
enum DataType { DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT, DT_BF16 };
using graphStatus = int;
constexpr int GRAPH_SUCCESS=0, GRAPH_FAILED=1;
}
namespace gert {
struct Shape {
    std::vector<int64_t> dims;
    Shape() = default;
    Shape(std::initializer_list<int64_t> values): dims(values) {}
    size_t GetDimNum() const { return dims.size(); }
    int64_t GetDim(size_t index) const { return dims.at(index); }
};
struct StorageShape { Shape shape; const Shape& GetStorageShape() const { return shape; } };
struct Desc { ge::DataType type=ge::DT_INT32; ge::DataType GetDataType() const { return type; } };
struct RuntimeAttrs {
    int64_t values[5]{};
    template <typename T> const T* GetAttrPointer(size_t index) const { return reinterpret_cast<const T*>(&values[index]); }
};
struct RawTiling { size_t size=0; void SetDataSize(size_t value) { size=value; } };
struct TilingContext {
    StorageShape inputs[5], output;
    Desc descs[5];
    RuntimeAttrs attrs;
    RawTiling raw;
    void* data=nullptr;
    size_t workspace[1]{};
    uint32_t block=0;
    uint64_t key=99;
    template <typename T> T* GetTilingData() { return static_cast<T*>(data); }
    const StorageShape* GetInputShape(size_t index) const { return &inputs[index]; }
    const StorageShape* GetOutputShape(size_t) const { return &output; }
    const Desc* GetInputDesc(size_t index) const { return &descs[index]; }
    const RuntimeAttrs* GetAttrs() const { return &attrs; }
    size_t* GetWorkspaceSizes(size_t) { return workspace; }
    RawTiling* GetRawTilingData() { return &raw; }
    void SetBlockDim(uint32_t value) { block=value; }
    void SetTilingKey(uint64_t value) { key=value; }
};
struct TilingParseContext {};
struct InferShapeContext {
    Shape input, output;
    const Shape* GetInputShape(size_t) const { return &input; }
    Shape* GetOutputShape(size_t) { return &output; }
};
}
struct FakeRegistration {
    template <typename F> FakeRegistration& Tiling(F) { return *this; }
    template <typename T, typename F> FakeRegistration& TilingParse(F) { return *this; }
    template <typename F> FakeRegistration& InferShape(F) { return *this; }
};
#define IMPL_OP_OPTILING(name) static FakeRegistration registration_tiling_##name = FakeRegistration()
#define IMPL_OP_INFERSHAPE(name) static FakeRegistration registration_infer_##name = FakeRegistration()
#define __STRIDEDSLICEGRAD_TILING_KEY_H__
#define STRIDEDSLICEGRAD_TPL_SCH_MODE_0 0
#define STRIDEDSLICEGRAD_TPL_SCH_MODE_1 1
#define STRIDEDSLICEGRAD_TPL_SCH_MODE_2 2
#define GET_TPL_TILING_KEY(value) (value)

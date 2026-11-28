// Diagnostic executable only. Compile twice: custom API, and -DS013_SYSTEM_API.
#include "sample_support.h"
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#ifdef S013_SYSTEM_API
#include <aclnnop/aclnn_sync_batch_norm_gather_stats.h>
#else
#include "aclnn_sync_batch_norm_gather_stats.h"
#endif

namespace {
constexpr size_t GUARD = 128;

std::string TensorMode()
{
    const char* mode = std::getenv("S013_PROBE_TENSOR_MODE");
    if (mode && *mode) return mode;
#ifdef S013_SYSTEM_API
    return "canonical";
#else
    return "guarded";
#endif
}

std::vector<int64_t> ParseShape(const std::string& text)
{
    if (text == "scalar") return {};
    std::vector<int64_t> shape;
    std::stringstream stream(text);
    std::string part;
    while (std::getline(stream, part, ',')) {
        const auto dim = std::stoll(part);
        if (dim <= 0) throw std::runtime_error("nonpositive test dimension");
        shape.push_back(dim);
    }
    if (shape.empty()) throw std::runtime_error("empty shape argument");
    return shape;
}

int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        if (size > std::numeric_limits<int64_t>::max() / dim)
            throw std::runtime_error("shape overflow");
        size *= dim;
    }
    return size;
}

// Each allocation has guards, initialized output values, and optional input holes.
struct ProbeTensor {
    void* allocation = nullptr;
    aclTensor* tensor = nullptr;
    std::vector<int64_t> shape, strides;
    std::vector<char> initial, current;
    size_t elemBytes, storageBytes, guardBytes = GUARD;
    int64_t count;
    bool input;
    std::string name;

    ProbeTensor(std::vector<int64_t> dims, aclDataType type, size_t width,
                const std::string& file, bool isInput, const std::string& layout,
                const std::string& fill, const std::string& root)
        : shape(std::move(dims)), elemBytes(width), count(Numel(shape)), input(isInput), name(file)
    {
        const auto mode = TensorMode();
        if (mode != "canonical" && mode != "flat" && mode != "guarded_logical" && mode != "guarded")
            throw std::runtime_error("unknown S013_PROBE_TENSOR_MODE");
        guardBytes = (mode == "canonical" || mode == "flat") ? 0 : GUARD;
        if (mode == "guarded_logical" && layout != "contiguous")
            throw std::runtime_error("guarded_logical requires contiguous layout");
        strides.resize(shape.size(), 1);
        if (layout == "transpose" && shape.size() > 1) {
            for (size_t i = 1; i < shape.size(); ++i) strides[i] = strides[i - 1] * shape[i - 1];
        } else {
            for (size_t i = shape.size(); i > 1; --i) strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        if (layout == "strided") for (auto& stride : strides) stride *= 2;
        int64_t storageCount = 1;
        for (size_t i = 0; i < shape.size(); ++i) storageCount += (shape[i] - 1) * strides[i];
        storageBytes = static_cast<size_t>(storageCount) * elemBytes;
        initial.assign(guardBytes + storageBytes + guardBytes, static_cast<char>(0xA5));
        const auto dense = input ? read_file(root + "/input/" + name, count * elemBytes)
                                 : std::vector<char>(count * elemBytes);
        const uint32_t marker32 = fill == "a" ? 0x4B123456u : 0xCB654321u;
        const uint16_t marker16 = fill == "a" ? 0x5555u : 0xD555u;
        for (int64_t i = 0; i < count; ++i) {
            char* dest = initial.data() + guardBytes + Offset(i) * elemBytes;
            if (input) std::memcpy(dest, dense.data() + i * elemBytes, elemBytes);
            else if (elemBytes == 2) std::memcpy(dest, &marker16, 2);
            else std::memcpy(dest, &marker32, 4);
        }
        current = initial;
        check(aclrtMalloc(&allocation, initial.size(), ACL_MEM_MALLOC_HUGE_FIRST));
        check(aclrtMemcpy(allocation, initial.size(), initial.data(), initial.size(), ACL_MEMCPY_HOST_TO_DEVICE));
        const auto storageShape = ((mode == "canonical" || mode == "guarded_logical") && layout == "contiguous")
                                      ? shape : std::vector<int64_t>{storageCount};
        tensor = aclCreateTensor(shape.data(), shape.size(), type, strides.data(), 0, ACL_FORMAT_ND,
                                 storageShape.data(), storageShape.size(), static_cast<char*>(allocation) + guardBytes);
        if (!tensor) throw std::runtime_error("tensor creation: " + name);
    }

    int64_t Offset(int64_t linear) const
    {
        int64_t offset = 0;
        for (size_t i = shape.size(); i > 0; --i) {
            offset += (linear % shape[i - 1]) * strides[i - 1];
            linear /= shape[i - 1];
        }
        return offset;
    }

    bool FetchAndCheck(bool allowLogicalWrite)
    {
        check(aclrtMemcpy(current.data(), current.size(), allocation, current.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        auto untouched = initial;
        if (allowLogicalWrite) {
            for (int64_t i = 0; i < count; ++i) {
                const size_t offset = guardBytes + Offset(i) * elemBytes;
                std::memcpy(untouched.data() + offset, current.data() + offset, elemBytes);
            }
        }
        if (untouched != current) {
            const auto first = static_cast<size_t>(std::mismatch(untouched.begin(), untouched.end(), current.begin()).first - untouched.begin());
            const char* region = first < guardBytes ? "prefix_guard" :
                                 (first >= guardBytes + storageBytes ? "suffix_guard" : "input_or_hole");
            std::cout << "MEMORY_CHECK_FAILED: " << name << " region=" << region << " allocation_byte=" << first << std::endl;
            return false;
        }
        return true;
    }

    void Save(const std::string& root, const std::string& file) const
    {
        std::ofstream output(root + "/output/" + file, std::ios::binary);
        for (int64_t i = 0; i < count; ++i)
            output.write(current.data() + guardBytes + Offset(i) * elemBytes, elemBytes);
        if (!output) throw std::runtime_error("save: " + file);
    }

    ~ProbeTensor()
    {
        if (tensor) aclDestroyTensor(tensor);
        if (allocation) aclrtFree(allocation);
    }
};

void CheckStage(int rc, const char* stage)
{
    if (rc) {
        const char* recent = aclGetRecentErrMsg();
        if (recent && *recent) std::cerr << "ACL_RECENT_ERROR: " << recent << std::endl;
        throw std::runtime_error(std::string(stage) + " ACL error " + std::to_string(rc));
    }
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 13) {
        std::cerr << "usage: runner ROOT DEVICE f16|f32 i32|i64 MOM EPS SUM_SHAPE COUNT_SHAPE RUNNING_SHAPE LAYOUT FILL REPEAT\n";
        return 2;
    }
    try {
        const std::string root = argv[1], dtypeName = argv[3], countName = argv[4], layout = argv[10], fill = argv[11];
        const auto sumShape = ParseShape(argv[7]), countShape = ParseShape(argv[8]), runningShape = ParseShape(argv[9]);
        const auto c = sumShape.empty() ? 1 : sumShape.back();
        const auto repeat = std::stoll(argv[12]);
        if (Numel(runningShape) != c || repeat < 1 || repeat > 3 ||
            (dtypeName != "f16" && dtypeName != "f32") || (countName != "i32" && countName != "i64") ||
            (layout != "contiguous" && layout != "strided" && layout != "transpose") ||
            (fill != "a" && fill != "b")) throw std::runtime_error("invalid test arguments");
        Dl_info info{};
        if (!dladdr(reinterpret_cast<void*>(aclnnSyncBatchNormGatherStatsGetWorkspaceSize), &info) || !info.dli_fname)
            throw std::runtime_error("cannot identify API library");
        std::cout << "API_LIBRARY: " << info.dli_fname << std::endl;
        std::cout << "TENSOR_MODE: " << TensorMode() << std::endl;
        const auto dtype = dtypeName == "f16" ? ACL_FLOAT16 : ACL_FLOAT;
        const auto countType = countName == "i64" ? ACL_INT64 : ACL_INT32;
        const size_t width = dtypeName == "f16" ? 2 : 4, countWidth = countName == "i64" ? 8 : 4;
        check(aclInit(nullptr));
        const auto device = std::stoi(argv[2]);
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        for (int64_t iteration = 0; iteration < repeat; ++iteration) {
            // Fresh tensors on each iteration: system API updates mean/variance in place.
            ProbeTensor sum(sumShape, dtype, width, "total_sum.bin", true, layout, fill, root);
            ProbeTensor sq(sumShape, dtype, width, "total_square_sum.bin", true, layout, fill, root);
            ProbeTensor count(countShape, countType, countWidth, "sample_count.bin", true, layout, fill, root);
            ProbeTensor mean(runningShape, dtype, width, "mean.bin", true, layout, fill, root);
            ProbeTensor var(runningShape, dtype, width, "variance.bin", true, layout, fill, root);
            ProbeTensor bm(runningShape, dtype, width, "batch_mean.bin", false, "contiguous", fill, root);
            ProbeTensor bi(runningShape, dtype, width, "batch_invstd.bin", false, "contiguous", fill, root);
#ifndef S013_SYSTEM_API
            ProbeTensor nm(runningShape, ACL_FLOAT, 4, "new_mean.bin", false, "contiguous", fill, root);
            ProbeTensor nv(runningShape, ACL_FLOAT, 4, "new_variance.bin", false, "contiguous", fill, root);
#endif
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            CheckStage(aclnnSyncBatchNormGatherStatsGetWorkspaceSize(
                sum.tensor, sq.tensor, count.tensor, mean.tensor, var.tensor, std::stod(argv[5]), std::stod(argv[6]),
                bm.tensor, bi.tensor,
#ifndef S013_SYSTEM_API
                nm.tensor, nv.tensor,
#endif
                &workspaceSize, &executor), "WORKSPACE");
            std::cout << "WORKSPACE_OK: bytes=" << workspaceSize << std::endl;
            void* workspace = nullptr;
            if (workspaceSize) check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
            CheckStage(aclnnSyncBatchNormGatherStats(workspace, workspaceSize, executor, stream), "EXECUTE");
            CheckStage(aclrtSynchronizeStream(stream), "SYNCHRONIZE");
            bool memoryOK = true;
            auto inspect = [&](ProbeTensor& value, bool writable) {
                memoryOK = value.FetchAndCheck(writable) && memoryOK;
            };
            inspect(sum, false);
            inspect(sq, false);
            inspect(count, false);
            inspect(bm, true);
            inspect(bi, true);
            bm.Save(root, "batch_mean.bin");
            bi.Save(root, "batch_invstd.bin");
#ifdef S013_SYSTEM_API
            inspect(mean, true);
            inspect(var, true);
            mean.Save(root, "new_mean.bin");
            var.Save(root, "new_variance.bin");
#else
            inspect(mean, false);
            inspect(var, false);
            inspect(nm, true);
            inspect(nv, true);
            nm.Save(root, "new_mean.bin");
            nv.Save(root, "new_variance.bin");
#endif
            if (workspace) check(aclrtFree(workspace));
            const auto mode = TensorMode();
            const bool hasGuards = mode == "guarded" || mode == "guarded_logical";
            std::cout << "ITERATION_OK: " << iteration
                      << (memoryOK ? (hasGuards ? " GUARDS_OK INPUTS_OK" : " INPUTS_OK NO_GUARDS")
                                   : " MEMORY_CHECK_CHANGED") << std::endl;
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}

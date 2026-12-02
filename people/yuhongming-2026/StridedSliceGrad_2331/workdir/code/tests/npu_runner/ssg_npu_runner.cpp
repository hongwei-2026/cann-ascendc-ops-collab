// G002c: actual Tensor ACLNN invocation. Never substitute this runner with CPU output.
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_strided_slice_grad.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace {
constexpr size_t kGuard = 64;
constexpr unsigned char kPoison = 0xa5;
struct GuardError : std::runtime_error { using std::runtime_error::runtime_error; };

void Check(int rc, const char* stage)
{
    if (rc == 0) return;
    const char* detail = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(stage) + " rc=" + std::to_string(rc) +
                             " recent_error=" + (detail ? detail : "<none>"));
}

std::vector<int64_t> ReadVector(std::istream& input)
{
    int64_t count = -1;
    input >> count;
    // dy may gain dims via new_axis; Ascend ND limit is enforced by ACL, not this parser.
    if (!input || count < 0 || count > 25) throw std::runtime_error("invalid config vector rank");
    std::vector<int64_t> values(static_cast<size_t>(count));
    for (auto& value : values) input >> value;
    if (!input) throw std::runtime_error("incomplete config vector");
    return values;
}

size_t Elements(const std::vector<int64_t>& shape)
{
    size_t result = 1;
    for (auto dim : shape) {
        if (dim < 0 || dim > (1LL << 22)) throw std::runtime_error("invalid config dimension");
        if (dim && result > (1ULL << 24) / static_cast<size_t>(dim))
            throw std::runtime_error("probe allocation limit exceeded");
        result *= static_cast<size_t>(dim);
    }
    return result;
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i)
        strides[i - 2] = strides[i - 1] * shape[i - 1];
    return strides;
}

aclDataType ValueType(const std::string& name)
{
    if (name == "f32") return ACL_FLOAT;
    if (name == "f16") return ACL_FLOAT16;
    if (name == "bf16") return ACL_BF16;
    throw std::runtime_error("invalid value dtype");
}

std::string JsonString(const std::string& value)
{
    std::string result;
    for (char c : value) {
        if (c == '\\' || c == '"') result += '\\';
        if (c == '\n' || c == '\r') result += ' '; else result += c;
    }
    return result;
}

struct Runtime {
    bool initialized = false;
    bool deviceSet = false;
    int device;
    aclrtStream stream = nullptr;
    explicit Runtime(int id) : device(id)
    {
        std::cerr << "[stage] aclInit device=" << device << std::endl;
        Check(aclInit(nullptr), "aclInit"); initialized = true;
        Check(aclrtSetDevice(device), "aclrtSetDevice"); deviceSet = true;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
    }
    ~Runtime()
    {
        if (stream) aclrtDestroyStream(stream);
        if (deviceSet) aclrtResetDevice(device);
        if (initialized) aclFinalize();
    }
};

struct Workspace {
    void* ptr = nullptr;
    ~Workspace() { if (ptr) aclrtFree(ptr); }
};

class GuardedTensor {
public:
    aclTensor* tensor = nullptr;
    GuardedTensor(const std::string& root, const std::string& file,
                  const std::vector<int64_t>& view, const std::vector<int64_t>& storage,
                  const std::vector<int64_t>& strides, aclDataType dtype, size_t elementBytes, bool input)
        : name_(file), bytes_(Elements(storage) * elementBytes), isInput_(input)
    {
        expected_.assign(kGuard + std::max<size_t>(1, bytes_) + kGuard, kPoison);
        if (input) {
            std::ifstream in(root + "/input/" + file, std::ios::binary | std::ios::ate);
            if (!in || in.tellg() != static_cast<std::streamoff>(bytes_))
                throw std::runtime_error("input byte size mismatch: " + file);
            in.seekg(0);
            if (bytes_ && !in.read(reinterpret_cast<char*>(expected_.data() + kGuard), bytes_))
                throw std::runtime_error("input read failed: " + file);
        }
        Check(aclrtMalloc(&allocation_, expected_.size(), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc tensor");
        Check(aclrtMemcpy(allocation_, expected_.size(), expected_.data(), expected_.size(),
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy poison/input");
        tensor = aclCreateTensor(view.data(), view.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                 storage.data(), storage.size(), static_cast<char*>(allocation_) + kGuard);
        if (!tensor) throw std::runtime_error("aclCreateTensor failed: " + file);
    }
    GuardedTensor(const GuardedTensor&) = delete;
    GuardedTensor& operator=(const GuardedTensor&) = delete;
    ~GuardedTensor()
    {
        if (tensor) aclDestroyTensor(tensor);
        if (allocation_) aclrtFree(allocation_);
    }
    void Inspect(const std::string& root)
    {
        std::vector<unsigned char> actual(expected_.size());
        Check(aclrtMemcpy(actual.data(), actual.size(), allocation_, actual.size(),
                          ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy inspect");
        for (size_t i = 0; i < actual.size(); ++i) {
            const bool guard = i < kGuard || i >= kGuard + bytes_;
            if ((guard || isInput_) && actual[i] != expected_[i])
                throw GuardError("GUARD_OR_INPUT_CHANGED file=" + name_ + " byte=" + std::to_string(i));
        }
        if (!isInput_) {
            std::ofstream out(root + "/output/" + name_, std::ios::binary);
            if (!out || (bytes_ && !out.write(reinterpret_cast<char*>(actual.data() + kGuard), bytes_)))
                throw std::runtime_error("output write failed");
        }
    }
private:
    std::string name_;
    size_t bytes_;
    bool isInput_;
    void* allocation_ = nullptr;
    std::vector<unsigned char> expected_;
};

void Run(const std::string& root, int device)
{
    std::ifstream input(root + "/case.txt");
    std::string version, valueDtype, indexDtype;
    std::array<int64_t, 5> masks{};
    input >> version >> valueDtype >> indexDtype;
    if (!input || version != "SSG_NPU_V1" || (indexDtype != "i32" && indexDtype != "i64"))
        throw std::runtime_error("invalid case protocol");
    for (auto& mask : masks) input >> mask;
    const auto yShape = ReadVector(input);
    const auto dyShape = ReadVector(input);
    const auto dyStorage = ReadVector(input);
    const auto dyStrides = ReadVector(input);
    int64_t specs = -1; input >> specs;
    if (!input || specs < 0 || specs > 8 || dyShape.size() != dyStrides.size())
        throw std::runtime_error("invalid case metadata");
    const auto dtype = ValueType(valueDtype);
    const auto idxType = indexDtype == "i64" ? ACL_INT64 : ACL_INT32;
    const size_t idxBytes = indexDtype == "i64" ? 8 : 4;
    const size_t valueBytes = valueDtype == "f32" ? 4 : 2;
    std::string symbolLibrary = "unavailable";
#ifdef __linux__
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&aclnnStridedSliceGradGetWorkspaceSize), &info) && info.dli_fname)
        symbolLibrary = info.dli_fname;
#endif
    std::cerr << "[stage] symbol_library=" << symbolLibrary << std::endl;
    Runtime runtime(device);
    std::cerr << "[stage] allocate Tensor inputs/output" << std::endl;
    const std::vector<int64_t> rankMeta{static_cast<int64_t>(yShape.size())}, specMeta{specs};
    const std::vector<int64_t> oneStride{1};
    GuardedTensor shape(root, "shape.bin", rankMeta, rankMeta, oneStride, idxType, idxBytes, true);
    GuardedTensor begin(root, "begin.bin", specMeta, specMeta, oneStride, idxType, idxBytes, true);
    GuardedTensor end(root, "end.bin", specMeta, specMeta, oneStride, idxType, idxBytes, true);
    GuardedTensor strides(root, "strides.bin", specMeta, specMeta, oneStride, idxType, idxBytes, true);
    GuardedTensor dy(root, "dy.bin", dyShape, dyStorage, dyStrides, dtype, valueBytes, true);
    GuardedTensor y(root, "y.bin", yShape, yShape, ContiguousStrides(yShape), dtype, valueBytes, false);
    uint64_t workspaceBytes = 0;
    aclOpExecutor* executor = nullptr;
    std::cerr << "[stage] GetWorkspaceSize Tensor" << std::endl;
    const auto beforeWorkspace = std::chrono::steady_clock::now();
    Check(aclnnStridedSliceGradGetWorkspaceSize(shape.tensor, begin.tensor, end.tensor, strides.tensor,
          dy.tensor, masks[0], masks[1], masks[2], masks[3], masks[4], y.tensor,
          &workspaceBytes, &executor), "GetWorkspaceSize Tensor");
    const auto afterWorkspace = std::chrono::steady_clock::now();
    if (!executor) throw std::runtime_error("GetWorkspaceSize returned null executor");
    std::cerr << "[stage] workspace_bytes=" << workspaceBytes << std::endl;
    Workspace workspace;
    if (workspaceBytes) Check(aclrtMalloc(&workspace.ptr, workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace malloc");
    std::cerr << "[stage] execute" << std::endl;
    const auto beforeExecute = std::chrono::steady_clock::now();
    Check(aclnnStridedSliceGrad(workspace.ptr, workspaceBytes, executor, runtime.stream), "aclnnStridedSliceGrad");
    std::cerr << "[stage] synchronize" << std::endl;
    Check(aclrtSynchronizeStream(runtime.stream), "aclrtSynchronizeStream");
    const auto afterExecute = std::chrono::steady_clock::now();
    shape.Inspect(root); begin.Inspect(root); end.Inspect(root); strides.Inspect(root); dy.Inspect(root); y.Inspect(root);
    const auto hostWorkspace = std::chrono::duration<double, std::micro>(afterWorkspace-beforeWorkspace).count();
    const auto hostExecute = std::chrono::duration<double, std::micro>(afterExecute-beforeExecute).count();
    std::cout << "SSG_RUNNER_RESULT {\"status\":\"completed\",\"guard\":\"PASS\",\"workspace_bytes\":"
              << workspaceBytes << ",\"symbol_library\":\"" << JsonString(symbolLibrary)
              << "\",\"timing_kind\":\"host_wall_not_kernel\",\"get_workspace_host_us\":" << hostWorkspace
              << ",\"execute_and_sync_host_us\":" << hostExecute << "}" << std::endl;
}
} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc < 2 || argc > 3) throw std::runtime_error("usage: ssg_npu_runner CASE_DIRECTORY [DEVICE_ID]");
        Run(argv[1], argc == 3 ? std::stoi(argv[2]) : 0);
        return 0;
    } catch (const GuardError& error) {
        std::cerr << "[exception] " << error.what() << std::endl; return 4;
    } catch (const std::exception& error) {
        std::cerr << "[exception] " << error.what() << std::endl; return 2;
    }
}

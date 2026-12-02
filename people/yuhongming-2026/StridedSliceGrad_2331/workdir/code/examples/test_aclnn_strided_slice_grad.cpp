#include "sample_support.h"
#include "aclnn_strided_slice_grad.h"

#include <vector>

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        std::cerr << "[ssg-sample] aclInit device=" << device << std::endl;
        check(aclInit(nullptr), "aclInit");
        check(aclrtSetDevice(device), "aclrtSetDevice");
        aclrtStream stream;
        check(aclrtCreateStream(&stream), "aclrtCreateStream");
        {
            // ValueDepend 后主接口：shape/begin/end/strides 为 aclIntArray（Host）
            std::vector<int64_t> shapeVals = {2, 4, 5, 6};
            std::vector<int64_t> beginVals = {0, 1, 0, 0};
            std::vector<int64_t> endVals = {2, 4, 5, 6};
            std::vector<int64_t> stridesVals = {1, 1, 1, 1};
            aclIntArray* shapeArr = aclCreateIntArray(shapeVals.data(), shapeVals.size());
            aclIntArray* beginArr = aclCreateIntArray(beginVals.data(), beginVals.size());
            aclIntArray* endArr = aclCreateIntArray(endVals.data(), endVals.size());
            aclIntArray* stridesArr = aclCreateIntArray(stridesVals.data(), stridesVals.size());
            if (!shapeArr || !beginArr || !endArr || !stridesArr) {
                throw std::runtime_error("aclCreateIntArray failed");
            }

            Tensor dy({2, 3, 5, 6}, ACL_FLOAT, 720, "dy.bin", true, false, root);
            Tensor y({2, 4, 5, 6}, ACL_FLOAT, 960, "y.bin", false, false, root);
            int64_t beginMask = 0;
            int64_t endMask = 0;
            int64_t ellipsisMask = 0;
            int64_t newAxisMask = 0;
            int64_t shrinkAxisMask = 0;
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            std::cerr << "[ssg-sample] GetWorkspaceSize (IntArray)..." << std::endl;
            check(aclnnStridedSliceGradGetWorkspaceSize(
                      shapeArr, beginArr, endArr, stridesArr, dy.tensor, beginMask, endMask, ellipsisMask, newAxisMask,
                      shrinkAxisMask, y.tensor, &size, &executor),
                  "aclnnStridedSliceGradGetWorkspaceSize");
            std::cerr << "[ssg-sample] workspaceBytes=" << size << " executor=" << (void*)executor << std::endl;
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
            std::cerr << "[ssg-sample] aclnnStridedSliceGrad..." << std::endl;
            check(aclnnStridedSliceGrad(workspace, size, executor, stream), "aclnnStridedSliceGrad");
            std::cerr << "[ssg-sample] synchronize..." << std::endl;
            check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
            y.save(root);
            if (workspace)
                check(aclrtFree(workspace), "aclrtFree workspace");
            aclDestroyIntArray(shapeArr);
            aclDestroyIntArray(beginArr);
            aclDestroyIntArray(endArr);
            aclDestroyIntArray(stridesArr);
            std::cerr << "[ssg-sample] done" << std::endl;
        }
        check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        check(aclrtResetDevice(device), "aclrtResetDevice");
        check(aclFinalize(), "aclFinalize");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}

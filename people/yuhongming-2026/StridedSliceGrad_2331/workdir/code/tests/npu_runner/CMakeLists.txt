cmake_minimum_required(VERSION 3.16)
project(ssg_npu_probe CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(CODE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(OPP_ROOT "${CODE_ROOT}/build/packages/vendors/strided_slice_grad_custom" CACHE PATH "Built custom OPP")
find_path(OP_INCLUDE aclnn_strided_slice_grad.h PATHS "${OPP_ROOT}/op_api/include" NO_DEFAULT_PATH REQUIRED)
find_library(OP_LIBRARY cust_opapi PATHS "${OPP_ROOT}/op_api/lib" NO_DEFAULT_PATH REQUIRED)
add_executable(ssg_npu_runner ssg_npu_runner.cpp)
target_include_directories(ssg_npu_runner PRIVATE "${OP_INCLUDE}" "$ENV{ASCEND_HOME_PATH}/include")
target_link_libraries(ssg_npu_runner PRIVATE "${OP_LIBRARY}"
    "$ENV{ASCEND_HOME_PATH}/lib64/libascendcl.so"
    "$ENV{ASCEND_HOME_PATH}/lib64/libnnopbase.so" ${CMAKE_DL_LIBS})
target_compile_options(ssg_npu_runner PRIVATE -Wall -Wextra)

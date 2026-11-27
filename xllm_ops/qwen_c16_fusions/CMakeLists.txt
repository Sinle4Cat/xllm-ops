# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(qwen_c16_fusions LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "CMake build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(SOC_VERSION "Ascend910_9382" CACHE STRING "CANN target SoC")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")

set(ASCENDC_CMAKE_FILE "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
if(NOT EXISTS "${ASCENDC_CMAKE_FILE}")
    message(FATAL_ERROR "Source the CANN set_env.sh or set ASCEND_CANN_PACKAGE_PATH to the toolkit root.")
endif()
include("${ASCENDC_CMAKE_FILE}")

ascendc_library(qwen_c16_fusions SHARED op_kernel/vector_fusions.cpp)

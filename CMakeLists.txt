cmake_minimum_required(VERSION 3.16)
project(microgpt_transformer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MICROGPT_ENABLE_OPENCL "Build optional OpenCL acceleration backend when OpenCL is available" ON)

add_executable(microgpt
    src/main.cpp
    src/config.cpp
    src/tokenizer.cpp
    src/tensor.cpp
    src/parameter.cpp
    src/layers.cpp
    src/model.cpp
    src/train.cpp
    src/serialization.cpp
    src/opencl_backend.cpp
)

target_include_directories(microgpt PRIVATE include)

if(MICROGPT_ENABLE_OPENCL)
    find_package(OpenCL QUIET)
    if(OpenCL_FOUND)
        target_link_libraries(microgpt PRIVATE OpenCL::OpenCL)
        target_compile_definitions(microgpt PRIVATE MICROGPT_HAS_OPENCL=1)
        message(STATUS "OpenCL support enabled")
    else()
        message(WARNING "OpenCL requested but not found. Building CPU-only binary. Install OpenCL headers/runtime or pass -DMICROGPT_ENABLE_OPENCL=OFF to silence this warning.")
    endif()
endif()



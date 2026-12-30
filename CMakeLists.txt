cmake_minimum_required(VERSION 3.18)
# GPU architecture: 80 = A100, 86 = RTX 30xx / A10, 89 = RTX 40xx / L40S, 90 = H100.
# Must be set before project(). Override with -DCMAKE_CUDA_ARCHITECTURES="80;89".
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
project(vrp_rpd_multi_resource LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
find_package(CUDAToolkit 12.0 REQUIRED)
find_package(Threads REQUIRED)

# BRKGA framework
add_library(brkga3
    src/config.cpp src/brkga.cu src/population.cu src/island_manager.cu
    src/kernels/evolve.cu src/kernels/transpose.cu src/kernels/sort.cu
    src/kernels/sort_strategies.cu src/kernels/bb_segsort_impl.cu)
target_include_directories(brkga3 PUBLIC include)
target_link_libraries(brkga3 PUBLIC CUDA::cudart CUDA::curand)
set_target_properties(brkga3 PROPERTIES CUDA_SEPARABLE_COMPILATION ON POSITION_INDEPENDENT_CODE ON)
target_compile_options(brkga3 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 --use_fast_math>)
target_compile_definitions(brkga3 PUBLIC $<IF:$<CONFIG:Debug>,BRKGA3_LOG_LEVEL=4,BRKGA3_LOG_LEVEL=2>)

# Solver, decoder tests, random-chromosome deadlock test
# SOLVER_DIR can point to another version of solver/, to compare two decoders.
set(SOLVER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/solver" CACHE PATH "Directory with main.cu and mr_decoder.cuh")
# Most operations (2 x total requirement) an instance may have; a multiple of 32.
set(MR_MAX_OPS 2048 CACHE STRING "Decoder limit, e.g. 5120 for gr431 with requirements 1..10")
add_executable(mr_solver "${SOLVER_DIR}/main.cu")
add_executable(test_decoder tests/test_decoder.cu)
add_executable(deadlock_random scripts/deadlock_random.cu)
add_executable(schedule_hash tests/schedule_hash.cu)
foreach(t mr_solver test_decoder deadlock_random schedule_hash)
    target_include_directories(${t} PRIVATE "${SOLVER_DIR}")
    target_link_libraries(${t} PRIVATE brkga3 Threads::Threads)
    target_compile_definitions(${t} PRIVATE MR_MAX_OPS=${MR_MAX_OPS})
    # mrDecode is one host/device template; its host-only callbacks trigger warnings 20013 and 20015.
    target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=20013,20015>)
endforeach()

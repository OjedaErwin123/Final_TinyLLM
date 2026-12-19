add_library(tinyllm_tokenizer STATIC
  tokenizer/pretokenize.cpp
  tokenizer/bpe_count.cpp
  tokenizer/bpe_merge.cpp
  tokenizer/bpe_train.cpp
  tokenizer/tokenizer.cpp)
target_include_directories(tinyllm_tokenizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tinyllm_tokenizer PRIVATE tinyllm_trace tinyllm_warnings)

add_library(tinyllm_engine STATIC
  engine/weights.cpp
  engine/cpu_ops.cpp
  engine/causal_conv.cpp
  engine/kv_cache.cpp
  engine/attention.cpp
  engine/cpu_engine.cpp
  common/thread_pool.cpp)
target_include_directories(tinyllm_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
find_package(Threads REQUIRED)
target_link_libraries(tinyllm_engine PUBLIC Threads::Threads PRIVATE tinyllm_warnings)

add_library(tinyllm_sampling STATIC
  sampling/sampler.cpp
  sampling/batch_sampler.cpp)
target_include_directories(tinyllm_sampling PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tinyllm_sampling PRIVATE tinyllm_warnings)

add_library(tinyllm_generation STATIC
  generation/generate.cpp)
target_include_directories(tinyllm_generation PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tinyllm_generation PUBLIC tinyllm_engine tinyllm_sampling
                      PRIVATE tinyllm_trace tinyllm_warnings)

find_package(Threads REQUIRED)
add_library(tinyllm_server STATIC
  server/server.cpp
  server/live.cpp
  server/workload.cpp)
target_include_directories(tinyllm_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tinyllm_server PUBLIC tinyllm_generation tinyllm_tokenizer Threads::Threads
                      PRIVATE tinyllm_trace tinyllm_warnings)

# Capa sobre cuda_compat.h (ADR-0007): solo headers. Con nvcc agrega NVTX.
add_library(tinyllm_gpu_runtime INTERFACE)
target_include_directories(tinyllm_gpu_runtime INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tinyllm_gpu_runtime INTERFACE course_compat)
if(USE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(tinyllm_gpu_runtime INTERFACE CUDA::nvtx3)
endif()

# Rangos NVTX desde código C++ (no hacen nada sin CUDA).
tinyllm_cuda_sources(common/trace.cu)
add_library(tinyllm_trace STATIC common/trace.cu)
target_link_libraries(tinyllm_trace PUBLIC tinyllm_gpu_runtime PRIVATE tinyllm_warnings)

# Kernels y motor de GPU (.cu: nvcc con USE_CUDA, g++ con cuda_compat.h si no).
set(TINYLLM_GPU_SOURCES
  gpu/ops_naive.cu
  gpu/attention_naive.cu
  gpu/gpu_engine.cu
  gpu/bpe_gpu.cu
  gpu/device_info.cu
  gpu/gemm_tiled.cu
  gpu/warp_ops.cu
  gpu/attention_fused.cu
  gpu/sampling_gpu.cu)
tinyllm_cuda_sources(${TINYLLM_GPU_SOURCES})
add_library(tinyllm_gpu STATIC ${TINYLLM_GPU_SOURCES} gpu/gpu_options.cpp
            gpu/gpu_batch_sampler.cpp)
target_link_libraries(tinyllm_gpu PUBLIC tinyllm_gpu_runtime tinyllm_engine tinyllm_tokenizer
                      tinyllm_sampling
                      PRIVATE tinyllm_warnings)
if(USE_CUDA)
  # Quien enlace la biblioteca (también desde .cpp) necesita el runtime de CUDA.
  target_link_libraries(tinyllm_gpu PUBLIC CUDA::cudart)
endif()

tinyllm_add_test(test_infra infra/test_smoke_kernel.cu LIBS course_compat)
tinyllm_add_test(test_gpu_runtime gpu/test_runtime.cu LIBS tinyllm_gpu_runtime)
tinyllm_add_test(test_gpu_ops_naive gpu/test_ops_naive.cu LIBS tinyllm_gpu tinyllm_engine)
tinyllm_add_test(test_gpu_attention_naive gpu/test_attention_naive.cu LIBS tinyllm_gpu tinyllm_engine)
tinyllm_add_test(test_gpu_engine gpu/test_gpu_engine.cpp LIBS tinyllm_gpu)
tinyllm_add_test(test_gemm_tiled gpu/test_gemm_tiled.cu LIBS tinyllm_gpu tinyllm_engine)
tinyllm_add_test(test_warp_ops gpu/test_warp_ops.cu LIBS tinyllm_gpu tinyllm_engine)
tinyllm_add_test(test_attention_fused gpu/test_attention_fused.cu LIBS tinyllm_gpu)
tinyllm_add_test(test_sampling_gpu gpu/test_sampling_gpu.cpp LIBS tinyllm_gpu)
tinyllm_add_test(test_gpu_batch_sampler gpu/test_gpu_batch_sampler.cpp LIBS tinyllm_gpu tinyllm_server
                 TIMEOUT 300)
tinyllm_add_test(test_gpu_options gpu/test_gpu_options.cpp LIBS tinyllm_gpu)
tinyllm_add_test(test_bpe_gpu gpu/test_bpe_gpu.cu LIBS tinyllm_gpu tinyllm_tokenizer TIMEOUT 600)
target_compile_definitions(test_bpe_gpu PRIVATE TINYLLM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")
# El test es .cpp: no ve __CUDACC__, así que el backend esperado se lo dice CMake.
if(USE_CUDA)
  set(TINYLLM_EXPECTED_BACKEND "GPU (nvcc)")
else()
  set(TINYLLM_EXPECTED_BACKEND "CPU emulation")
endif()
target_compile_definitions(test_gpu_engine PRIVATE
  "TINYLLM_EXPECTED_BACKEND=\"${TINYLLM_EXPECTED_BACKEND}\"")
tinyllm_add_test(test_pretokenize tokenizer/test_pretokenize.cpp LIBS tinyllm_tokenizer)
tinyllm_add_test(test_bpe_count tokenizer/test_bpe_count.cpp LIBS tinyllm_tokenizer)
tinyllm_add_test(test_bpe_merge tokenizer/test_bpe_merge.cpp LIBS tinyllm_tokenizer)
tinyllm_add_test(test_bpe_train tokenizer/test_bpe_train.cpp LIBS tinyllm_tokenizer)
tinyllm_add_test(test_tokenizer tokenizer/test_tokenizer.cpp LIBS tinyllm_tokenizer)
target_compile_definitions(test_tokenizer PRIVATE TINYLLM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")
tinyllm_add_test(test_weights engine/test_weights.cpp LIBS tinyllm_engine)
tinyllm_add_test(test_cpu_ops engine/test_cpu_ops.cpp LIBS tinyllm_engine)
tinyllm_add_test(test_causal_conv engine/test_causal_conv.cpp LIBS tinyllm_engine)
tinyllm_add_test(test_attention engine/test_attention.cpp LIBS tinyllm_engine)
tinyllm_add_test(test_cpu_seq_engine engine/test_cpu_seq_engine.cpp LIBS tinyllm_engine)
tinyllm_add_test(test_golden engine/test_golden.cpp LIBS tinyllm_engine tinyllm_gpu)
tinyllm_add_test(test_cpu_mt_engine engine/test_cpu_mt_engine.cpp LIBS tinyllm_engine)
tinyllm_add_test(test_thread_pool common/test_thread_pool.cpp LIBS tinyllm_engine TIMEOUT 120)
tinyllm_add_test(test_sampler sampling/test_sampler.cpp LIBS tinyllm_sampling)
target_compile_definitions(test_sampler PRIVATE TINYLLM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
tinyllm_add_test(test_batch_sampler sampling/test_batch_sampler.cpp LIBS tinyllm_sampling)
tinyllm_add_test(test_generate generation/test_generate.cpp LIBS tinyllm_generation)
tinyllm_add_test(test_server server/test_server.cpp LIBS tinyllm_server TIMEOUT 60)
target_compile_definitions(test_server PRIVATE TINYLLM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")
tinyllm_add_test(test_workload server/test_workload.cpp LIBS tinyllm_server)
tinyllm_add_test(test_live server/test_live.cpp LIBS tinyllm_server)
tinyllm_add_test(test_server_concurrency server/test_server_concurrency.cpp LIBS tinyllm_server
                 TIMEOUT 120)

# Tests de los scripts de Python, sin dependencias fuera de la biblioteca estándar (test_figures
# se salta sin matplotlib).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME python.clean_corpus
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_clean_corpus
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.scoreboard
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_scoreboard
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.crossover
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_crossover
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.sweeps_table
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_sweeps_table
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.hf_tokenizer_bench
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_hf_tokenizer_bench
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.sampling_reference
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_sampling_reference
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.nsys_breakdown
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_nsys_breakdown
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.profile_torch
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_profile_torch
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.nsys_timeline
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_nsys_timeline
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.roofline
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_roofline
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.figures
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_figures
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.build_report
           COMMAND ${Python3_EXECUTABLE} -m unittest -v test_build_report
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
endif()

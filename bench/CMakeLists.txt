# Benchmarks: ejecutables que miden, no tests. Escriben CSV para el informe.
add_executable(bench_metrics bench_metrics.cpp)
target_link_libraries(bench_metrics PRIVATE tinyllm_server tinyllm_warnings)

# El commit va en cada fila del CSV, para saber qué código produjo cada número.
execute_process(COMMAND git rev-parse --short HEAD
                WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                OUTPUT_VARIABLE TINYLLM_GIT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
add_executable(bench_engine bench_engine.cpp)
target_link_libraries(bench_engine PRIVATE tinyllm_server tinyllm_gpu tinyllm_warnings)
target_compile_definitions(bench_engine PRIVATE TINYLLM_GIT_COMMIT="${TINYLLM_GIT_COMMIT}")

tinyllm_cuda_sources(bench_attention.cu)
add_executable(bench_attention bench_attention.cu)
target_link_libraries(bench_attention PRIVATE tinyllm_gpu tinyllm_warnings)
target_compile_definitions(bench_attention PRIVATE TINYLLM_GIT_COMMIT="${TINYLLM_GIT_COMMIT}")

tinyllm_cuda_sources(bench_kernels.cu)
add_executable(bench_kernels bench_kernels.cu)
target_link_libraries(bench_kernels PRIVATE tinyllm_gpu tinyllm_warnings)
target_compile_definitions(bench_kernels PRIVATE TINYLLM_GIT_COMMIT="${TINYLLM_GIT_COMMIT}")

add_executable(bench_sweeps bench_sweeps.cpp)
target_link_libraries(bench_sweeps PRIVATE tinyllm_server tinyllm_gpu tinyllm_warnings)
target_compile_definitions(bench_sweeps PRIVATE TINYLLM_GIT_COMMIT="${TINYLLM_GIT_COMMIT}")

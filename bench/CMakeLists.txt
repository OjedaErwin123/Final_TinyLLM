# Benchmarks: ejecutables que miden, no tests. Escriben CSV para el informe.
add_executable(bench_metrics bench_metrics.cpp)
target_link_libraries(bench_metrics PRIVATE tinyllm_server tinyllm_warnings)

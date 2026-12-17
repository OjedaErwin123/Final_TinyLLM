add_executable(tinyllm_bpe tinyllm_bpe.cpp)
target_link_libraries(tinyllm_bpe PRIVATE tinyllm_tokenizer tinyllm_warnings)

add_executable(tinyllm_generate tinyllm_generate.cpp)
target_link_libraries(tinyllm_generate PRIVATE tinyllm_generation tinyllm_gpu tinyllm_tokenizer
                      tinyllm_warnings)

add_executable(tinyllm_serve tinyllm_serve.cpp)
target_link_libraries(tinyllm_serve PRIVATE tinyllm_server tinyllm_gpu tinyllm_trace tinyllm_warnings)

add_executable(tinyllm_demo tinyllm_demo.cpp)
target_link_libraries(tinyllm_demo PRIVATE tinyllm_server tinyllm_gpu tinyllm_trace tinyllm_warnings)

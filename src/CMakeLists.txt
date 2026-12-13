add_library(tinyllm_tokenizer STATIC
  tokenizer/pretokenize.cpp)
target_include_directories(tinyllm_tokenizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tinyllm_tokenizer PRIVATE tinyllm_warnings)

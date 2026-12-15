# Un mismo archivo .cu se compila de dos maneras (ver docs/adr/0003):
#   USE_CUDA=ON  -> nvcc, kernels reales en la GPU
#   USE_CUDA=OFF -> g++ como C++ (-x c++); cuda_compat.h emula los kernels con std::thread
#
# tinyllm_cuda_sources(<archivos .cu>...) marca los archivos según el modo.
function(tinyllm_cuda_sources)
  if(USE_CUDA)
    return()
  endif()
  set_source_files_properties(${ARGN} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xc++")
endfunction()

# tinyllm_add_test(<nombre> <fuentes>... [LIBS <bibliotecas>...])
# Crea un ejecutable de GoogleTest y registra cada TEST en CTest.
function(tinyllm_add_test name)
  cmake_parse_arguments(ARG "" "TIMEOUT" "LIBS" ${ARGN})
  set(sources ${ARG_UNPARSED_ARGUMENTS})
  set(cuda_sources ${sources})
  list(FILTER cuda_sources INCLUDE REGEX "\\.cu$")
  if(cuda_sources)
    tinyllm_cuda_sources(${cuda_sources})
  endif()
  add_executable(${name} ${sources})
  target_link_libraries(${name} PRIVATE GTest::gtest_main tinyllm_warnings ${ARG_LIBS})
  # PRE_TEST: los tests se listan al correr ctest, no al compilar. Así un build con CUDA
  # se puede compilar en una máquina sin GPU y correr después en Colab.
  # TIMEOUT (segundos): para tests que, si hay un bug, se cuelgan en lugar de fallar (deadlocks,
  # un slot que nunca se libera). ctest los corta y los da por fallados.
  if(ARG_TIMEOUT)
    gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST PROPERTIES TIMEOUT ${ARG_TIMEOUT})
  else()
    gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
  endif()
endfunction()

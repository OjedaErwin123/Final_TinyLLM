cmake_minimum_required(VERSION 3.24)

project(TinyLLM VERSION 0.1.0 LANGUAGES CXX)

# Sin CUDA:  cmake -S . -B build && cmake --build build      -> motor CPU, kernels emulados y tests
# Con CUDA:  cmake -S . -B build -DUSE_CUDA=ON               -> además, los kernels compilados con nvcc
option(USE_CUDA "Compilar los kernels con nvcc (si no, se emulan en CPU con cuda_compat.h)" OFF)
option(TINYLLM_TSAN "Compilar con ThreadSanitizer" OFF)
option(TINYLLM_BUILD_TESTS "Compilar los tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Tipo de build" FORCE)
endif()

if(USE_CUDA)
  # 75 = Turing (T4 de Colab). Se puede cambiar con -DCMAKE_CUDA_ARCHITECTURES=...
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

find_package(Threads REQUIRED)

if(TINYLLM_TSAN)
  add_compile_options(-fsanitize=thread -g -O1)
  add_link_options(-fsanitize=thread)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(TinyLLMKernels)

# Material del curso (submódulo fijado): cuda_compat.h y el código de referencia en PyTorch.
set(TINYLLM_COURSE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/lia-221-2026")
if(NOT EXISTS "${TINYLLM_COURSE_DIR}/ec2/common/cuda_compat.h")
  message(FATAL_ERROR "Falta el submódulo del curso. Ejecuta: git submodule update --init")
endif()
add_library(course_compat INTERFACE)
target_include_directories(course_compat SYSTEM INTERFACE "${TINYLLM_COURSE_DIR}/ec2/common")
target_link_libraries(course_compat INTERFACE Threads::Threads)

# Opciones de advertencias para el código propio (no para terceros).
add_library(tinyllm_warnings INTERFACE)
target_compile_options(tinyllm_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion>)

add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(bench)

if(TINYLLM_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  # Fijado por commit (v1.15.2): el SHA de git identifica el contenido exacto.
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)
  add_subdirectory(tests)
endif()

message(STATUS "TinyLLM: USE_CUDA=${USE_CUDA} TSAN=${TINYLLM_TSAN} build=${CMAKE_BUILD_TYPE}")

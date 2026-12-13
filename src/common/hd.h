#pragma once

// TINYLLM_HD marca funciones que se usan igual en el host y en un kernel.
// Con nvcc es __host__ __device__; con g++ (incluida la emulación) no agrega nada.
#if defined(__CUDACC__)
#define TINYLLM_HD __host__ __device__
#else
#define TINYLLM_HD
#endif

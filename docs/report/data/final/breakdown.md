### `serve_1.sqlite` — rango `batch` (1 apariciones, 73.56 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 52.87 | 71.9 |
| copias (sin kernel) | 0.30 | 0.4 |
| huecos | 20.39 | 27.7 |

6708 kernels, 328 copias o memset (0.29 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `request` | 1 | 73.13 | 73.126 |
| `decode` | 63 | 62.45 | 0.990 |
| `sample` | 64 | 5.77 | 0.084 |
| `prefill` | 1 | 4.27 | 4.265 |
| `tokenize` | 1 | 0.04 | 0.036 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `gemvKernel` | 1576 | 11.69 | 22.1 |
| `layerNormKernel` | 1216 | 10.57 | 20.0 |
| `weightedValuesKernel` | 378 | 10.09 | 19.1 |
| `scoresKernel` | 378 | 6.28 | 11.9 |
| `addKernel` | 1152 | 2.78 | 5.3 |
| `linearTiledKernel` | 24 | 2.75 | 5.2 |
| `softmaxKernel` | 378 | 2.05 | 3.9 |
| `convKernel` | 384 | 1.72 | 3.2 |
| `updateHistoryKernel` | 384 | 1.57 | 3.0 |
| `kvWriteKernel` | 384 | 1.32 | 2.5 |


### `serve_1.sqlite` — rango `decode` dentro de `batch` (63 apariciones, 62.45 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 48.91 | 78.3 |
| copias (sin kernel) | 0.29 | 0.5 |
| huecos | 13.26 | 21.2 |

6615 kernels, 315 copias o memset (0.26 MB).

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `gemvKernel` | 1575 | 11.68 | 23.9 |
| `layerNormKernel` | 1197 | 10.41 | 21.3 |
| `weightedValuesKernel` | 378 | 10.09 | 20.6 |
| `scoresKernel` | 378 | 6.28 | 12.8 |
| `addKernel` | 1134 | 2.73 | 5.6 |
| `softmaxKernel` | 378 | 2.05 | 4.2 |
| `convKernel` | 378 | 1.68 | 3.4 |
| `updateHistoryKernel` | 378 | 1.55 | 3.2 |
| `kvWriteKernel` | 378 | 1.30 | 2.7 |
| `geluKernel` | 378 | 0.93 | 1.9 |


### `serve_16.sqlite` — rango `batch` (1 apariciones, 334.21 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 149.68 | 44.8 |
| copias (sin kernel) | 0.79 | 0.2 |
| huecos | 183.75 | 55.0 |

8313 kernels, 533 copias o memset (4.56 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `request` | 16 | 5229.68 | 325.935 |
| `decode` | 65 | 139.72 | 1.899 |
| `sample` | 81 | 130.78 | 1.516 |
| `prefill` | 16 | 61.12 | 3.593 |
| `tokenize` | 16 | 0.39 | 0.024 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 1984 | 92.79 | 62.0 |
| `scoresKernel` | 390 | 13.45 | 9.0 |
| `layerNormKernel` | 1539 | 11.47 | 7.7 |
| `flashKernel` | 96 | 10.62 | 7.1 |
| `weightedValuesKernel` | 390 | 9.22 | 6.2 |
| `addKernel` | 1458 | 3.23 | 2.2 |
| `convKernel` | 486 | 2.06 | 1.4 |
| `updateHistoryKernel` | 486 | 1.75 | 1.2 |
| `softmaxKernel` | 390 | 1.73 | 1.2 |
| `kvWriteKernel` | 486 | 1.49 | 1.0 |


### `serve_16.sqlite` — rango `decode` dentro de `batch` (65 apariciones, 139.72 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 95.91 | 68.6 |
| copias (sin kernel) | 0.56 | 0.4 |
| huecos | 43.25 | 31.0 |

6825 kernels, 325 copias o memset (4.16 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `tokenize` | 4 | 0.09 | 0.022 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 1600 | 54.65 | 57.0 |
| `scoresKernel` | 390 | 13.45 | 14.0 |
| `weightedValuesKernel` | 390 | 9.22 | 9.6 |
| `layerNormKernel` | 1235 | 9.03 | 9.4 |
| `addKernel` | 1170 | 2.47 | 2.6 |
| `softmaxKernel` | 390 | 1.73 | 1.8 |
| `convKernel` | 390 | 1.56 | 1.6 |
| `updateHistoryKernel` | 390 | 1.38 | 1.4 |
| `kvWriteKernel` | 390 | 1.14 | 1.2 |
| `geluKernel` | 390 | 0.92 | 1.0 |


### `s3_prefill.sqlite` — rango `prefill` (2 apariciones, 1305.37 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 1301.60 | 99.7 |
| copias (sin kernel) | 0.08 | 0.0 |
| huecos | 3.69 | 0.3 |

366 kernels, 38 copias o memset (0.36 MB).

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 96 | 969.39 | 74.5 |
| `flashKernel` | 24 | 313.57 | 24.1 |
| `layerNormKernel` | 74 | 6.11 | 0.5 |
| `geluKernel` | 24 | 4.10 | 0.3 |
| `addKernel` | 72 | 4.07 | 0.3 |
| `kvWriteKernel` | 24 | 2.07 | 0.2 |
| `convKernel` | 24 | 2.02 | 0.2 |
| `embeddingKernel` | 2 | 0.14 | 0.0 |
| `updateHistoryKernel` | 24 | 0.08 | 0.0 |
| `gemvKernel` | 2 | 0.05 | 0.0 |


### `torch_s1.sqlite` — rango `torch_eager` (1 apariciones, 328.96 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 34.84 | 10.6 |
| copias (sin kernel) | 0.32 | 0.1 |
| huecos | 293.79 | 89.3 |

5640 kernels, 120 copias o memset (0.49 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `step` | 30 | 328.58 | 10.723 |
| `decode` | 30 | 296.49 | 9.689 |
| `sample` | 30 | 29.06 | 0.940 |
| `cub::DeviceScan::InclusiveScan` | 30 | 1.22 | 0.041 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `vectorized_elementwise_kernel` | 2130 | 6.60 | 18.9 |
| `fmha_cutlassF_f32_aligned_64x64_rf_sm75` | 180 | 6.35 | 18.2 |
| `kernel` | 720 | 6.24 | 17.9 |
| `vectorized_layer_norm_kernel` | 570 | 4.51 | 13.0 |
| `elementwise_kernel` | 900 | 3.71 | 10.7 |
| `reduce_kernel` | 270 | 2.33 | 6.7 |
| `radixSortKVInPlace` | 30 | 1.69 | 4.9 |
| `elementwise_kernel_with_index` | 390 | 0.96 | 2.8 |
| `CatArrayBatchedCopy_vectorized` | 180 | 0.78 | 2.2 |
| `_assert_async_cuda_kernel` | 60 | 0.41 | 1.2 |


### `torch_s1.sqlite` — rango `torch_compiled` (1 apariciones, 137.50 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 23.68 | 17.2 |
| copias (sin kernel) | 0.32 | 0.2 |
| huecos | 113.50 | 82.5 |

3270 kernels, 120 copias o memset (0.49 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `step` | 30 | 136.99 | 4.378 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `fmha_cutlassF_f32_aligned_64x64_rf_sm75` | 180 | 6.41 | 27.1 |
| `kernel` | 540 | 4.28 | 18.1 |
| `gemv2T_kernel_val` | 210 | 2.05 | 8.7 |
| `radixSortKVInPlace` | 30 | 1.80 | 7.6 |
| `vectorized_elementwise_kernel` | 540 | 1.63 | 6.9 |
| `triton_red_fused_add_addmm_mul_native_layer_norm_sum_t_unsqueeze_view_9` | 150 | 1.23 | 5.2 |
| `reduce_kernel` | 90 | 0.95 | 4.0 |
| `triton_per_fused_add_addmm_native_layer_norm_view_10` | 150 | 0.62 | 2.6 |
| `triton_per_fused_add_addmm_native_layer_norm_view_8` | 150 | 0.61 | 2.6 |
| `triton_poi_fused_addmm_gelu_view_7` | 180 | 0.57 | 2.4 |


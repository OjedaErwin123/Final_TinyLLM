### `serve_1` — rango `batch` (1 apariciones, 78.06 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 49.20 | 63.0 |
| copias (sin kernel) | 0.30 | 0.4 |
| huecos | 28.55 | 36.6 |

6708 kernels, 328 copias o memset (0.29 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `request` | 1 | 77.77 | 77.769 |
| `decode` | 63 | 65.96 | 1.036 |
| `sample` | 64 | 7.29 | 0.113 |
| `prefill` | 1 | 3.92 | 3.917 |
| `tokenize` | 1 | 0.03 | 0.031 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `gemvKernel` | 1576 | 11.12 | 22.6 |
| `layerNormKernel` | 1216 | 9.87 | 20.1 |
| `weightedValuesKernel` | 378 | 9.45 | 19.2 |
| `scoresKernel` | 378 | 5.70 | 11.6 |
| `addKernel` | 1152 | 2.60 | 5.3 |
| `linearTiledKernel` | 24 | 2.45 | 5.0 |
| `softmaxKernel` | 378 | 1.87 | 3.8 |
| `convKernel` | 384 | 1.59 | 3.2 |
| `updateHistoryKernel` | 384 | 1.45 | 3.0 |
| `kvWriteKernel` | 384 | 1.22 | 2.5 |

### `serve_1` — rango `decode` dentro de `batch` (63 apariciones, 65.96 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 45.65 | 69.2 |
| copias (sin kernel) | 0.29 | 0.4 |
| huecos | 20.02 | 30.3 |

6615 kernels, 315 copias o memset (0.26 MB).

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `gemvKernel` | 1575 | 11.12 | 24.4 |
| `layerNormKernel` | 1197 | 9.72 | 21.3 |
| `weightedValuesKernel` | 378 | 9.45 | 20.7 |
| `scoresKernel` | 378 | 5.70 | 12.5 |
| `addKernel` | 1134 | 2.55 | 5.6 |
| `softmaxKernel` | 378 | 1.87 | 4.1 |
| `convKernel` | 378 | 1.56 | 3.4 |
| `updateHistoryKernel` | 378 | 1.43 | 3.1 |
| `kvWriteKernel` | 378 | 1.20 | 2.6 |
| `geluKernel` | 378 | 0.87 | 1.9 |

### `serve_16` — rango `batch` (1 apariciones, 219.66 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 118.46 | 53.9 |
| copias (sin kernel) | 0.73 | 0.3 |
| huecos | 100.47 | 45.7 |

8313 kernels, 533 copias o memset (4.56 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `request` | 16 | 3439.99 | 214.947 |
| `decode` | 65 | 88.61 | 1.224 |
| `sample` | 81 | 79.17 | 1.201 |
| `prefill` | 16 | 49.56 | 3.156 |
| `tokenize` | 16 | 0.39 | 0.024 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 1959 | 73.59 | 62.1 |
| `scoresKernel` | 390 | 9.84 | 8.3 |
| `layerNormKernel` | 1539 | 9.20 | 7.8 |
| `flashKernel` | 96 | 8.92 | 7.5 |
| `weightedValuesKernel` | 390 | 7.36 | 6.2 |
| `addKernel` | 1458 | 2.51 | 2.1 |
| `convKernel` | 486 | 1.63 | 1.4 |
| `updateHistoryKernel` | 486 | 1.35 | 1.1 |
| `softmaxKernel` | 390 | 1.27 | 1.1 |
| `kvWriteKernel` | 486 | 1.15 | 1.0 |

### `serve_16` — rango `decode` dentro de `batch` (65 apariciones, 88.61 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 73.25 | 82.7 |
| copias (sin kernel) | 0.51 | 0.6 |
| huecos | 14.85 | 16.8 |

6825 kernels, 325 copias o memset (4.16 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `tokenize` | 3 | 0.07 | 0.025 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 1575 | 41.71 | 56.9 |
| `scoresKernel` | 390 | 9.84 | 13.4 |
| `weightedValuesKernel` | 390 | 7.36 | 10.0 |
| `layerNormKernel` | 1235 | 7.03 | 9.6 |
| `addKernel` | 1170 | 1.85 | 2.5 |
| `softmaxKernel` | 390 | 1.27 | 1.7 |
| `convKernel` | 390 | 1.20 | 1.6 |
| `updateHistoryKernel` | 390 | 1.03 | 1.4 |
| `kvWriteKernel` | 390 | 0.84 | 1.1 |
| `geluKernel` | 390 | 0.68 | 0.9 |

### `s3_prefill` — rango `prefill` (2 apariciones, 1252.02 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 1248.33 | 99.7 |
| copias (sin kernel) | 0.07 | 0.0 |
| huecos | 3.62 | 0.3 |

366 kernels, 38 copias o memset (0.36 MB).

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 96 | 919.96 | 73.7 |
| `flashKernel` | 24 | 310.06 | 24.8 |
| `layerNormKernel` | 74 | 6.05 | 0.5 |
| `addKernel` | 72 | 4.03 | 0.3 |
| `geluKernel` | 24 | 4.00 | 0.3 |
| `kvWriteKernel` | 24 | 2.03 | 0.2 |
| `convKernel` | 24 | 1.93 | 0.2 |
| `embeddingKernel` | 2 | 0.14 | 0.0 |
| `updateHistoryKernel` | 24 | 0.08 | 0.0 |
| `gemvKernel` | 2 | 0.05 | 0.0 |

### `torch_s1` — rango `torch_eager` (1 apariciones, 232.62 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 34.78 | 15.0 |
| copias (sin kernel) | 0.32 | 0.1 |
| huecos | 197.51 | 84.9 |

5640 kernels, 120 copias o memset (0.49 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `step` | 30 | 232.34 | 7.754 |
| `decode` | 30 | 209.87 | 7.017 |
| `sample` | 30 | 20.47 | 0.663 |
| `cub::DeviceScan::InclusiveScan` | 30 | 0.84 | 0.027 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `vectorized_elementwise_kernel` | 2130 | 6.58 | 18.9 |
| `fmha_cutlassF_f32_aligned_64x64_rf_sm75` | 180 | 6.35 | 18.2 |
| `kernel` | 720 | 6.24 | 17.9 |
| `vectorized_layer_norm_kernel` | 570 | 4.50 | 12.9 |
| `elementwise_kernel` | 900 | 3.70 | 10.6 |
| `reduce_kernel` | 270 | 2.32 | 6.7 |
| `radixSortKVInPlace` | 30 | 1.69 | 4.9 |
| `elementwise_kernel_with_index` | 390 | 0.96 | 2.8 |
| `CatArrayBatchedCopy_vectorized` | 180 | 0.77 | 2.2 |
| `_assert_async_cuda_kernel` | 60 | 0.41 | 1.2 |

### `torch_s1` — rango `torch_compiled` (1 apariciones, 98.73 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 23.27 | 23.6 |
| copias (sin kernel) | 0.32 | 0.3 |
| huecos | 75.13 | 76.1 |

3270 kernels, 120 copias o memset (0.49 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `step` | 30 | 98.35 | 3.180 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `fmha_cutlassF_f32_aligned_64x64_rf_sm75` | 180 | 6.37 | 27.4 |
| `kernel` | 540 | 4.29 | 18.5 |
| `gemv2T_kernel_val` | 210 | 2.05 | 8.8 |
| `radixSortKVInPlace` | 30 | 1.80 | 7.7 |
| `vectorized_elementwise_kernel` | 540 | 1.63 | 7.0 |
| `reduce_kernel` | 90 | 0.96 | 4.1 |
| `triton_red_fused_add_addmm_mul_native_layer_norm_sum_t_unsqueeze_view_9` | 150 | 0.87 | 3.7 |
| `triton_per_fused_add_addmm_native_layer_norm_view_10` | 150 | 0.62 | 2.7 |
| `triton_per_fused_add_addmm_native_layer_norm_view_8` | 150 | 0.61 | 2.6 |
| `triton_poi_fused_addmm_gelu_view_7` | 180 | 0.57 | 2.5 |


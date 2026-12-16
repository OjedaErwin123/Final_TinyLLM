# Mediciones de §6.2

Todas en la T4 de Colab con el código de `opt` (EXP-008). Cada sección dice el commit, la sesión y
dónde están los datos.

## 6.2.1 Kernel por kernel

- **Commit:** `56012c0` (PR #75).
- **Sesión:** 2026-12-16, de 20:59 a 21:08 UTC. La GPU estuvo a 1 590 MHz al inicio y al final, sin
  throttling, entre 50 y 67 °C.
- **Datos:** `data/s62_kernels.csv` y `data/s62_gpu.txt`. La tabla sale de `python/crossover.py`.
- **Cómo se midió:** con `bench_kernels`.
  - **Tamaños:** de 1 a 2 048 filas, con d_model 256 (el modelo entrenado, hasta su contexto de 256)
    y 1 024 (el de escala).
  - **Corridas:** mediana de 10 después de 3 de calentamiento. En CPU, las corridas de más de 1 s se
    midieron 3 veces después de 1 de calentamiento (columna `runs`): lineales con 256 filas o más
    con d_model 1 024, y la atención con 2 048.
  - **CPU:** CPU-mt usa 2 hilos, que son los de la VM. Lo compara con la mejor CPU que tiene el motor
    para ese kernel. Embedding, layer norm, convolución y residual el motor CPU-mt los corre en un
    hilo, así que se comparan con cpu-seq.
  - **GPU, "solo kernel":** la mejor implementación, medida con eventos CUDA.
  - **GPU, "con PCIe":** la que usa `opt`, más la copia de las activaciones de entrada y de la
    salida, desde y hacia memoria del host paginable (`std::vector`). Los pesos y el KV cache no se
    copian, porque en el motor viven en la GPU.

**Cómo se define el cruce:** es el menor tamaño desde el cual la GPU gana en él y en todos los
mayores.

| Kernel | d_model | CPU | Cruce, solo kernel | Cruce, con PCIe | Más grande: CPU / GPU (ms) |
|---|---:|---|---|---|---|
| attention | 256 | cpu-mt | 4 filas | 64 filas | 256 filas: 7.667 / 0.4084 |
| attention | 1024 | cpu-mt | 16 filas | 16 filas | 2048 filas: 1914 / 20.79 |
| bpe_encode | — | cpu-seq | — | no hay (CPU gana en 2162547 bytes) | 2162547 bytes: 82.42 / 302.3 |
| causal_conv | 256 | cpu-seq | 16 filas | 64 filas | 256 filas: 0.3356 / 0.01459 |
| causal_conv | 1024 | cpu-seq | 4 filas | 16 filas | 2048 filas: 11.65 / 0.1088 |
| embedding | 256 | cpu-seq | 256 filas | no hay (CPU gana en 256 filas) | 256 filas: 0.01519 / 0.01013 |
| embedding | 1024 | cpu-seq | 64 filas | no hay (CPU gana en 2048 filas) | 2048 filas: 1.086 / 0.1003 |
| gelu | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 1.836 / 0.01229 |
| gelu | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 60.06 / 0.3205 |
| layernorm | 256 | cpu-seq | 16 filas | 64 filas | 256 filas: 0.1995 / 0.01229 |
| layernorm | 1024 | cpu-seq | 16 filas | 64 filas | 2048 filas: 6.125 / 0.1453 |
| linear_fc1 | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 88.02 / 0.3806 |
| linear_fc1 | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 7265 / 21.27 |
| linear_fc2 | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 43.54 / 0.3796 |
| linear_fc2 | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 5842 / 20.87 |
| linear_logits | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 42.78 / 0.33 |
| linear_logits | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 1492 / 5.015 |
| linear_proj | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 21.12 / 0.1158 |
| linear_proj | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 1447 / 4.894 |
| linear_qkv | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 32.15 / 0.2826 |
| linear_qkv | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 4916 / 15.71 |
| residual_add | 256 | cpu-seq | 256 filas | no hay (CPU gana en 256 filas) | 256 filas: 0.01063 / 0.008048 |
| residual_add | 1024 | cpu-seq | 64 filas | no hay (CPU gana en 2048 filas) | 2048 filas: 0.7319 / 0.1017 |
| sampling | — | cpu-seq | 4 filas | 4 filas | 2048 filas: 149.9 / 3.842 |

### Lo que dicen los números

**Los lineales ganan en la GPU desde una fila, incluso con PCIe.** Con una sola fila (el decode), el
lineal qkv de d_model 1 024 lee W, que ocupa 3 072 × 1 024 × 4 B = 12,6 MB, y hace muy pocas cuentas
por byte.
- cpu-mt tarda 2,03 ms, o sea 6,2 GB/s: el ancho de banda de memoria que consigue la VM.
- El GEMV por warp tarda 0,058 ms, o sea 216 GB/s, el 67 % de los 320 GB/s de la T4.

La GPU gana 35× porque tiene 50× más ancho de banda, no por cómputo. Con 2 048 filas, fc1 son
2 · 2 048 · 1 024 · 4 096 = 17,2 GFLOP:
- en la GPU, 21,3 ms (0,81 TFLOP/s, el 10 % del pico);
- en cpu-mt, 7,3 s (2,4 GFLOP/s), 340× más.

Con 2 048 filas, las copias PCIe de las activaciones agregan entre 33 % (qkv, fc1) y 68 % (proj)
y no cambian el resultado.

**Los kernels elemento a elemento ganan en la GPU solo si los datos ya están ahí.**
- El residual con 2 048 filas tarda 0,73 ms en la CPU y 0,10 ms el kernel. Pero copiar una
  matriz de 8,4 MB de ida y otra de vuelta cuesta 3,9 ms: 4,3 GB/s desde memoria paginable.
- Embedding y residual hacen una suma por cada 8 a 12 bytes movidos. Con PCIe, la GPU no gana en
  ningún tamaño.

En el motor no se copian, porque las activaciones viven en la GPU entre un kernel y el siguiente.
Por eso el motor GPU corre todo el bloque en la GPU, y no solo los kernels caros. El GELU es la
excepción: `erf` es cara en la CPU (60 ms con 2 048 filas), así que gana incluso con PCIe.

**La atención gana desde 16 filas.** Con una fila, la CPU tarda 0,003 ms y la GPU 0,025 ms. La
atención naive son 4 lanzamientos (escribir K y V, scores, softmax, suma por V), y con una fila el
tiempo es casi todo lanzamiento. Con 2 048 filas, la fusionada gana 92× (1 914 contra 20,8 ms).
Hay que tener en cuenta que esta es la atención de un prefill (n queries contra n claves): la del
decode contra un contexto largo se mide en §6.2.3.

**Layer norm: la versión naive pierde y la de warp gana desde 16 filas.**
- Con un hilo por fila, la naive con 1 fila de 1 024 tarda 0,20 ms (un hilo suma 1 024 números,
  dos veces) contra 0,003 ms de la CPU.
- Con un warp por fila baja a 0,022 ms, pero sigue siendo casi todo lanzamiento.

**El sampling gana desde 4 filas.** Con 1 fila empatan (0,049 contra 0,051 ms): un bloque ocupa 1
de las 40 SM. Con 2 048 filas, la GPU gana 39×.

**El encode BPE no gana en la GPU en ningún tamaño.** Tarda unos 54 ms fijos, aunque el texto sea
de 1 KB, y 302 ms con el corpus completo, contra 82 ms en la CPU.
- La GPU aplica los 768 merges en orden de rango **sobre todo el texto**: 768 pasadas, cada una con
  varios lanzamientos.
- La CPU (`Tokenizer::encode`) trabaja pre-token por pre-token y solo aplica los merges que
  aparecen en cada trozo.

No es la misma cantidad de trabajo: en la GPU, el costo crece con merges × texto. Esto concuerda
con el piso de 54 ms, que no depende del tamaño. Es el mismo algoritmo que el entrenamiento (que sí
necesita las 768 pasadas), y para el encode es la elección equivocada en la GPU. Queda como
limitación.

### Anomalía sin explicar: CPU-mt a veces no acelera

En los lineales, cpu-mt con 2 hilos acelera una mediana de 1,87× sobre cpu-seq. Pero en 6 de 60
casos da entre 0,94× y 1,25×, con un rango min–max muy ancho. Algunos ejemplos:
- `linear_fc1` con d_model 256 y 256 filas: 88 ms contra 83 ms;
- `linear_fc1` con d_model 1 024 y 64 filas: 319 ms (rango 252–348) contra 347 ms.

El código es el mismo en todos los tamaños. La hipótesis es que el segundo vCPU de la VM de Colab no
siempre está disponible (es compartido). Se revisa con el barrido de hilos del #34.

# Log de experimentos (§6.4 del enunciado)

Una entrada por experimento, **incluidos los que fallaron o no cambiaron nada**, numerada en el orden
en que se corrieron: `EXP-001.md`, `EXP-002.md`, ... Se copia `TEMPLATE.md`.

Cada paso de optimización GPU es un experimento: hipótesis, un cambio, medición con el resto fijo.
Cada experimento registra **todos sus intentos** (sección "Intentos" de la plantilla), con un tag de
git por intento que sea un kernel distinto, para que el camino de prueba y error se pueda seguir y
repetir. Lo que se rompe en el camino (resultados incorrectos, errores del sanitizer) va además al
journal.

| ID | Fecha | Parte | Pregunta | Resultado en una línea |
|---|---|---|---|---|
| [EXP-001](EXP-001.md) | 2026-12-14 | training | Línea base: configuración del enunciado, 3000 pasos | Sobreajuste: validación mínima 3,385 en el paso 750, final 6,206 (perplejidad 496) |
| [EXP-002](EXP-002.md) | 2026-12-14 | training | ¿Qué presupuesto de pasos minimiza la validación? | 1000 pasos: validación 3,337 (perplejidad 28,1), 17 veces mejor que EXP-001 |
| [EXP-003](EXP-003.md) | 2026-12-14 | training | ¿El weight decay baja la validación a 1000 pasos? | λ = 0,3 mejora un 0,46 % (real con prueba apareada, irrelevante); se mantiene λ = 0,1 |
| [EXP-004](EXP-004.md) | 2026-12-15 | server | ¿Cuánto cuestan las métricas con atómicos y con mutex? | Con el impresor real, 7 ns contra 16 ns por token: despreciable; se mantienen los atómicos |
| [EXP-005](EXP-005.md) | 2026-12-16 | engine, sampling, server, tokenizer | Línea base del scoreboard: gpu-naive y CPU contra PyTorch | PyTorch 57× adelante en S3; la GEMM naive no es coalescente (45 GFLOP/s) |
| [EXP-006](EXP-006.md) | 2026-12-16 | engine (GPU) | ¿Cuánto baja el prefill con una GEMM con tiles? | S3 2048 de 15,3 s a 2,2 s (7,0×); queda `gemm_tiles,tile=auto,min_rows=1` |
| [EXP-007](EXP-007.md) | 2026-12-16 | engine (GPU) | ¿Cuánto baja el decode con GEMV por warp y reducciones por warp? | S1 3,6×, S2 batch 16 3,9×, S7 3,2× contra el naive; queda el atajo `opt` |
| [EXP-008](EXP-008.md) | 2026-12-16 | engine (GPU) | ¿Qué ahorra fusionar la atención con softmax online? | S3 2048 a la mitad y S4 5,5×; solo en el prefill (v2), BR 16 y BC 32 |
| [EXP-009](EXP-009.md) | 2026-12-17 | server | ¿Cuánto sube el servidor si el top-p se hace en la GPU? | S7 1,67× (5 613 → 9 378 tokens/s) y batching con 64 slots 2,64×; queda como predeterminado con gpu |

# Comandos y datos

## Compilar y probar

```bash
git clone --recurse-submodules https://github.com/OjedaErwin123/Final_TinyLLM.git
cd Final_TinyLLM
./scripts/run_all_tests.sh                     # build sin GPU (emulador), TSan y tests de Python
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON && cmake --build build -j2   # en la T4
```

## Notebooks de Colab (`notebooks/`)

| Notebook | Qué hace |
|---|---|
| `00_verificar_cuda` | Comprueba nvcc, la T4 y los tests de CUDA del curso |
| `01_entrenar_modelo` | Corpus, tokenizer y entrenamiento (EXP-001 a EXP-003) |
| `02_exportar_escala` | Exporta las configuraciones de escala con `export.py` y registra sus hashes |
| `03_benchmarks` | El scoreboard de §6.3: mismas salidas en la sesión, nuestros backends y PyTorch |
| `04_experimento` | Un experimento de optimización: correctitud en la T4, sanitizer y medición |
| `05_mediciones` | Las mediciones de §6.2: kernel por kernel, barridos y barrido de hilos |
| `06_perfil` | nsys (1 request, batch de 16, S3, PyTorch) y ncu |
| `07_reproducir_todo` | Todo junto en una sesión: compilar, tests, mismas salidas, scoreboard, §6.2, perfil, tablas, figuras y `report.pdf` |

Todos guardan los resultados en la sesión, comprueban el espacio de Drive, copian a
`MyDrive/TinyLLM/results/<commit>/` y descargan un zip.

## Programas

```bash
# Generar texto
./build/apps/tinyllm_generate --weights export/trained/weights.bin --tokenizer data/tokenizer.txt \
    --prompt "En un lugar de la Mancha" --backend gpu --gpu-opts opt --top-p 0.9
# Servidor con N clientes concurrentes (la demo y las líneas de tiempo de nsys)
./build/apps/tinyllm_serve --weights export/trained/weights.bin --tokenizer data/tokenizer.txt \
    --corpus data/corpus.txt --clients 16 --max-new 64 --backend gpu --gpu-opts opt
# Benchmarks
./build/bench/bench_engine --models export --backends gpu,cpu-seq,cpu-mt --gpu-opts "none;opt" \
    --samplers cpu,gpu --csv engine.csv                       # S1–S3, S5–S7
./build/bench/bench_attention --variants "naive;warp;fused:16:32" --csv attention.csv   # S4
./build/bench/bench_kernels --csv kernels.csv                 # §6.2.1
./build/bench/bench_sweeps --models export --only prefill,decode,batching,tokenizer,concurrency,threads
python third_party/lia-221-2026/final_project/reference/bench_torch.py --trained ... --device cuda
# Tablas y figuras
python python/scoreboard.py --ours engine.csv attention.csv --torch-gpu torch_cuda.csv --out scoreboard.md
python python/crossover.py kernels.csv
python python/sweeps_table.py sweeps.csv
python python/roofline.py docs/report/data/s62_kernels.csv
python python/nsys_breakdown.py perfil.sqlite --range decode --within batch
python python/figures.py
./scripts/build_report.sh                                     # este informe
```

## Datos crudos

Cada CSV tiene una fila por medición con la mediana, el mínimo, el máximo, la cantidad de corridas y
de calentamientos, los hilos, la GPU, el driver, la versión de CUDA, la CPU y el commit.

| Archivo | Contenido |
|---|---|
| `docs/report/data/final/` | Corrida final del notebook 07 (`521551f`): scoreboard (`engine`, `attention`, `torch_*`), §6.2 (`kernels`, `sweeps`, `tokenizer_hf`, `metrics`, `lscpu.txt`), perfil (`breakdown.md`, `ncu_*.txt`, `timelines/`), roofline y reloj (`gpu.txt`). Las tablas y figuras del cuerpo salen de aquí |
| `docs/report/data/s63_*` | Scoreboard anterior (commit `5f2335a`) |
| `docs/report/data/s62_kernels.csv` | §6.2.1, kernel por kernel (`56012c0`) |
| `docs/report/data/s62_sweeps.csv` | §6.2.2–6.2.4 y 6.2.6 (`2be948f`) |
| `docs/report/data/s62_tokenizer*.csv` | §6.2.5, tokenizer y Hugging Face (`1e1ee21`) |
| `docs/report/data/s62_threads.csv`, `s62_threads_lscpu.txt` | Barrido de hilos (`df4c55f`) |
| `docs/report/data/s62_metrics*.csv` | Métricas con atómicos y mutex |
| `docs/report/data/perfil_141d376/` | Reparto de nsys y salidas de ncu |
| `docs/report/data/timelines/` | Ventanas de las líneas de tiempo de `141d376` |
| `docs/report/data/roofline.csv` | Roofline de `56012c0` |
| `docs/experiments/data/exp00N_*` | Cada intento de cada experimento |
| `*_gpu.txt` | Reloj, temperatura y potencia de la GPU antes y después de cada corrida |

Los pesos (`weights.bin`, `model.pt`) y las salidas de referencia están en Drive
(`MyDrive/TinyLLM/export/`), con sus hashes en `configs/models.json`; se regeneran con los
notebooks 01 y 02.

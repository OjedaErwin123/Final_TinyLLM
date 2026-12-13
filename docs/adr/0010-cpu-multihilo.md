# ADR-0010 — CPU-mt con un pool de hilos propio

- **Estado:** Aceptado (2026-12-12)

## Decisión

- **Pool de hilos propio** (primera mitad del curso): hilos fijos creados una vez, una cola de
  tareas protegida con mutex y variable de condición, y `parallelFor(rango, función)` que reparte
  bloques contiguos de filas y espera con un contador atómico más una variable de condición.
- **Sin OpenMP:** el enunciado prohíbe bibliotecas en las partes implementadas (§5) sin mencionar
  OpenMP. Usar el pool evita la duda y es lo que el curso enseña.
- **Barrido:** en Colab, de 1 a 2 hilos (2 vCPU, como Torch-CPU). Si se mide también en la laptop,
  se reporta como máquina aparte (§7).

## Por qué

- Crear hilos en cada operación costaría decenas de microsegundos por lanzamiento: más que una
  operación entera en el modelo chico.
- Repartir bloques contiguos de filas mantiene la localidad de caché y evita el *false sharing* en
  las salidas.

## Consecuencias

- El pool lo usa solo el hilo dueño del motor (el scheduler), igual que la GPU. No compite con los
  hilos clientes.

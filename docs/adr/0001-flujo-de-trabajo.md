# ADR-0001 — Flujo de trabajo y estructura del repositorio

- **Estado:** Aceptado (2026-12-12)

## Contexto

Proyecto individual con 7 días de plazo, entrega el 2026-12-19 y la meta de terminar antes para
estudiarlo. El informe debe contar la historia completa (experimentos, problemas y decisiones), así
que el historial de git es parte de la evidencia.

## Decisión

- **Rama principal `main`**, siempre en verde. Todo entra por PR; nada se empuja directo.
- **Un PR = un tema**, como mucho ~400 líneas sin contar tests. Lo revisa el autor.
- **Squash merge**: cada PR es un commit en `main`. El historial se lee como lista de PRs, y
  `git bisect` sobre `main` encuentra el PR culpable de una regresión.
- **Conventional Commits** en commits y títulos de PR (detalle en `CONTRIBUTING.md`).
- **Etiquetas en tres ejes:** `type:` (qué clase de cambio), `area:` (qué parte del sistema) y
  `backend:` (cpu-seq, cpu-mt, gpu-naive, gpu-opt); más `blocked` y `decision-needed`.
- **Milestones M0–M10**, uno por hito del plan; un tag `vX.Y-<hito>` al cerrar cada uno.
- **Estructura:**

```
src/<parte>/        código (tokenizer, engine, sampling, server, gpu, common)
apps/               ejecutables (cli, servidor de demo, benchmarks)
tests/<parte>/      GoogleTest
bench/              arnés de benchmarks y scripts de gráficas
python/             preprocesado y utilidades (corpus, comparación con PyTorch)
data/               corpus limpio (los .bin regenerables no se versionan)
docs/adr/           decisiones
docs/experiments/   log de experimentos (§6.4)
docs/journal.md     problemas y soluciones (§6.5)
docs/report/        fuente del informe (Markdown → PDF con pandoc)
notebooks/          notebook de Colab que reproduce todo
third_party/        submódulo del curso
```

## Alternativas

- *Merge commits:* conservan cada commit intermedio, pero ensucian `main` con commits de trabajo.
- *Empujar directo a `main`:* más rápido, pero pierde la revisión y el CI antes de integrar.

## Consecuencias

El ritmo depende de PRs chicos. Las tareas grandes (por ejemplo, el motor CPU completo) se parten por
operación: embedding, LayerNorm, convolución, atención, MLP, ensamblado.

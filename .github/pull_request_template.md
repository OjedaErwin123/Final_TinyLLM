## Qué hace

<!-- Un solo tema. Enlaza el issue con "Closes #N" (en inglés: GitHub no reconoce "Cierra"). -->

## Por qué

<!-- La pregunta o el problema. Si hay decisión de diseño, enlaza el ADR. -->

## Cómo se verificó

<!-- Tests nuevos, tolerancias y su justificación, prueba negativa, máquina usada. -->

## Checklist

- [ ] Compila sin CUDA
- [ ] `scripts/run_all_tests.sh` pasa
- [ ] Todo kernel GPU nuevo tiene gemelo CPU y test con tolerancia declarada
- [ ] Si cambia el rendimiento: `docs/experiments/EXP-NNN.md` y fila del scoreboard
- [ ] Si resolvió un problema: entrada en `docs/journal.md`
- [ ] ≤ ~400 líneas cambiadas sin contar tests

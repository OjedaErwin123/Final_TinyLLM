# Guion de la demo (3 minutos)

§8 pide una demo de 3 minutos en la que el servidor responda a prompts de varios clientes a la vez e
imprima las métricas en vivo. Se graba desde [`notebooks/08_demo.ipynb`](../../notebooks/08_demo.ipynb).

## Antes de grabar

1. Abrir el notebook 08 en Colab con una T4 y ejecutar las secciones 1 a 3 (entorno, integridad del
   modelo y compilación).
2. Tener a mano el prompt propio: **«En un lugar de la Mancha»**.
3. Empezar a grabar la pantalla y ejecutar la sección 4.

Los tiempos `t` de la tabla son el reloj que imprime el programa al principio de cada línea
(`[  45.0 s]`): empieza en 0 cuando termina el calentamiento. Las cifras salen de la pantalla, no de
este guion: cada corrida da números distintos.

## Guion

| Video | Pantalla | Qué decir |
|---|---|---|
| 0:00–0:15 | Cabecera y `calentamiento listo` | «TinyLLM es un motor de inferencia en C++ y CUDA, con un servidor concurrente. Ahora lo sirve el modelo entrenado, 256 × 6 con contexto 256, en una T4, con las optimizaciones de EXP-008 y el sampling en la GPU de EXP-009.» |
| 0:15–0:45 | Fase 1 (`t` de 0 a 30): 1 cliente | «Primero un solo cliente: manda un trozo del Quijote, espera la respuesta de 64 tokens y manda otro. El batch es 1: cada paso de decode lee todos los pesos para producir un solo token. Estos son los tokens por segundo y la latencia del primer token y de la respuesta completa.» Leer tok/s y la latencia total p50. |
| 0:45–1:15 | Fase 2 (`t` 30–60): 4 clientes | «Con cuatro clientes el scheduler los junta en el mismo paso de decode: el batch sube a 4 y los tokens por segundo crecen, porque los pesos se leen una vez por paso para todas las filas. La latencia casi no cambia.» Señalar la línea `▸ request …`: «Esto es lo que contesta el modelo.» |
| 1:15–1:45 | Fase 3 (`t` 60–90): 16 clientes. Hacia `t` = 75, escribir el prompt propio | «Dieciséis clientes. Mientras tanto, mando un prompt mío.» Escribir «En un lugar de la Mancha» y Enter. Cuando salga `<<< request …`: «Entró en el siguiente paso sin esperar a que terminen los otros dieciséis: la cola fue de tantos milisegundos. Es continuous batching: los requests entran y salen del batch en cada paso.» |
| 1:45–2:15 | Fase 4 (`t` 90–120): 64 clientes | «Sesenta y cuatro clientes. El batch llega a 64: es donde más tokens por segundo saca la GPU. Pero ahora cada paso es más largo, y la latencia del primer token y de la respuesta suben: el servidor cambia latencia por throughput.» |
| 2:15–3:00 | `=== resumen por fase ===` | «El resumen: con 64 clientes la GPU genera tantas veces más tokens por segundo que con uno, a cambio de tal latencia.» Leer la columna `tokens/s vs 1.ª fase` y la latencia total p50 de las fases 1 y 4. «Y cada respuesta es la misma que daría `generate` con ese ID de request, sin importar con quién compartió el batch, porque el token del paso k del request r se sortea con un número aleatorio que solo depende de la semilla, de r y de k. Está en los tests del servidor.» |

## Plan B

- **El cuadro de entrada no aparece o no responde:** poner `ASK = ["75:En un lugar de la Mancha"]`
  y ejecutar de nuevo la sección 4. Se manda el mismo prompt a los 75 s.
- **Colab no da GPU:** cambiar `--backend gpu` por `--backend cpu-mt` en la sección 4 y `PHASES` por
  `"1:30,2:30,4:30,8:30"`. En la prueba con 2 vCPU (pesos aleatorios con la forma del entrenado, 16
  tokens nuevos) dio 139, 148 y 129 tokens/s con 1, 4 y 8 clientes, con la latencia total p50 de 116
  a 1 009 ms: en la CPU el batch casi no sube los tokens/s, así que la demo muestra la concurrencia y
  el costo en latencia, no la ganancia del batching. Decirlo así.

## Preguntas probables

**¿Por qué los tokens/s suben con más clientes?**
En el decode, cada capa lineal multiplica una fila por cliente por la matriz de pesos. Con batch 1,
leer los pesos cuesta mucho más que las cuentas: el roofline del informe pone esos kernels contra el
techo de memoria. Con batch B los pesos se leen una vez por paso para las B filas, así que la
intensidad aritmética crece con B y cada paso cuesta poco más que con batch 1.

**¿Por qué sube la latencia?**
Cada paso de decode procesa más filas y la atención lee el KV cache de todos los requests del batch,
así que cada paso tarda más. Cada respuesta necesita 64 pasos, y además los prefill de los requests
nuevos se intercalan entre pasos de decode.

**¿Cómo se evita que dos hilos usen el motor a la vez?**
El servidor es un Active Object: los clientes solo tocan la cola (mutex + variable de condición) y su
`future`. Un único hilo scheduler es dueño del motor, que no es thread-safe: admite requests mientras
haya slots libres, hace el prefill y un paso de decode para todo el batch, y completa el `promise` de
los que terminan.

**¿Cómo se leen las métricas sin frenar al scheduler?**
Son contadores atómicos independientes: el scheduler los incrementa y el impresor los lee sin
lock. La línea no es una foto atómica del conjunto, pero para mostrar tasas no hace falta. El
impresor espera con `wait_for` sobre una variable de condición, así que al terminar se despierta
enseguida en vez de dormir el período completo. Las latencias sí pasan por un mutex
(`LatencyWindow`), pero una vez por respuesta, lejos del camino del motor.

**¿El prompt propio se cuela antes que los demás?**
No: va a la misma cola FIFO. Entra rápido porque el motor tiene un slot más que la fase más grande,
y el scheduler admite requests nuevos en cada iteración (continuous batching), no al final de un
batch fijo.

**¿Qué pasa si escribo un prompt demasiado largo?**
`submit` lo valida en el hilo del cliente y lanza `std::invalid_argument` si no entra en el contexto
de 256 tokens. La demo imprime el error y sigue.

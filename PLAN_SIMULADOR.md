# Plan: IA que descubre estrategias (simulador)

Objetivo: aprender sobre IA y ver si encuentra jugadas que a una persona no se le ocurren.
Se hace al lado del bot que mira la pantalla, sin borrarlo.

## Ideas clave

- **Simulador**: juega sin pantalla, miles de veces más rápido que en vivo.
- **Libertad**: la IA decide qué comprar, cuándo ascender y cuándo volver a por el jefe.
- **Premio al resultado**: solo por batir el récord de zona dentro de un tiempo de juego fijo.
- **Curiosidad** (RND): premio pequeño por llegar a situaciones nuevas.
- **Paciencia**: `gamma` alto (0,999 o más).

## Pasos

| Paso | Estado | Modelo y esfuerzo |
|---|---|---|
| 1. Motor del simulador y entorno (`src/simulator/`) | Hecho | - |
| 1b. Números reales en `datos.py` (Cid y de Treebeast a Frostleaf) | Hecho con la wiki del 2026-12-12 | - |
| 2. Jugador de reglas fijas para comparar (`reglas.py`) | Hecho | Sonnet, `medium` |
| 3. Entrenar con `MaskablePPO` (`pip install sb3-contrib`) y guardar un diario de partidas (`entrenar.py`, `diario.py`) | Hecho | Sonnet, `medium` |
| 4. Añadir curiosidad y comparar con y sin ella, con varios agentes | Código hecho; experimento `exp1` en marcha | Opus, `high` |
| 5. Comprobar las ideas en el juego real | Pendiente | Opus, `high` |

## Resultados

| Tiempo de juego | Al azar | Reglas (`reglas.py`) | IA (`MaskablePPO`) |
|---|---|---|---|
| 2 horas | zona 45 | zona 60 | zona 60 (5 millones de decisiones; se estanca ahí desde 1,3 millones) |
| 24 horas | zona 70 | zona 155 (4 ascensiones, 43 almas) | media 136, mejor 140, sin ascender (20 millones de decisiones) |

Lo que pasó en la prueba de 24 h (`logs/simulador/ia_24h/`, `--gamma 0.9995`, 2026-12-12): la IA se estanca hacia la
zona 140. Durante el entrenamiento probó a ascender (988 de 2404 partidas, mejor zona 145), pero acabó jugando sin
ascender: ascender no paga nada hasta mucho después. Es el punto de partida del paso 4 (curiosidad). Otras ideas:
entrenar varias semillas y empezar algunas partidas ya con almas.

## Paso 4: curiosidad y varios agentes

Lo que se vio antes de empezar: la IA no solo no asciende, también juega más lento que las reglas (zona 125 a las
11:43 h; las reglas, a las 6:45 h). Y ya probó a ascender 988 veces. Así que la curiosidad sola puede no bastar.

Código nuevo:
- `curiosidad.py` (RND): una red fija al azar y otra que intenta imitarla; donde falla, la situación es nueva y
  hay premio. Solo cuenta la novedad por encima de la media (si no, compensa dar vueltas con acciones gratis) y no
  mira el tiempo que queda. `entrenar.py --curiosidad 0.02`. Con 0,03 el premio extra era casi tanto como el del juego.
- `entrenar.py --almas-inicio 60`: la mitad de las partidas empiezan con 1 a 60 almas, para que vea qué dan.
  Las notas solo cuentan las partidas que empiezan sin almas.
- `experimento.py`: entrena varias variantes con varias semillas (cada semilla, un agente) y escribe `resumen.md`.
  Si se para, al volver a lanzarlo salta los agentes terminados (los que quedaron a medias hay que borrarlos).
- El progreso ahora muestra también las ascensiones de media.

Experimento `exp1` (2026-12-12): `py -3.13 -m src.simulator.experimento --nombre exp1 --a-la-vez 3`
(24 h de juego, 20 millones de decisiones, gamma 0,9995, 8 partidas a la vez; base, curiosidad y almas; 2 semillas).
Resultado en `logs/simulador/exp1/resumen.md`. Pendiente: leerlo y apuntarlo aquí.

Si nada aprende a ascender, siguientes ideas: una acción "luchar 5 minutos" (menos decisiones por partida, el
premio queda más cerca), gamma 0,9999, o premiar al final de la partida en vez de por cada récord.

## Dudas por comprobar en el juego

- **Oro a partir de la zona 75**: el extra (x1,025 por zona, hasta x3) solo cuadra con la wiki; no está medido.
- **Clic**: se supone que Cid da 1 de daño de clic por nivel y que el bot hace 5 clics por segundo.
- **Monstruos**: se supone un máximo de 10 por segundo.

## Medido en el juego (2026-12-12, zona 31, avance apagado, versión 1.0e12)

| Dato | Juego | Simulador | |
|---|---|---|---|
| Vida del monstruo | 5,128K | 5,128K | Correcto |
| Daño de Sir George nivel 1 con 42 almas | 2,395M | 2,395M | Correcto |
| Precios de Broyle, George (nivel 2) y King Midas | 50.000M, 481B, 4.000B | igual | Correcto |
| Oro por monstruo, sin Midas | 886K | 886K | Correcto (tras corregirlo) |

Cada cartel "+X oro" es **una moneda**, y cada monstruo suelta 3, 4 o 5 (177K x5 = 221K x4 = 295K x3).

La partida del usuario tiene cosas que el simulador no: ancients (daño de clic, DPS inactivo), relics y
mercenarios. No afectan al oro; sí al daño de esa partida (x2,25 de DPS inactivo, x1,6 de clic). El simulador
empieza de cero, sin ellas.

Se mide con fotos de la ventana del juego (`PrintWindow`), sin ratón ni teclado.

## Lo que el simulador aún no tiene

Habilidades, ancients, gilds (+50 % por héroe cada 10 zonas desde la 100), relics, transcendencia y héroes
después de Frostleaf.

Las páginas de la wiki están en `scratch/wiki/` (no se suben a git). La wiki bloquea la lectura automática
(error 402): si hacen falta más páginas, hay que descargarlas a mano.

## Cuidado

Si el simulador tiene un fallo, la IA lo aprovechará. Ninguna "estrategia nueva" vale hasta probarla en el juego.

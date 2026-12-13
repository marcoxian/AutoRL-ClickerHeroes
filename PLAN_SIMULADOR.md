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
| 4. Añadir curiosidad y comparar con y sin ella, con varios agentes | Hecho (`exp1`); ninguna variante supera a las reglas; diarios leídos | Opus, `high` |
| 4b. Darle el dato "daño por moneda" y una acción "luchar 5 minutos"; repetir la variante base | Hecho (`exp2`): media 147,5, sin ascender; diarios leídos | - |
| 5. Comprobar las ideas en el juego real | Pendiente | Opus, `high` |

## Resultados

| Tiempo de juego | Al azar | Reglas (`reglas.py`) | IA (`MaskablePPO`) |
|---|---|---|---|
| 2 horas | zona 45 | zona 60 | zona 60 (5 millones de decisiones; se estanca ahí desde 1,3 millones) |
| 24 horas | zona 70 | zona 155 (4 ascensiones, 43 almas); sin ascender, zona 145 | media 136, mejor 140, sin ascender (20 millones de decisiones); con el paso 4b (`exp2`), media 147,5, mejor 150, sin ascender |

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
Resultado (terminó el 2026-12-12 hacia las 18:00; copia de `logs/simulador/exp1/resumen.md`):

| Variante | Récord medio | Mejor | Ascensiones de media | Agente 0 / agente 1 |
|---|---|---|---|---|
| base | 124 | 145 | 0,2 | 107 / 141 |
| curiosidad | 127 | 140 | 2,5 | 136 / 118 |
| almas | 134 | 145 | 0,0 | 141 / 127 |
| reglas fijas | 155 | | 4 | |

- Ninguna variante llega a las reglas.
- La diferencia entre dos agentes de la misma variante (hasta 34 zonas) es mayor que la diferencia entre
  variantes: con 2 semillas no se puede decir cuál es mejor.
- La curiosidad hace que ascienda más, pero no que llegue más lejos.
Lo que dicen los diarios (`diario_ia.txt` de cada agente, leídos el 2026-12-12):

| Hora a la que llega a la zona | 100 | 125 | Ascensiones (hora, zona, almas ganadas) |
|---|---|---|---|
| Reglas | 5:51 | 6:45 | 8:00 (z140, +9), 13:06 (z145, +10), 18:13 (z155, +12), 22:05 (z155, +12) |
| curiosidad_s0 | 7:36 | 9:26 | 11:03 (z140, +8), 18:14 (z125, +7), 23:04 (z125, +6) |
| curiosidad_s1 | | | 11:46 (z120, +5), 19:29 (z115, +5) |
| base_s1 | 9:40 | 13:36 | ninguna |
| almas_s0 | 9:31 | | ninguna |

- **Juega más lento que las reglas**: llega a la zona 100 entre 2 y 4 horas más tarde. Esto pesa más que no
  ascender. Las reglas eligen la compra que más daño da por moneda; la IA no ve ese dato (solo niveles y precios)
  y reparte niveles entre todos los héroes (Cid casi a 1000 en varios agentes).
- **La curiosidad asciende, pero no por estrategia**: tras ascender, la segunda vuelta llega menos lejos que la
  primera (125 contra 140), y asciende otra vez a las 23:04, cuando ya no puede cobrar nada. Asciende por ver
  situaciones nuevas, no porque le compense. Su récord sale siempre de la primera vuelta.
- **En 24 h ascender paga poco y tarde**: a las reglas les da solo 15 zonas más (de 140 a 155), y el premio llega
  horas después, solo cuando la vuelta nueva supera el récord viejo.
- **Las curvas de entrenamiento están planas** desde unos 12 millones de decisiones: más pasos no arreglan esto.

### Siguiente (propuesta)

1. Darle a la IA el dato que usan las reglas: cuánto daño extra da cada héroe por cada moneda. Y una acción
   "luchar 5 minutos": menos decisiones por partida, así el premio de ascender queda más cerca.
   Probar solo la variante base con 2 semillas y comparar con `exp1`.
2. Si ya juega tan rápido como las reglas y sigue sin ascender: alargar la partida (48 o 72 h, donde ascender
   paga mucho más) o gamma 0,9999.

## Paso 4b: daño por moneda y luchar 5 minutos

- La IA ve, por cada compra, cuánto daño da por moneda (de 0 a 1; 1 = la mejor). Es el mismo cálculo que usan
  las reglas (`Juego.ganancia_compra`). Es una pista grande para comprar; el ascender lo sigue decidiendo sola.
- Acción nueva: "luchar 5 minutos".
- Los modelos anteriores (`ia_24h`, `exp1`) no sirven con este entorno: cambiaron las acciones y lo que ve.
- `exp2` (2026-12-12, de 20:28 a 22:27): `py -3.13 -m src.simulator.experimento --nombre exp2 --variantes base --semillas 2
  --a-la-vez 2`. Mismos ajustes que `exp1`. Tardó 2 horas.

### Resultado de `exp2` (leído el 2026-12-12)

| | Récord medio | Mejor | Ascensiones | Zona 100 | Zona 140 (primera vez) | Zona 150 |
|---|---|---|---|---|---|---|
| `exp1` base | 124 | 145 | 0,2 | 9:40 | hacia las 19:00 | no llega |
| `exp2` base_s0 | 149 | 150 | 0 | 7:45 | 10:15 | 22:04 |
| `exp2` base_s1 | 146 | 150 | 0 | 7:00 | 9:15 | 22:07 |
| Reglas | 155 | | 4 | 5:51 | 6:59 | 16:11 |
| Reglas sin ascender | 145 | | 0 | 5:51 | 6:59 | no llega |

Medias de 5 partidas al final del entrenamiento. Las reglas sin ascender se probaron aparte
(`JugadorDeReglas(atasco_minutos=1e9)`).

- **Gran mejora**: +23 zonas de media sobre `exp1`, y los dos agentes casi iguales (149 y 146; en `exp1`, 107 y
  141). Ya llega a 140 en los primeros 2 millones de decisiones; desde unos 10 millones está plano, hacia 149.
- **Sin ascender, la IA ya juega mejor que las reglas**: 150 contra 145. Las reglas se atascan desde las 13:24 y
  no compran nada en 10 horas, aunque les sobra oro: siempre ahorran para "Treebeast +100", que cuesta el doble
  de lo que tienen, y no compran mientras tanto. La IA sí sube a Treebeast e Ivan por encima del nivel 1000 a
  pasitos de +10. Es un fallo de las reglas, no un truco genial, pero la IA lo esquiva sola.
- **Sigue siendo más lenta al principio**: llega a la zona 100 entre 1 y 2 horas después que las reglas (antes,
  4 horas). Casi siempre elige "luchar 5 minutos" (251 veces contra 15 de "30 s" en base_s1), así que compra
  menos a menudo que las reglas, que compran cada 30 segundos.
- **El muro de la zona 140**: las dos IA se quedan unas 12 horas en la zona 139 con el avance apagado. Hasta
  la 140 la vida de los monstruos crece mucho más deprisa que después (`ZONA_CAMBIO = 140`). Las reglas
  chocan con el mismo muro y por eso ascienden a las 8:00.
- **Empuja tarde**: con una prueba (copiar la partida cada media hora y encender el avance) se ve que la IA podía
  llegar a 145 de 3 a 4 horas antes de hacerlo, y a 150 hacia media hora o 3 horas antes. Como el premio es el
  mismo llegue cuando llegue, y "luchar 5 minutos" hace que haya pocas decisiones, esperar casi no le cuesta
  nada. Una vez, al final del entrenamiento, se quedó en 145 aunque podía llegar a 150.
- **No asciende nunca**: en 24 horas ascender da solo 5 zonas más que lo que ya hace la IA (155 contra 150), y
  ese premio llega a las 16-17 h. No compensa aprenderlo.

### Siguiente (propuesta)

1. Arreglar las reglas: que no se queden ahorrando para siempre (si en X minutos no han podido comprar lo que
   esperan, que compren lo mejor que puedan pagar). Así la comparación es justa; las reglas con ascensión
   probablemente pasen de 155. (Sonnet, `medium`.)
2. Partida más larga (48 o 72 horas): ahí ascender sí paga mucho más que quedarse en el muro. Probar la
   variante base con 2 semillas. (Sonnet, `medium` para lanzarlo; Opus, `high` para leer el resultado.)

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

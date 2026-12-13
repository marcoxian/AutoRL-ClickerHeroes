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
| 4c. Arreglar las reglas y probar partidas de 72 h (`exp3`) | Hecho: 161, sin ascender; diarios leídos | - |
| 4d. Ayudar a que aprenda a ascender (`exp4`) | Pendiente | Opus, `medium` para programar; Sonnet, `medium` para lanzar |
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

## Reglas arregladas y `exp3` (2026-12-13)

Arreglo: si las reglas pasan 30 minutos de juego sin pagar la compra que querían, compran lo mejor que puedan
pagar (`paciencia_minutos`). Récord del jugador de reglas, antes y después:

| Horas de juego | Ascendiendo, antes | Ascendiendo, ahora | Sin ascender, antes | Sin ascender, ahora |
|---|---|---|---|---|
| 2 | 60 | 60 | 60 | 60 |
| 24 | 155 | 155 | 145 | 145 |
| 48 | 160 | 190 | 160 | 155 |
| 72 | 200 | 215 | 160 | 160 |

- En 24 horas no cambia nada: lo comparado en `exp1` y `exp2` sigue valiendo. Sin ascender, la IA de `exp2`
  (150) sigue ganando a las reglas (145).
- En 72 horas ascender da 55 zonas más (215 contra 160): ahí sí compensa aprenderlo.
- Otros tiempos de paciencia (1 a 60 minutos) dan resultados parecidos (205 a 220 en 72 h). Con 1 o 5 minutos
  se pasa del límite de 50.000 decisiones por partida.

`exp3` (lanzado el 2026-12-13 a las 08:35, unas 4 horas): `py -3.13 -m src.simulator.experimento --nombre exp3
--variantes base --semillas 2 --a-la-vez 2 --horas 72 --pasos 40000000`. Termina cuando exista
`logs/simulador/exp3/resumen.md`. **Pendiente: leer el resultado y los diarios** (Opus, `high`): ¿asciende?,
¿cuándo?, ¿supera a las reglas (215)?

Terminó el 2026-12-13 a las 13:34: récord medio 161 (agentes: 161 y 161), mejor 165, 0 ascensiones;
reglas 215.

### Resultado de `exp3` (leído el 2026-12-13)

| Hora a la que llega a la zona | 100 | 125 | 150 | 175 | 200 | Final |
|---|---|---|---|---|---|---|
| base_s0 | 9:41 | 12:06 | 39:42 | | | 165, sin ascender |
| base_s1 | 9:55 | 12:05 | 24:48 | | | 165, sin ascender |
| Reglas | 5:51 | 6:45 | 16:11 | 38:21 | 57:35 | 215, 11 ascensiones, 196 almas |

- **Sin ascender, la IA juega bien**: 165 contra 160 de las reglas sin ascender. Toda la diferencia (50 zonas)
  es no ascender.
- **El muro**: desde la zona 125 (12 h) la IA avanza unas 5 zonas cada 12 horas, subiendo +1 a todos los héroes
  (todos acaban cerca del nivel 1000). Las reglas, en cambio, ascienden cada 3 a 12 horas: cada vuelta pasa la
  zona 140 más deprisa y gana más almas (9 almas la primera, 37 la última).
- **Aprendió a ascender y lo olvidó** (`partidas.csv`, solo partidas sin almas al empezar):

  | base_s0, decisiones | Partidas que ascienden | Récord si asciende | Récord si no |
  |---|---|---|---|
  | 0 a 5 millones | 35 % | 152 | 154 |
  | 5 a 9 millones | 62 % | 152 | 156 |
  | 14 a 18 millones | 13 % | 168 | 162 |
  | 18 a 22 millones | 1,5 % | 178 | 168 |
  | 36 a 40 millones | 3 % | 165 | 162 |

  Al principio ascendía mucho y mal (al azar, perdía zonas), así que aprendió "no ascender". Cuando sus
  ascensiones ya eran buenas (de 5 a 10 zonas más; su mejor partida, 195 con 2 ascensiones, a los 17 millones),
  ya casi no las probaba y no lo volvió a aprender. En base_s1 ascender nunca dio más de 2 zonas extra.
- **Por qué cuesta**: una sola ascensión da poco (5 a 10 zonas); lo que da 55 zonas es ascender muchas veces
  seguidas, y eso hay que descubrirlo de golpe. Además el premio llega tarde: tras ascender no hay premio hasta
  superar el récord viejo, de 5 a 10 horas de juego después (100 o más decisiones). Con `gae_lambda` 0,98 la IA
  solo "une" una acción con lo que pasa unas 50 decisiones después; para más lejos depende de que su estimación del
  valor de cada situación sea buena, y con premios tan raros no lo es.
- **El entrenamiento empeora al final**: en base_s0 el récord medio baja de 166 a 161 en los últimos 2 millones.
  Guardar copias del modelo durante el entrenamiento y quedarse con la mejor.

### Siguiente (propuesta, `exp4`)

Comparar con 2 semillas, 72 h, contra `exp3` base:
1. **Premio con potencial por almas**: dar un premio al subir las almas guardadas, y quitarlo igual si se pierden
   (premio = `gamma` × valor después − valor antes, valor = c × log(1 + almas)). Es una técnica conocida (Ng, 1999):
   da una pista inmediata al ascender, pero en teoría no cambia cuál es la mejor estrategia, así que la IA no puede
   explotarla. (Opus, `medium` para programarla.)
2. **`gae_lambda` 0,995**: para que la IA una la ascensión con el premio que llega horas después. (Sonnet,
   `medium`; es un número.)
3. Guardar el modelo cada pocos millones de decisiones y evaluar el mejor, no solo el último.

## Paso 4d: potencial por almas, `gae_lambda` y copias (2026-12-13)

Programado:
- `entorno.py`, opción `premio_almas` (c): premio extra = `gamma` × c × log(1 + almas después) − c × log(1 + almas
  antes); al acabar la partida el valor es 0. Sumado en toda la partida solo resta el valor del principio, así que
  no cambia la mejor estrategia. Con c = 2 la primera ascensión de las reglas (9 almas) da +4,6, como unas 5 zonas;
  todas sus almas (196) valen 10,6. Mientras tiene almas pierde un poco en cada decisión ((1 − `gamma`) × valor):
  es parte de la técnica. El `gamma` del entorno debe ser el de la IA (lo pasa `entrenar.py`).
- `entrenar.py`: `--premio-almas`, `--gae-lambda` (y `--gamma`) se guardan en `config.json` y se respetan al
  `--seguir`. Copia del modelo cada `--copias-cada` decisiones (4 millones por defecto) en `copias/`; al final se
  juegan las mismas 5 partidas con cada copia (`copias.csv`, y `copias` en `resultado.json`).
- `experimento.py`: variantes `potencial` (c = 2), `lambda` (0,995) y `pot_lambda` (las dos). El resumen añade la
  mejor copia de cada agente (elegida con las mismas partidas con que se mide: sale algo optimista).

`exp4` (lanzado el 2026-12-13): `py -3.13 -m src.simulator.experimento --nombre exp4 --variantes potencial lambda
--semillas 2 --a-la-vez 4 --horas 72 --pasos 40000000`. Se compara con `exp3` base (161 de media, mejor 165; reglas
215). Termina cuando exista `logs/simulador/exp4/resumen.md`. **Pendiente: leer el resultado** (Opus, `high`):
¿asciende más y mejor que base?, ¿la mejor copia es mucho mejor que la última?, ¿probar `pot_lambda` después?

Terminó (con dos cortes de luz; se retomó con `seguir.py`, potencial_s0 desde los 32 millones). Desde entonces
`entrenar.py` guarda el modelo en un archivo aparte y luego le cambia el nombre, para que un corte no lo deje roto.

### Resultado de `exp4` (leído el 2026-12-14)

| Variante | Récord medio | Agentes | Mejor copia de cada agente | Ascensiones al final |
|---|---|---|---|---|
| `exp3` base | 161 | 161, 161 | | 0 |
| lambda | 166,5 | 165, 168 | 165, 168 | 0 |
| potencial | 158 | 163, 153 | 167, 167 | 0 |
| Reglas | 215 | | | 11 |

- **Nada cambia de verdad.** El récord va de 5 en 5 (cada jefe), y las copias de un mismo agente saltan entre
  155 y 168 sin tendencia desde los 4 millones. 5 zonas de diferencia es ruido.
- **Mismo patrón que `exp3`** (`partidas.csv`): al principio asciende en el 26 a 41 % de las partidas, casi
  siempre una sola vez y con unas 13 almas; cuando asciende gana de 0 a 9 zonas; poco a poco deja de probarlo
  (menos del 4 % al final). Nunca encadena ascensiones: sus mejores partidas (185-190) ascienden 1 vez.
- **El potencial le hace probar más, pero mal**: potencial_s0 llegó a ascender en el 73 % de las partidas (de 12 a
  16 millones), con 2,8 ascensiones de media y récord 145. Luego lo dejó.
- **La mejor copia no es mucho mejor que la última** (salvo potencial_s1: 167 contra 154, pero elegida con las
  mismas partidas con que se mide). Las copias sirven para no perder un buen momento, no arreglan nada.

**Dos pruebas nuevas que explican el muro** (scripts de un solo uso, no están en el proyecto):

1. *La IA juega y asciende con la regla de las reglas* (atascada 1 hora y al menos un 20 % más de almas), con el
   modelo final de lambda_s1, 5 partidas: **161**, peor que la IA sola (**168**). Asciende 8 veces, pero cada vuelta
   le cuesta de 7 a 10 horas (a las reglas, de 3 a 5) y solo gana unas 10 almas por vuelta (78 en total; las
   reglas, 196). **Con su forma de jugar, no ascender es lo correcto.**
2. *Las reglas luchando 5 minutos en vez de 30 segundos*: bajan de **215 a 195**, y sus horarios pasan a ser los
   de la IA (zona 100 a las 7:45 y 125 a las 9:30; la IA, 9:10 y 11:05; las reglas normales, 5:51 y 6:45).
   **La IA es lenta sobre todo porque casi siempre lucha 5 minutos.**

Por qué lucha 5 minutos: el descuento (`gamma`) es por decisión. Luchar 5 minutos cuesta el mismo descuento que
luchar 30 segundos, pero avanza 10 veces más tiempo: el tiempo le sale "barato" con acciones largas. Y sin ascender,
ir deprisa no da nada: el premio por zona es el mismo llegue cuando llegue. Así que la IA está en un **óptimo
local**: lenta y sin ascender (168) contra rápida y ascendiendo muchas veces (215). Para pasar de uno a otro tiene
que cambiar las dos cosas a la vez; cambiando solo una, empeora. Ningún premio sobre las almas arregla esto.

### Siguiente (propuesta, `exp5`)

Comparar con 2 semillas, 72 h, 40 millones, contra `exp3` base y `exp4` (161-166):

1. **Descuento por tiempo de juego** (variante `tiempo`): que cada decisión descuente según los segundos de juego
   que pasan (`gamma` elevado a los segundos), no igual para todas. Es la forma correcta cuando las acciones duran
   distinto (se llama "semi-MDP"). Así luchar 5 minutos cuesta 10 veces más que 30 segundos, y llegar antes vale
   más. Elegir la vida media para que se parezca al descuento de ahora (unas 30 horas de juego) y contar al menos
   1 segundo por decisión (si no, comprar y cambiar el avance no costarían nada y podría dar vueltas sin fin).
   Hay que cambiar el cálculo de ventajas de `MaskablePPO` (guardar el `gamma` de cada paso). (Opus, `medium`
   para programarlo; probarlo primero con pocos pasos.)
2. **Empezar partidas desde la mitad de una partida de las reglas** (variante `desde_reglas`): guardar fotos de la
   partida de las reglas cada media hora (con sus almas, ascensiones y horas gastadas) y empezar la mitad de las
   partidas desde una al azar. La IA no copia lo que hacen las reglas: solo ve situaciones a las que no llega
   sola (con muchas almas, después de varias ascensiones) y aprende a jugarlas y cuánto valen. Es una técnica
   conocida (Salimans y Chen, 2018, con una sola partida de ejemplo). Las notas solo cuentan las partidas que
   empiezan de cero. (Opus, `medium`.)
3. Si ninguna de las dos basta, probarlas juntas; y después, como idea aparte, empezar copiando a las reglas
   (aprendizaje por imitación) y mejorar desde ahí con refuerzo.

Antes de lanzar `exp5`: comprobar el descuento por tiempo con las reglas de la prueba 2 (que lucha 5 minutos
cueste más que 30 s) y con un entrenamiento corto de 1 a 2 millones de decisiones. (Sonnet, `medium`.)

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

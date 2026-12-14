# Revisión a fondo del proyecto (14-nov-2026)

Revisión sin cambios en el código. Archivos mirados: `train_clicker_heroes_autorl.py`,
`src/environments/clicker_heroes_env.py`, `src/utils/input_controller.py`, `src/utils/smart_vision.py`,
`src/utils/reward_extractor.py` (y de apoyo `safety.py`, `screen_capture.py`, `window_finder.py`).

Cómo se comprobó:

- **Leído**: sale de leer el código.
- **Simulado**: ejecuté el entorno en modo mock con un script temporal fuera del proyecto.
- **Logs**: conté eventos en `logs/clicker_heroes_events.jsonl` (261.800 eventos, 23-ago a 2-oct). Ojo: parte de
  esos logs son de versiones antiguas del código.
- **Sin probar**: no pude comprobarlo sin el juego abierto.

## 1. Los cuatro puntos que ya conocías

| Punto | Resultado | Detalle |
|---|---|---|
| Ruta personal fija, `clicker_heroes_env.py:411-415` | **Confirmado**, riesgo bajo | Solo escribe si la carpeta existe, así que no rompe nada. Pero el repositorio es público y enseña tu usuario de Windows. Ver B1. |
| Salida anticipada de `step`, línea 251 | **Confirmado**, riesgo alto junto con A4 | No suma el paso, no actualiza la telemetría y paga +500 sin comprobar nada. Ver A4 y M7. |
| FAILSAFE desactivado, `input_controller.py:81` | **Confirmado**, y es peor de lo que parece | Además la esquina de seguridad también está apagada (`safety.py:108`) y `click()` se traga los errores. Ver A2. |
| Puntuación de Optuna con escalas distintas, líneas 186 y 440 | **Confirmado**, riesgo medio | La poda en sí compara intermedios con intermedios, pero la puntuación final mide otra cosa. Ver M1. |

## 2. Lista ordenada por riesgo

### Riesgo alto

**A1. En vivo, teclas y clics van a la ventana que esté delante.** *(Leído)*
[input_controller.py:119-123](src/utils/input_controller.py#L119-L123), [282](src/utils/input_controller.py#L282),
[295-296](src/utils/input_controller.py#L295-L296), [326](src/utils/input_controller.py#L326),
[232-236](src/utils/input_controller.py#L232-L236); la zona de pantalla se calcula una sola vez en
[screen_capture.py:43](src/utils/screen_capture.py#L43).
Nadie comprueba que Clicker Heroes sea la ventana activa. Si otra ventana pasa delante, o mueves el juego, el
programa escribe `a`, `q`, `1`-`9` y hace clics en lo que haya debajo. En modo `tune` además pega con Ctrl+V.
Arreglo: comprobar la ventana activa antes de cada entrada y pausar si no es el juego.

**A2. No queda ninguna parada de emergencia con el ratón.** *(Leído)*
[input_controller.py:81](src/utils/input_controller.py#L81), [safety.py:108](src/utils/safety.py#L108),
[input_controller.py:132-135](src/utils/input_controller.py#L132-L135).
FAILSAFE se apaga, la esquina de seguridad se crea con `check_corner=False`, y solo queda la tecla ESC.
Aunque se vuelva a encender FAILSAFE, `click()` y `scroll()` capturan cualquier `Exception`, la imprimen y siguen.
Arreglo: quitar la línea 81 y convertir ese error en parada de emergencia (`request_stop()`).

**A3. El detector de popups hace miles de clics que casi seguro son falsos.** *(Logs)*
[smart_vision.py:438-507](src/utils/smart_vision.py#L438-L507), [clicker_heroes_env.py:204-212](src/environments/clicker_heroes_env.py#L204-L212).
Busca cualquier mancha roja o naranja, más o menos cuadrada y con algo blanco, en casi toda la pantalla.
En los logs: 2.774 "popups" el 2-oct (17 % de los eventos del día) y 5.942 el 19-sep. Cada uno es un clic real
a ciegas más 0,5 s de espera. Puede pulsar el portal de ascensión, la tienda o cualquier botón de la derecha.
Arreglo: limitar la búsqueda a las posiciones reales de la X y guardar una captura de cada detección para revisar.

**A4. La ascensión forzada no comprueba que haya funcionado y paga +500.** *(Logs)*
[clicker_heroes_env.py:228-251](src/environments/clicker_heroes_env.py#L228-L251),
[input_controller.py:352-367](src/utils/input_controller.py#L352-L367).
Hace dos clics a ciegas, pone la zona a 1 y devuelve 500 puntos. Si la macro falla, el OCR vuelve a leer la zona
alta y lo paga otra vez como "nuevo récord". En los logs del 26-sep pasó 6 veces seguidas: "24 almas listas"
cada ~350 pasos y, 4-5 eventos después, récord en zona 174. Las dos últimas ascensiones (27-sep y 2-oct) sí
funcionaron, pero el código sigue sin verificar.
Además: premia quedarse atascado 300 pasos (500 es más que matar un jefe, 200), la ascensión no se puede deshacer
y depende de dos lecturas de OCR (zona ≥ 135 y almas ≥ 10). Tampoco reinicia `advance_locked`,
`upgrades_purchased_since_retreat`, `steps_in_current_zone` ni `zone_detection_history`.
Arreglo: tras la macro, leer la zona; solo si es ≤ 5 reiniciar el estado. Decidir si el premio debe existir.

**A5. `tune --live` sustituye tu partida por la de `base_save.txt` sin preguntar.** *(Leído)*
[train_clicker_heroes_autorl.py:352-371](train_clicker_heroes_autorl.py#L352-L371),
[input_controller.py:215-245](src/utils/input_controller.py#L215-L245).
En cada ensayo importa la partida base: se pierde el progreso actual y el portapapeles. La macro son cinco clics
a ciegas dentro del menú de ajustes, sin comprobar cada paso (el texto de ayuda de la función tiene otras
coordenadas que el código). Arreglo: pedir confirmación al arrancar y verificar que se abrió cada ventana.

**A6. `models/base_save.txt` está en un repositorio público con datos de cuenta.** *(Comprobado, sin mostrar valores)*
La partida descifrada tiene los campos `passwordHash` (relleno), `uniqueId` (relleno) y `account`.
Arreglo: decidir si se quita del repositorio y de su historial. Es decisión tuya.

**A7. En el reinicio se pulsa `a` a ciegas, y `a` es un conmutador.** *(Leído; comportamiento del juego sin probar)*
[clicker_heroes_env.py:181-186](src/environments/clicker_heroes_env.py#L181-L186),
[147](src/environments/clicker_heroes_env.py#L147), [271-277](src/environments/clicker_heroes_env.py#L271-L277),
[546-547](src/environments/clicker_heroes_env.py#L546-L547).
Cada 200 pasos se pulsa `a`. Si la progresión estaba encendida, se apaga. Como el reinicio pone
`needs_to_press_a = False`, la acción 4 queda bloqueada (-0,5) y la IA recibe -0,2 por paso sin poder evitarlo.
Si estaba apagada por perder contra un jefe, el reinicio la enciende y se salta el candado de las 5 mejoras.
Arreglo: pulsar `a` solo si `is_auto_progression_off()` dice que está apagada, y poner `needs_to_press_a = True`
siempre que se detecte apagada.

**A8. Cada muerte se cuenta dos o más veces.** *(Simulado)*
[reward_extractor.py:169-184](src/utils/reward_extractor.py#L169-L184).
La vida baja a casi cero (+5) y en el paso siguiente salta a llena (+5 otra vez). En la simulación, 2 muertes
reales dieron 4. El texto "Muerto" también paga en cada paso mientras se vea. Efecto: +10 o más por monstruo,
la fase de 10 muertes se da por completada con 5, y cualquier parpadeo de la barra (monedas naranjas encima)
paga +5. Diez muertes dan más que avanzar de zona (+20).
Arreglo: contar una muerte solo al reaparecer el monstruo, con un seguro para no repetir.

**A9. El conteo de habilidades de héroe es ruidoso y paga +10 por cada una.** *(Logs)*
[clicker_heroes_env.py:418-424](src/environments/clicker_heroes_env.py#L418-L424),
[smart_vision.py:109-153](src/utils/smart_vision.py#L109-L153).
Un clic compra una habilidad, pero 527 de 1.799 eventos dicen haber desbloqueado 2 o más, hasta 18 (+180 puntos).
El 27-sep seguía pasando (10 de 77). No se exige que haya habido clic: basta con que el conteo suba entre dos
capturas. La causa probable es el ancla de filas, que cambia entre botón azul y botón gris (y el gris toma el
primer contorno sin ordenar). Además cada "habilidad" cuenta para abrir el candado.
Arreglo rápido: exigir clic y pagar como máximo 1 por paso. Arreglo de fondo: ancla estable.

### Riesgo medio

**M1. Puntuación de Optuna.** *(Leído)*
[train_clicker_heroes_autorl.py:186](train_clicker_heroes_autorl.py#L186) usa zona×20 + media de los últimos 5
episodios; [440](train_clicker_heroes_autorl.py#L440) usa zona×100 + suma de todos. Más problemas:
la suma crece con el número de pasos; si no acabó ningún episodio se usa el número de pasos como recompensa
([431](train_clicker_heroes_autorl.py#L431)); se guarda como `mean_reward` algo que es una suma; en vivo la
zona viene de cómo estaba el juego, no del modelo; y un ensayo que asciende baja a zona 1 y puntúa peor.
Los ensayos podados guardan el valor intermedio, así que la tabla mezcla escalas.

**M2. En modo mock nunca se pasa de la zona 5.** *(Simulado)*
[reward_extractor.py:171-172](src/utils/reward_extractor.py#L171-L172), [211-215](src/utils/reward_extractor.py#L211-L215).
En zona de jefe se ignora el salto de vida y la vida simulada nunca baja de 0,05. Con una política perfecta,
6.000 pasos: zona 5, 40 muertes contadas de 856. Entrenar u optimizar sin `--live` no sirve.
Además, en [clicker_heroes_env.py:587](src/environments/clicker_heroes_env.py#L587) el premio se asigna después
de haber sumado la recompensa (no se cobra), y el avance en mock ocurre dentro de la rama de "acción bloqueada"
con -0,5 ([277-296](src/environments/clicker_heroes_env.py#L277-L296)).

**M3. `--resume` con valores por defecto falla.** *(Comprobado en los modelos guardados)*
[train_clicker_heroes_autorl.py:274-276](train_clicker_heroes_autorl.py#L274-L276), [526-528](train_clicker_heroes_autorl.py#L526-L528).
`clicker_heroes_latest.zip` tiene filtros=32, lr=0,00031, lote=32 (92.343 pasos). Los valores por defecto son
16 / 0,000593 / 128. Sin `--filters 32`, Stable-Baselines3 da error al cargar, antes del `try` y sin cerrar el
entorno. Con los filtros bien, cambia lr y lote sin avisar. El README, PROJECT_CONTEXT y el script dan tres
juegos de "óptimos" distintos. Arreglo: al reanudar, leer los valores del modelo guardado.

**M4. Un error estable del OCR puede fijar una zona falsa.** *(Leído)*
[clicker_heroes_env.py:449-456](src/environments/clicker_heroes_env.py#L449-L456), [485-487](src/environments/clicker_heroes_env.py#L485-L487).
El OCR sobre una imagen quieta se equivoca siempre igual, así que "4 lecturas de 6" no protege. Se acepta un
salto de hasta 200 zonas y se paga como récord. Después, las lecturas correctas (menores) se descartan si la zona
falsa no es múltiplo de 5: queda atascado. Si es múltiplo de 5 se toma por derrota de jefe, se activa el candado
y la IA pulsa `a`, apagando la progresión de verdad. Una zona falsa ≥ 135 puede disparar la ascensión.

**M5. El premio por récord depende de cuándo lee el OCR.** *(Leído y logs)*
[clicker_heroes_env.py:462](src/environments/clicker_heroes_env.py#L462) pone el contador de jefe a 0 justo
antes de usarlo en [467](src/environments/clicker_heroes_env.py#L467): esa condición nunca se cumple.
Si se avanzan varias zonas entre lecturas se paga un solo +20 (78 casos en los logs). Pasar de 4 a 6 da +200;
de 4 a 7 da +20. Arreglo: pagar por cada zona y cada jefe cruzado.

**M6. Mejoras de héroe: multiplicador sin tope y comprobación floja.** *(Leído y logs)*
[clicker_heroes_env.py:402](src/environments/clicker_heroes_env.py#L402): 1 + 1,5 × profundidad, sin límite
(máximo visto 14,5). [393](src/environments/clicker_heroes_env.py#L393): basta que cambien 5 valores de color en
una zona de 300×160 para dar la compra por buena; "clic ignorado" casi nunca salta (≈ 0,03 % desde el 25-ago).
[148](src/environments/clicker_heroes_env.py#L148): la profundidad vuelve a 0 en cada episodio aunque la lista
real siga abajo, y bajar vuelve a pagar +2. [345](src/environments/clicker_heroes_env.py#L345): un botón que
cambia de color puede contar como "la lista se movió".

**M7. Salida anticipada de `step` (línea 251), parte de contabilidad.** *(Leído y logs)*
[clicker_heroes_env.py:251](src/environments/clicker_heroes_env.py#L251). No aumenta `current_step`, no actualiza
`last_step_reward` ni `episode_total_reward` (en los logs esos pasos suman 2,7, el +500 no aparece) y devuelve
un `info` distinto al del resto de pasos.

**M8. OCR en cada paso y fallos silenciosos.** *(Leído)*
[reward_extractor.py:102-111](src/utils/reward_extractor.py#L102-L111) lee "Muerto" con OCR en todos los pasos;
[clicker_heroes_env.py:229](src/environments/clicker_heroes_env.py#L229) lee almas en cada paso una vez atascado.
Hay dos lectores EasyOCR en memoria. Todo va dentro de `except Exception: pass`
([smart_vision.py:356](src/utils/smart_vision.py#L356)): si EasyOCR falla o no está instalado, no hay zona ni
premio y nadie avisa. `easyocr` y `pyperclip` no están en `requirements.txt`.

**M9. "Pestaña incorrecta" salta cuando no hay oro.** *(Leído; 0 veces en los logs, sin probar en real)*
[smart_vision.py:509-548](src/utils/smart_vision.py#L509-L548), [clicker_heroes_env.py:216-223](src/environments/clicker_heroes_env.py#L216-L223).
Si ningún botón está azul o verde (botones grises por falta de oro, o tras ascender) da un clic y espera 0,3 s
en cada paso.

**M10. Tras cualquier error se guarda encima de `latest`.** *(Leído)*
[train_clicker_heroes_autorl.py:328-332](train_clicker_heroes_autorl.py#L328-L332). Solo imprime el mensaje, sin
traza, y sobrescribe el último modelo bueno aunque el error venga de un modelo roto.

**M11. Umbrales en píxeles fijos.** *(Leído)*
Coordenadas relativas pero conteos absolutos (30, 90, 50, 800, 500, 5, 150), ajustados a 2560×1440:
[smart_vision.py:78](src/utils/smart_vision.py#L78), [290](src/utils/smart_vision.py#L290),
[436](src/utils/smart_vision.py#L436), [466](src/utils/smart_vision.py#L466), [548](src/utils/smart_vision.py#L548).
Con otro tamaño de ventana fallan. El de la bota (30 píxeles rojos) decide en cada paso si hay castigo de -0,2.

### Riesgo bajo

- **B1.** Ruta personal fija y `import os` dentro de la función: [clicker_heroes_env.py:411-415](src/environments/clicker_heroes_env.py#L411-L415).
- **B2.** `tune` con DQN no pone `buffer_size`: el valor por defecto pide unos 170 GB. [train_clicker_heroes_autorl.py:397-404](train_clicker_heroes_autorl.py#L397-L404).
- **B3.** El candado anti-oscilación usa números de acción antiguos (4 y 5 ya no son las flechas): [reward_extractor.py:143-146](src/utils/reward_extractor.py#L143-L146).
- **B4.** Barra de progreso mal con `--resume` (salta de golpe) y "Trial 25/10" al continuar un estudio: [train_clicker_heroes_autorl.py:113](train_clicker_heroes_autorl.py#L113), [101](train_clicker_heroes_autorl.py#L101).
- **B5.** `max_zone` puede no existir en la línea [186](train_clicker_heroes_autorl.py#L186) si falla el bloque anterior.
- **B6.** Parar con ESC en `tune` probablemente deja el ensayo como "en marcha" en la base de datos. *(Sin probar)*
- **B7.** Los checkpoints no se borran (31 archivos, 352 MB) y los logs crecen sin límite (100 MB).
- **B8.** `calibrate_ui.py` dibuja `hp_bar_roi`, pero `extract_hp` usa otra zona fija: [reward_extractor.py:17](src/utils/reward_extractor.py#L17) y [58](src/utils/reward_extractor.py#L58).
- **B9.** En el soft reset, Ctrl puede quedar pulsado si algo falla (no hay `finally`): [input_controller.py:232-236](src/utils/input_controller.py#L232-L236).
- **B10.** `scroll_depth` no se crea en `__init__`; llamar a `step` antes de `reset` falla. *(Simulado)*
- **B11.** Tras cada reinicio `last_hp = 1.0`: posible muerte falsa en el primer paso.
- **B12.** La observación sale de la recaptura ([375](src/environments/clicker_heroes_env.py#L375)) pero premio y OCR usan la captura anterior ([330](src/environments/clicker_heroes_env.py#L330)).
- **B13.** La acción 3 siempre hace el clic "de reserva", y qué botón se pulsa en las acciones 1, 2 y 3 lo decide el reloj: [input_controller.py:304](src/utils/input_controller.py#L304), [318](src/utils/input_controller.py#L318), [340](src/utils/input_controller.py#L340).
- **B14.** `PROJECT_CONTEXT.md` está desfasado (9 acciones, pytesseract, macro de reinicio que ya no existe). El README dice +100 por jefe y el código da +200.

## 3. Código repetido o sobrante

- **`clicker_heroes_env.py`**: `target_size` asignado dos veces (44 y 62). Variables que nunca cambian o nunca se
  leen: `retreated_from_boss`, `new_zone_candidate`, `new_zone_first_seen`, `last_bought_hero_skills`,
  `boss_fight_start_time`, `skill_bonus_reward`, `zone_advance_rewarded` (solo mock). Bloque sin efecto en vivo:
  líneas 510-511. El trozo "capturar, redimensionar, trasponer" está repetido tres veces (167-170, 247-250, 435-438).
- **`smart_vision.py`**: `LOWER_BLUE`/`UPPER_BLUE` definidos dos veces (24-25 y 33-34). Sin uso: `LOWER_HP_RED`,
  `UPPER_HP_RED`, `LOWER_BOSS_GOLD`, `UPPER_BOSS_GOLD`, `last_hp`, `stuck_counter`, `analyze_boss_and_dps_status`.
  `detect_hero_skill_icons` es solo un alias. La comprobación de forma de imagen está copiada 8 veces y el
  arranque de EasyOCR 3 veces (2 aquí, 1 en `reward_extractor.py`). `is_on_wrong_tab` repite los umbrales azules
  antiguos. Comentario repetido en 210-212.
- **`reward_extractor.py`**: sin uso `hp_bar_roi` (dentro de la clase), `damage_multiplier`, `skill_cooldown`,
  el parámetro `is_retreat_from_boss` (siempre `False`) y `hp_change` (solo informativo).
- **`input_controller.py`**: sin uso `set_region`, `last_action_time` y cuatro entradas de `DEFAULT_ACTION_MAP`.
  `hasattr(self, "smart_vision")` sobra. `isinstance(e, EmergencyStopException)` dentro de `except Exception`
  nunca se cumple. Hay dos `SmartVisionController` (uno aquí y otro en el entorno). Textos que hablan de 9 acciones.
- **`train_clicker_heroes_autorl.py`**: imports sin uso (`VecTransposeImage`, `Tuple`, `List`, `Callable`, `Dict`,
  `Any`) e imports a mitad de archivo (63-70). El bloque para llegar al entorno real está copiado tres veces
  (117-120, 424-427, 448-451) y `policy_kwargs` dos (259-266, 377-384).

## Estado (14-nov-2026, segunda sesión)

Hechos, un commit cada uno: **B1, A2, A7, M7, A9 (parte rápida), M2, M3** (puntos 1 a 7 de la lista de abajo).
Notas:

- M2: en mock se cuenta la muerte cuando el monstruo simulado reaparece. La regla en vivo no cambió (es A8).
  Con clic continuo, 6.000 pasos en mock llegan a la zona 105.
- M7: el +500 de la ascensión sigue igual (es A4).
- **Incidente**: al lanzar las pruebas desde la raíz se sobrescribieron `models/clicker_heroes_latest.zip` y
  `models/clicker_heroes_emergency_save.zip` con un modelo de prueba. La copia más reciente del modelo bueno es
  `models/checkpoints/clicker_heroes_step_88886.zip` (2-oct, filtros 32, lr 0,00031, lote 32). Falta decidir si
  restaurarla como `latest`, y arreglar las pruebas para que guarden en una carpeta temporal.
- Queda otra ruta personal en `debug_skills.py:7`.

## Estado (14-nov-2026, tercera sesión)

Hechos, un commit cada uno: restaurar `latest` desde el checkpoint 88886; pruebas en carpeta temporal; **M5** (solo
condición muerta), **M8**, **M10**, **B2, B3, B4, B5, B8, B9, B10**, limpieza de la sección 3 (parte segura),
`PROJECT_CONTEXT.md` y README al día, **A5** (confirmación; `--yes` la salta). Puntos 8 a 13 terminados.
Notas:

- B3: se quitó el candado anti-oscilación (ya no hay flecha izquierda, no existe ese bucle).
- B8: `hp_bar_roi` por defecto ahora es la zona que de verdad usaba `extract_hp` (0.835, 0.68, 0.885, 0.82).
- M8: no se limitó el OCR por paso (solo un lector y aviso único). Sigue leyendo en cada paso.
- Limpieza NO hecha (más riesgo, para otra vez): trozo "capturar-redimensionar-trasponer" repetido, comprobación de
  forma copiada 8 veces, dos `SmartVisionController`, bloque de entorno real copiado 3 veces, `policy_kwargs` x2,
  parámetros `damage_multiplier` e `is_retreat_from_boss`, `boss_fight_start_time` y `retreated_from_boss`
  (se leen en algún sitio), `detect_hero_skill_icons`, `is_on_wrong_tab`.
- Sin ejecutar nada `--live`. Pruebas: 12 de 13 pasan (falla la de 9 acciones, conocida).

Siguiente: A1, A4, A8, M1, M5/M6, A3, A9 ancla, M4, M9/M11 (Opus; ver tabla). A6 lo decides tú.

## Estado (14-nov-2026, cuarta sesión)

Hechos, un commit cada uno: **A1, A4, A8, M1, M6, M11, M9, A3, A9 (ancla), M4**. Pruebas: 54 de 55 pasan (falla
solo la de 9 acciones, conocida). Sin ejecutar nada `--live`.

- **A1**: antes de cada clic, scroll o tecla se comprueba que Clicker Heroes es la ventana activa (por título o por
  proceso). Si no, pausa hasta que vuelva (ESC sigue parando) y suelta `q`/Ctrl. Si la ventana se movió, se actualiza
  la región (la comparten captura y ratón).
- **A4**: tras la macro se lee la zona (3 intentos). Solo si es ≤ 5 se reinicia todo el estado. **Sin premio** (antes
  +500): la macro no la decide la IA. Si falla, no se reinicia nada y se reintenta en 300 pasos.
- **A8**: la vida a cero o "Muerto" dejan la muerte pendiente; se paga una vez al reaparecer (vida ≥ 0,85). Si no se
  vio el cero: salto desde ≤ 0,35 a llena, salvo en zona de jefe. El OCR de "Muerto" ya no corre en cada paso.
- **M1**: `optuna_score()` = zonas ganadas por 1000 pasos + recompensa media por paso, igual en poda y final.
  Estudio nuevo `clicker_heroes_ppo_tuning_v2`.
- **M6**: multiplicador con tope (+5,5); compra válida si cambia ≥ 0,3 % del botón (antes 5 píxeles); scroll solo si
  el contenido se desplaza en la dirección pedida; en vivo `scroll_depth` no vuelve a 0 en `reset`. Además: la
  comprobación de compra usaba coordenadas de pantalla como si fueran de la captura (fallaba con la ventana fuera de 0,0).
- **M11**: `px_area`/`px_len` en `smart_vision.py`; a 2560×1440 los umbrales son idénticos.
- **M9**: botones grises con forma de botón = pestaña de Héroes; actuar solo tras 3 pasos seguidos, luego 30 de espera.
- **A3**: círculo + X real (diagonales sí, cruz recta no), zonas fijas excluidas (columna derecha, bota, reloj, panel
  izquierdo) y la X debe seguir quieta en una segunda captura.
- **A9 ancla**: `hero_rows_y()` elige el botón +NV (azul o gris) con más apoyo en la rejilla de 0,14.
- **M4**: subida +1..+3 normal; candado solo si baja exactamente 1 desde zona de jefe; cualquier otro salto exige
  4 de 6 lecturas y que `read_zone_number_alt()` (×3 + Otsu) lea lo mismo, y se resincroniza **sin premio**.

Nuevo: `src/utils/debug_captures.py` guarda capturas en `logs/debug_captures/<etiqueta>/` (tope por etiqueta;
`CH_DEBUG_CAPTURES=0` lo apaga): `popup_click`, `popup_rejected`, `popup_not_still`, `wrong_tab`, `upgrade_check`.

Pendiente:

| Tarea | Modelo y esfuerzo |
|---|---|
| Sesión corta en vivo (la lanzas tú) para llenar `logs/debug_captures/` | Tú |
| Revisar esas capturas caso a caso y ajustar A3 (popups), M6 (0,3 %) y M9 | Opus, `high` |
| Comprobar en vivo que A1 no pausa de más (p. ej. pantalla completa) | Sonnet, `medium` |
| M5 regla por zonas (pagar cada zona y jefe cruzado entre dos lecturas) | Opus, `medium` |
| A6: quitar `base_save.txt` del repositorio y del historial | Decides tú; Opus, `medium` |
| Arreglar la prueba de 9 acciones (debe esperar 8) | Haiku, `low` |

## 4. Qué puede hacer Sonnet `medium`

Cambios con receta clara. Mejor uno por commit y pasar `tests/` después de cada uno.

1. B1: quitar el bloque de depuración con la ruta personal.
2. A2: quitar la línea 81 y convertir el error de FAILSAFE en parada de emergencia.
3. A7: en `reset`, pulsar `a` solo si la bota está apagada; activar `needs_to_press_a` cuando se detecte apagada.
4. M7: que la rama de ascensión actualice paso y telemetría igual que el resto.
5. A9 (parte rápida): exigir clic y pagar como máximo 1 habilidad por paso.
6. M2: que el mock cuente la muerte al reaparecer el monstruo; mover el premio de la línea 587 antes de la suma.
7. M3: al reanudar, leer filtros, lr y lote del modelo guardado.
8. M5 (solo la condición muerta): leer el contador de jefe antes de ponerlo a 0.
9. M8: añadir `easyocr` y `pyperclip` a `requirements.txt`; avisar una vez si el OCR falla; un solo lector.
10. M10: imprimir la traza y guardar en un archivo aparte, no encima de `latest`.
11. B2, B3, B4, B5, B8, B9, B10: arreglos pequeños.
12. Toda la sección 3 (limpieza) y poner al día `PROJECT_CONTEXT.md` y el README.
13. A5 (parte rápida): pedir confirmación antes de `tune --live`.

Para Opus:

| Tarea | Modelo y esfuerzo |
|---|---|
| A1: comprobar ventana activa antes de cada entrada | Opus, `medium` |
| A4: verificar la ascensión y decidir el premio | Opus, `medium` |
| A8: regla nueva para contar muertes | Opus, `medium` |
| M1: decidir una sola fórmula para Optuna (aplicarla: Sonnet, `medium`) | Opus, `medium` |
| M5 (regla por zonas) y M6 (tope y comprobación de compra) | Opus, `medium` |
| A3: detector de popups, revisando capturas caso a caso | Opus, `high` |
| A9 (ancla estable) y M4 (OCR estable pero equivocado) | Opus, `high` |
| M9 y M11: detecciones que dependen del tamaño de ventana | Opus, `medium` |
| A6: quitar el guardado del repositorio público y de su historial | Decides tú; ejecutar con Opus, `medium` |

## 5. Lo que no pude comprobar

- Que `a` sea un conmutador en tu versión del juego y qué hace exactamente al perder contra un jefe (A7).
- Cuántos de los popups detectados son reales (A3): hace falta guardar capturas.
- Si el umbral de 5 valores de la compra deja pasar clics fallidos (M6).
- Coordenadas con escala de pantalla distinta de 100 %.

## 6. Para retomar en otra conversación

```
Proyecto: j:\PythonAI\AutoRL Vision computer (IA que juega Clicker Heroes con PPO y visión OpenCV).
Ya hay una revisión completa en REVISION.md (lista por riesgo con archivo y línea). No se cambió código.
Lee CLAUDE.md y REVISION.md y aplica la sección 4 (cambios para Sonnet medium), en este orden: B1, A2, A7,
M7, A9 parte rápida, M2, M3. Un commit por cambio y pasa tests/ después de cada uno. No toques los puntos
marcados para Opus (A1, A3, A4, A8, M1, M4) ni base_save.txt. Modelo: Sonnet, esfuerzo medium.
```

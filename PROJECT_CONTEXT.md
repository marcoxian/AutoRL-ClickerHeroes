# Contexto de Proyecto: AutoRL Vision Computer (Clicker Heroes)

Este archivo sirve como la fuente única de verdad del estado actual de la IA, el entorno, el modelado de recompensas y la lógica de control. Debe ser utilizado para inyectar el contexto principal al reabrir nuevas sesiones de desarrollo y evitar degradación de memoria.

## 1. Resumen y Stack Tecnológico
**Propósito:** Agente de Aprendizaje por Refuerzo (PPO) que juega a Clicker Heroes utilizando visión artificial (OpenCV) para extraer el estado directamente de los píxeles y tomar decisiones a nivel humano sin acceder a la memoria RAM del juego.

**Librerías principales:**
- **Entorno:** `Gymnasium` (Implementación de entorno a medida).
- **Algoritmo RL:** `Stable-Baselines3` (PPO) con `CustomCNNFeatureExtractor` (Red Neuronal Convolucional que procesa matrices reducidas a 84x84).
- **Visión:** `OpenCV` (filtrado de color HSV, absdiff, máscaras, Template Matching) y `EasyOCR` (para lectura hiper-robusta de números de zona).
- **Captura de Pantalla:** `mss` (Módulo super-rápido basado en GDI32 de Windows).
- **Control Periféricos:** `PyWin32` (obtención de dimensiones de ventana) y `pydirectinput` (uso de DirectX `mouse_event` para evadir los sistemas anti-bots).
- **Optimización:** `Optuna` (búsqueda Bayesiana automatizada de hiperparámetros).

## 2. Espacio de Acciones (Discrete 8)
El agente PPO tiene una salida categórica de 8 acciones (`input_controller.py`, coordenadas normalizadas `[0.0, 1.0]`):

| ID | Acción | Descripción |
|---|---|---|
| `0` | **ACTION_MONSTER_CLICK** | Ráfaga de clics sobre el monstruo. |
| `1` | **ACTION_SMART_UPGRADE** | Busca y pulsa botones azules "+NV" (mejoras de héroe). |
| `2` | **ACTION_SMART_HERO_SKILLS** | Busca iconos de habilidades de héroe y las compra. |
| `3` | **ACTION_GLOBAL_SKILLS_BAR** | Pulsa las teclas 1-9 (habilidades globales: Clickstorm, etc.). |
| `4` | **ACTION_NEXT_ZONE_PROGRESS** | Pulsa la tecla `a` (progresión automática). |
| `5` | **ACTION_SCROLL_DOWN** | Rueda del ratón hacia abajo en el panel de héroes. |
| `6` | **ACTION_SCROLL_UP** | Rueda del ratón hacia arriba. |
| `7` | **ACTION_NOOP** | No hacer nada (el DPS pasivo gana oro). |

Ya no hay flechas izquierda/derecha de zona ni acción de retroceso manual.

**Reinicio y ascensión:** `soft_reset_game_save()` importa una partida guardada (portapapeles + menú de ajustes) y
`force_ascension()` asciende por el portal. El entorno asciende solo cuando lleva mucho atascado y hay suficientes almas;
después lee la zona con OCR y solo reinicia su estado si es ≤ 5. La ascensión no da premio (la hace la macro, no la IA).

## 3. Lógica de Recompensa (Reward Shaping)
Totalmente enfocada en evitar *Reward Hacking* y fomentar la progresión pura.
- **Progresión (+Zona/Hito Boss):**
  - Avanzar a nivel récord de farmeo: **+20.0 pts**.
  - Derrotar un Jefe (Niveles múltiplos de 5): **+200.0 pts**.
  *(Nota: Se eliminó el retardo de confirmación de 7 segundos; ahora PPO recibe los 200 puntos en el instante exacto en que EasyOCR lee el cambio de pantalla).*
- **Desarrollo:**
  - Mejora Héroe `+NV` (Confirmada vía diff de píxeles): **+1.0 a +5.5 pts** (escala con la profundidad del scroll `scroll_depth * 1.5` para forzar a la IA a scrollear hacia los héroes más potentes).
  - Comprar Habilidad Pasiva (Tick verde `✔`): **+10.0 pts** multiplicable.
  - Usar Habilidad Global H: **+5.0 pts** (Máximo 1 vez cada 30 segundos, si hay listas).
- **Eliminaciones estrictas de puntos de farmeo:**
  - `ΔHP` de la barra roja: **0 puntos**. La IA estaba explotando golpear Jefes infinitamente sin matarlos para ganar puntos, ahora está eliminado.
  - Compras ciegamente ignoradas: **0 puntos**. Si hace clic en comprar pero no tiene oro (la imagen local con OpenCV no sufre cambios tras 0.25s), se detecta clic falso.
- **Penalizaciones:**
  - Scroll inútil (subir para nada o rascar el fondo): **-0.5 a -2.0 pts**.

## 4. Candados y Lógica Anti-Exploits
En `clicker_heroes_env.py` > `step()`:

1. **Candado de Avance (`advance_locked`):** tras retirarse de un jefe se bloquea el avance (la bota `a` se apaga) hasta
   comprar al menos 5 mejoras de héroe (`upgrades_purchased_since_retreat >= 5`). `needs_to_press_a` marca que hay que
   volver a encender la bota; solo se pulsa `a` si la bota está apagada.
2. **Reward Capping:** `max_zone_steps = 300` pasos en la misma zona sin avanzar: el premio por mejoras o scroll baja a 0.
3. **Premios verificados en pantalla:** un premio nuevo solo se paga si se comprueba tras la acción.

Fallos conocidos y su prioridad: `REVISION.md`.

## 5. Estado de Visión (OpenCV) y Optuna
- **Extracción de Texto (Zona):** `EasyOCR` escala a `x2`. Crop ampliado a X relativa `[0.55, 0.92]` para acomodar números altos (Ej: 115). Usa `re.findall(r'\d+', text)` y toma el primer número.
- **Detección de Monstruo Muerto:** Usa EasyOCR (un único lector compartido, `get_ocr_reader()` en `smart_vision.py`) para buscar las palabras clave "Muerto" o "Dead".
  Una muerte (+5) se cuenta **una sola vez**, al reaparecer el monstruo: la vida a cero o el texto "Muerto" solo la dejan
  pendiente, y se paga cuando la vida vuelve a estar llena (>= 0,85). Si no se vio el cero, cuenta un salto desde <= 0,35
  hasta llena, salvo en zona de jefe. Ver `_detect_kill_on_respawn` en `reward_extractor.py`.
- **Plantillas (Template Matching):** Implementado `cv2.matchTemplate` con threshold ajustado para localizar el color de los iconos cuadrados de habilidades (`.tempmediaStorage/debug_verified_h1_green.png`, etc.).
- **Optuna Bayesiano:** Ajustes descubiertos por AutoRL para PPO actualmente cargados en `train_clicker_heroes_autorl.py`:
  - Valores del último modelo bueno: lr 0.00031, lote 32, filtros 32. `--resume` los lee del modelo guardado.
  - Puntuación (una sola, para la poda y el final; `optuna_score()`): zonas ganadas por cada 1000 pasos + recompensa
    media por paso. Zonas ganadas = zona más alta del ensayo − zona al empezar. Estudio `clicker_heroes_ppo_tuning_v2`
    (el antiguo usaba otra escala).

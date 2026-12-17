# CLAUDE.md

## Qué es

IA que aprende a jugar a Clicker Heroes mirando la pantalla. Usa aprendizaje por refuerzo (PPO) y visión con
OpenCV y EasyOCR. No lee la memoria del juego. Solo Windows. El repositorio es público: no escribir datos
personales ni rutas de usuario.

## Tecnologías

Python 3.10+, Stable-Baselines3 (PPO, DQN), Gymnasium, PyTorch, Optuna, OpenCV, EasyOCR, mss (captura),
pydirectinput (ratón y teclado), pyperclip (soft reset). `easyocr` y `pyperclip` faltan en `requirements.txt`.

## Comandos

```bash
pip install -r requirements.txt
py -3.13 -m unittest discover -s tests       # pruebas (mock; ¡ver trampas: lanzar desde carpeta temporal!)
python test_window_detection.py              # comprobar que se encuentra la ventana del juego
python train_clicker_heroes_autorl.py --mode train --algo PPO --timesteps 50000          # mock
python train_clicker_heroes_autorl.py --mode train --algo PPO --timesteps 500000 --live \
       --lr 0.00031 --batch-size 32 --filters 32 --resume                                # en vivo
python train_clicker_heroes_autorl.py --mode tune --algo PPO --trials 10 --timesteps 20000
python evaluate_clicker_heroes.py
py -3.13 -m src.simulator.reglas --horas 24                  # simulador: jugador de reglas fijas
py -3.13 -m src.simulator.entrenar --nombre x --horas 2 --pasos 5000000    # simulador: entrenar la IA (--seguir continúa)
py -3.13 -m src.simulator.experimento --nombre exp1 --a-la-vez 3   # simulador: comparar variantes (horas de CPU)
```

En vivo: ESC para y guarda; P pausa.

## Arquitectura

- `train_clicker_heroes_autorl.py`: entrenamiento, Optuna, checkpoints y barra de progreso.
- `src/environments/clicker_heroes_env.py`: entorno Gymnasium. 8 acciones. Aquí están los candados y casi toda
  la lógica de recompensas.
- `src/utils/input_controller.py`: clics, scroll, teclas y macros (soft reset, ascensión).
- `src/utils/smart_vision.py`: detección por color y OCR (botones, zona, popups, bota de progresión). Umbrales de
  píxeles con `px_area`/`px_len` (ajustados a 2560×1440, escalan con la ventana).
- `src/utils/reward_extractor.py`: barra de vida, muertes y recompensa base.
- `src/utils/safety.py`, `screen_capture.py`, `window_finder.py`: parada de emergencia, captura y ventana.
  `InputController.ensure_game_window()` pausa las entradas si el juego no es la ventana activa.
- `src/utils/debug_captures.py`: capturas para revisar detecciones en `logs/debug_captures/` (`CH_DEBUG_CAPTURES=0` lo apaga).
- `src/models/cnn_feature_extractor.py`: red convolucional para imágenes 84×84.
- `src/simulator/`: simulador numérico sin pantalla (`datos.py` números, `juego.py` motor, `entorno.py` Gymnasium,
  `reglas.py` jugador de reglas fijas, `entrenar.py` MaskablePPO de `sb3-contrib`, `diario.py` diario legible de una partida,
  `curiosidad.py` premio por situaciones nuevas (RND), `descuento.py` descuento por tiempo, `imitacion.py` copiar a las reglas antes del refuerzo, `experimento.py` varias variantes y semillas con tabla final).
  Cada prueba se guarda en `logs/simulador/<nombre>/` (con copias del modelo cada 4 millones de decisiones en `copias/`).
  Opciones de premio: `--premio-almas` (premio con potencial por almas; el `gamma` del entorno debe ser el de la IA).
  `--vida-media` (horas): descuento por tiempo de juego en vez de por decisión (`descuento.py`: buffer de
  MaskablePPO con un `gamma` por paso). `--desde-reglas`: la mitad de las partidas empiezan desde fotos de una
  partida de las reglas (las notas solo cuentan las que empiezan de cero).
  `--imitar`: el modelo nuevo empieza copiando a las reglas (ejemplos en `<carpeta>/ejemplos_<horas>h.npz`,
  compartidos por los agentes de un experimento; cómo juega la copia sola, en `imitacion.json`). Con `--pasos 0`
  solo copia y evalúa.
  Sirve para que la IA descubra estrategias; premia solo el récord de zona. Números sacados de la wiki (sin habilidades, ancients ni gilds; dudas en el plan).
  Plan y estado: `PLAN_SIMULADOR.md`. Las páginas de la wiki guardadas van en `scratch/wiki/` (no se sube).
- Archivos `snake_*`: fase 1 del proyecto, aparte.

## Reglas

- Coordenadas siempre relativas (0.0 a 1.0) a la ventana del juego.
- Cualquier premio nuevo debe comprobarse en pantalla después de la acción; la IA explota lo que no se verifica.
- Probar primero en mock y después en vivo con pocos pasos.
- No ejecutar nada con `--live` sin que el usuario lo pida: mueve el ratón y escribe teclas de verdad.
- No tocar `models/base_save.txt` ni los `.zip` de `models/` sin permiso.

## Trampas del entorno

- `--mode tune --live` importa `models/base_save.txt` en cada ensayo y sustituye la partida actual. Ahora pide
  escribir SI antes de empezar (`--yes` lo salta).
- Las pruebas de entrenamiento ya cambian solas a una carpeta temporal (antes pisaban `models/*.zip`). Aun así,
  lánzalas desde una carpeta temporal: `cd <carpeta temporal> && py -3.13 -m unittest discover -s "<ruta del proyecto>/tests"`.
- Tras un error en el entrenamiento se guarda `models/clicker_heroes_error_save.zip`; `latest` no se toca.
- `pytest` no está instalado; las pruebas usan `unittest`. Solo Python 3.13 (`py -3.13`) tiene las dependencias.
- `test_clicker_heroes_env_gym_api` falla desde antes: espera 9 acciones y el entorno tiene 8.
- En pruebas, no parchear `time.sleep` global para contar esperas: el hilo de ESC también duerme. Parchear el
  `time` del módulo (`mock.patch.object(modulo, "time")`).
- Optuna usa el estudio `clicker_heroes_ppo_tuning_v2` (la puntuación cambió; no mezclar con el antiguo).
- `--resume` lee filtros, lr y lote del modelo guardado; si pasas otros `--filters`, para con un aviso.
- Los umbrales de visión están ajustados a 2560×1440.
- `logs/`, `scratch/`, `*.db` y `models/*.zip` no se suben a git.
- Lista de fallos conocidos y su prioridad: `REVISION.md`.

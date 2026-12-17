"""
Entrena la IA en el simulador con MaskablePPO y la compara con el jugador de reglas.

    py -3.13 -m src.simulator.entrenar --horas 2 --pasos 5000000 --nombre prueba_2h
    py -3.13 -m src.simulator.entrenar --nombre prueba_2h --seguir --pasos 5000000
    py -3.13 -m src.simulator.entrenar --nombre curiosa --horas 24 --curiosidad 0.02
    py -3.13 -m src.simulator.entrenar --nombre con_almas --horas 24 --almas-inicio 60
    py -3.13 -m src.simulator.entrenar --nombre potencial --horas 72 --premio-almas 2 --gae-lambda 0.995
    py -3.13 -m src.simulator.entrenar --nombre tiempo --horas 72 --vida-media 30
    py -3.13 -m src.simulator.entrenar --nombre desde_reglas --horas 72 --desde-reglas
    py -3.13 -m src.simulator.entrenar --nombre imitacion --horas 72 --imitar --desde-reglas

Todo queda en logs/simulador/<nombre>/:
    modelo.zip       la IA entrenada
    curiosidad.pt    la parte de la curiosidad (solo con --curiosidad)
    partidas.csv     una línea por partida jugada durante el entrenamiento
    diario_ia.txt    la mejor partida de la IA al terminar, paso a paso
    diario_reglas.txt  la del jugador de reglas, para comparar
    copias/          el modelo cada --copias-cada decisiones (modelo_<decisiones>.zip)
    copias.csv       cómo juega cada copia (mismas partidas que la comparación final)
    resultado.json   la comparación final en números (la lee experimento.py)
    imitacion.json   con --imitar: cómo jugaba la copia de las reglas antes del refuerzo

Con --imitar, el modelo nuevo empieza copiando a las reglas (imitacion.py). Los ejemplos se guardan en
<carpeta>/ejemplos_<horas>h.npz y se reutilizan (en un experimento, los comparten todos los agentes).

Ctrl+C para antes de tiempo y guarda igual.
"""
import argparse
import csv
import glob
import json
import os
import re
from functools import partial

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.simulator import diario, entorno, imitacion
from src.simulator.descuento import ApuntarDescuento, BufferConTiempo, gamma_por_segundo
from src.simulator.curiosidad import Curiosidad
from src.simulator.reglas import JugadorDeReglas

COLUMNAS = ["pasos", "record", "ascensiones", "almas", "horas", "almas_inicio", "desde_reglas"]


def crear_entorno(horas: float, almas_inicio: int = 0, premio_almas: float = 0.0, gamma: float = 1.0,
                  vida_media: float = 0.0, desde_reglas: bool = False):
    return Monitor(entorno.ClickerSimEnv(horas_de_juego=horas, almas_inicio=almas_inicio,
                                         premio_almas=premio_almas, gamma=gamma,
                                         vida_media_horas=vida_media, desde_reglas=desde_reglas))


def _preparar_csv(ruta: str):
    """Crea el CSV, o añade las columnas que le falten a uno antiguo (con 0)."""
    if not os.path.exists(ruta):
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNAS)
        return
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.reader(f))
    if filas and filas[0] != COLUMNAS:
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([COLUMNAS] + [fila + ["0"] * (len(COLUMNAS) - len(fila)) for fila in filas[1:]])


def guardar_modelo(modelo, ruta: str):
    """Guarda en un archivo aparte y luego lo cambia de nombre: un corte de luz no deja el modelo roto."""
    temporal = ruta + ".tmp"
    with open(temporal, "wb") as f:
        modelo.save(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporal, ruta)


class DiarioDePartidas(BaseCallback):
    """Apunta cada partida terminada, avisa del progreso y guarda el modelo de vez en cuando."""

    def __init__(self, carpeta: str, curiosidad=None, cada_vueltas: int = 10, copias_cada: int = 0):
        super().__init__()
        self.carpeta_copias = os.path.join(carpeta, "copias")
        self.copias_cada = copias_cada
        self.proxima_copia = None
        self.ruta_csv = os.path.join(carpeta, "partidas.csv")
        self.ruta_modelo = os.path.join(carpeta, "modelo.zip")
        self.ruta_curiosidad = os.path.join(carpeta, "curiosidad.pt")
        self.curiosidad = curiosidad
        self.cada_vueltas = cada_vueltas
        self.vueltas = 0
        self.records = []        # solo las partidas que empiezan de cero: son las que se comparan
        self.ascensiones = []

    def guardar(self):
        guardar_modelo(self.model, self.ruta_modelo)
        if self.curiosidad is not None:
            self.curiosidad.guardar(self.ruta_curiosidad)

    def _on_training_start(self):
        _preparar_csv(self.ruta_csv)
        if self.copias_cada > 0:
            os.makedirs(self.carpeta_copias, exist_ok=True)
            self.proxima_copia = (self.num_timesteps // self.copias_cada + 1) * self.copias_cada

    def _on_step(self) -> bool:
        terminadas = [i for i, fin in zip(self.locals["infos"], self.locals["dones"]) if fin]
        if terminadas:
            with open(self.ruta_csv, "a", newline="", encoding="utf-8") as f:
                escritor = csv.writer(f)
                for info in terminadas:
                    escritor.writerow([self.num_timesteps, info["record"], info["ascensiones"],
                                       info["almas"], round(info["horas"], 3), info.get("almas_inicio", 0),
                                       round(info.get("desde_reglas", 0), 1)])
                    if not info.get("almas_inicio", 0) and not info.get("desde_reglas", 0):
                        self.records.append(info["record"])
                        self.ascensiones.append(info["ascensiones"])
        if self.proxima_copia is not None and self.num_timesteps >= self.proxima_copia:
            guardar_modelo(self.model, os.path.join(self.carpeta_copias, f"modelo_{self.proxima_copia}.zip"))
            self.proxima_copia += self.copias_cada
        return True

    def _on_rollout_end(self):
        self.vueltas += 1
        if self.vueltas % self.cada_vueltas == 0:
            self.guardar()
            if self.records:
                ultimas = self.records[-100:]
                asc = self.ascensiones[-100:]
                curiosidad = (f" | curiosidad {self.curiosidad.ultimo_premio_medio:.2f}"
                              if self.curiosidad is not None else "")
                print(f"pasos {self.num_timesteps:>10,} | partidas {len(self.records):>6} | "
                      f"récord medio {sum(ultimas) / len(ultimas):6.1f} | mejor {max(self.records)} | "
                      f"ascensiones {sum(asc) / len(asc):4.1f}{curiosidad}", flush=True)


def jugador_ia(modelo):
    def elegir(env):
        accion, _ = modelo.predict(env._observar(), action_masks=env.action_masks(), deterministic=False)
        return int(accion)
    return elegir


def jugar_partidas(modelo, horas: float, partidas: int):
    """Siempre las mismas partidas (semilla 0), para comparar modelos entre sí."""
    env = entorno.ClickerSimEnv(horas_de_juego=horas)
    set_random_seed(0)
    return [diario.jugar(env, jugador_ia(modelo)) for _ in range(partidas)]


def evaluar_copias(carpeta: str, horas: float, partidas: int = 5) -> list:
    """Juega con cada copia guardada y apunta el resultado en copias.csv."""
    rutas = glob.glob(os.path.join(carpeta, "copias", "modelo_*.zip"))
    rutas.sort(key=lambda r: int(re.search(r"modelo_(\d+)", r).group(1)))
    filas = []
    for ruta in rutas:
        resultados = jugar_partidas(MaskablePPO.load(ruta, device="cpu"), horas, partidas)
        records = [info["record"] for info, _ in resultados]
        ascensiones = [info["ascensiones"] for info, _ in resultados]
        filas.append({"pasos": int(re.search(r"modelo_(\d+)", ruta).group(1)),
                      "record_medio": sum(records) / len(records), "mejor": max(records),
                      "ascensiones": sum(ascensiones) / len(ascensiones)})
    if filas:
        with open(os.path.join(carpeta, "copias.csv"), "w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
            escritor.writeheader()
            escritor.writerows(filas)
    return filas


def comparar(modelo, carpeta: str, horas: float, partidas: int = 5):
    """Juega varias partidas con la IA y una con las reglas, y guarda los diarios."""
    resultados = jugar_partidas(modelo, horas, partidas)
    env = entorno.ClickerSimEnv(horas_de_juego=horas)
    records = [info["record"] for info, _ in resultados]
    ascensiones = [info["ascensiones"] for info, _ in resultados]
    _, mejor = max(resultados, key=lambda r: r[0]["record"])
    diario.guardar(os.path.join(carpeta, "diario_ia.txt"), mejor)
    info_reglas, lineas = diario.jugar(env, JugadorDeReglas())
    diario.guardar(os.path.join(carpeta, "diario_reglas.txt"), lineas)
    copias = evaluar_copias(carpeta, horas, partidas)
    with open(os.path.join(carpeta, "resultado.json"), "w", encoding="utf-8") as f:
        json.dump({"horas": horas, "records": records, "ascensiones": ascensiones,
                   "reglas": info_reglas["record"], "copias": copias}, f)
    print(f"\nEn {horas:g} horas de juego:")
    print(f"  IA     : récord medio {sum(records) / len(records):.1f}, mejor {max(records)}, "
          f"ascensiones de media {sum(ascensiones) / len(ascensiones):.1f} ({partidas} partidas)")
    print(f"  Reglas : récord {info_reglas['record']}")
    if copias:
        mejor = max(copias, key=lambda c: c["record_medio"])
        print(f"  Mejor copia: {mejor['pasos']:,} decisiones, récord medio {mejor['record_medio']:.1f} "
              f"(la elegida con estas mismas partidas: sale algo optimista)")
    print(f"Diarios en {carpeta}")


def copiar_reglas(modelo, carpeta: str, carpeta_ejemplos: str, horas: float, partidas: int, semilla: int):
    """Copia a las reglas, guarda el modelo y apunta cómo juega la copia sola (imitacion.json)."""
    ejemplos = imitacion.preparar(imitacion.ruta_ejemplos(carpeta_ejemplos, horas), horas, partidas)
    medida = imitacion.copiar(modelo, ejemplos, semilla=semilla)
    guardar_modelo(modelo, os.path.join(carpeta, "modelo.zip"))
    resultados = jugar_partidas(modelo, horas, 3)
    records = [info["record"] for info, _ in resultados]
    ascensiones = [info["ascensiones"] for info, _ in resultados]
    with open(os.path.join(carpeta, "imitacion.json"), "w", encoding="utf-8") as f:
        json.dump({**medida, "records": records, "ascensiones": ascensiones,
                   "records_reglas_con_azar": [int(r) for r in ejemplos["records"]]}, f)
    print(f"La copia sola: récords {records}, ascensiones {ascensiones}", flush=True)


def main(argumentos=None):
    parser = argparse.ArgumentParser(description="Entrenar la IA en el simulador.")
    parser.add_argument("--nombre", default="prueba", help="carpeta de esta prueba dentro de logs/simulador")
    parser.add_argument("--horas", type=float, default=None, help="horas de juego por partida (2 si es nueva)")
    parser.add_argument("--pasos", type=int, default=2_000_000, help="decisiones de entrenamiento")
    parser.add_argument("--entornos", type=int, default=16, help="partidas a la vez")
    parser.add_argument("--gamma", type=float, default=None, help="paciencia (cuánto pesa el futuro; 0.999 si es nueva)")
    parser.add_argument("--gae-lambda", type=float, default=None,
                        help="hasta dónde une una acción con lo que pasa después (0.98 si es nueva)")
    parser.add_argument("--premio-almas", type=float, default=None,
                        help="premio con potencial por almas guardadas (0 = sin él; prueba 2)")
    parser.add_argument("--copias-cada", type=int, default=4_000_000,
                        help="guardar una copia del modelo cada N decisiones (0 = ninguna)")
    parser.add_argument("--curiosidad", type=float, default=None,
                        help="peso del premio por situaciones nuevas (0 = sin curiosidad; prueba 0.02)")
    parser.add_argument("--almas-inicio", type=int, default=None,
                        help="la mitad de las partidas empiezan con 1 a N almas (0 = nunca)")
    parser.add_argument("--vida-media", type=float, default=None,
                        help="descuento por tiempo de juego: horas en que el futuro pesa la mitad "
                             "(0 = descuento por decisión con --gamma; prueba 30)")
    parser.add_argument("--desde-reglas", action="store_true", default=None,
                        help="la mitad de las partidas empiezan desde una foto de una partida de las reglas")
    parser.add_argument("--imitar", action="store_true",
                        help="antes del refuerzo, copiar al jugador de reglas (solo con un modelo nuevo)")
    parser.add_argument("--partidas-imitar", type=int, default=8, help="partidas de las reglas para copiar")
    parser.add_argument("--seguir", action="store_true", help="continuar el modelo guardado")
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--carpeta", default=os.path.join("logs", "simulador"))
    args = parser.parse_args(argumentos)

    carpeta = os.path.join(args.carpeta, args.nombre)
    ruta_modelo = os.path.join(carpeta, "modelo.zip")
    ruta_datos = os.path.join(carpeta, "config.json")
    if os.path.exists(ruta_modelo) != args.seguir:
        parser.error(f"Ya hay un modelo en {carpeta}: usa --seguir u otro --nombre."
                     if not args.seguir else f"No hay modelo que continuar en {carpeta}.")
    os.makedirs(carpeta, exist_ok=True)

    # Lo que no se diga al seguir se toma de la prueba guardada
    guardado = {}
    if args.seguir:
        with open(ruta_datos, encoding="utf-8") as f:
            guardado = json.load(f)
    elegir = lambda valor, clave, defecto: valor if valor is not None else guardado.get(clave, defecto)
    horas = elegir(args.horas, "horas", 2.0)
    coef = elegir(args.curiosidad, "curiosidad", 0.0)
    almas_inicio = elegir(args.almas_inicio, "almas_inicio", 0)
    gamma = elegir(args.gamma, "gamma", 0.999)
    gae_lambda = elegir(args.gae_lambda, "gae_lambda", 0.98)
    premio_almas = elegir(args.premio_almas, "premio_almas", 0.0)
    vida_media = elegir(args.vida_media, "vida_media", 0.0)
    desde_reglas = elegir(args.desde_reglas, "desde_reglas", False)
    imitar = guardado.get("imitar", False) if args.seguir else args.imitar
    if args.imitar and args.seguir:
        print("--imitar solo vale con un modelo nuevo: se sigue con el guardado sin copiar.")
    with open(ruta_datos, "w", encoding="utf-8") as f:
        json.dump({"horas": horas, "gamma": gamma, "gae_lambda": gae_lambda, "entornos": args.entornos,
                   "curiosidad": coef, "almas_inicio": almas_inicio, "premio_almas": premio_almas,
                   "vida_media": vida_media, "desde_reglas": desde_reglas, "imitar": imitar,
                   "semilla": args.semilla}, f)
    # Con descuento por tiempo, cada paso trae su gamma; el del modelo es el de 1 segundo (ver descuento.py)
    gamma_modelo = gamma_por_segundo(vida_media) if vida_media > 0 else gamma
    extra = dict(rollout_buffer_class=BufferConTiempo) if vida_media > 0 else {}

    # La red es pequeña: con un hilo va más rápida y deja los núcleos para las partidas
    torch.set_num_threads(1 if args.entornos < 4 else 4)
    fabricas = [partial(crear_entorno, horas, almas_inicio, premio_almas, gamma, vida_media,
                        desde_reglas)] * args.entornos
    entornos = SubprocVecEnv(fabricas) if args.entornos > 1 else DummyVecEnv(fabricas)
    curiosidad = None
    if coef > 0:
        entornos = curiosidad = Curiosidad(entornos, coef=coef, semilla=args.semilla)
        if args.seguir and os.path.exists(os.path.join(carpeta, "curiosidad.pt")):
            curiosidad.cargar(os.path.join(carpeta, "curiosidad.pt"))
    try:
        if args.seguir:
            modelo = MaskablePPO.load(ruta_modelo, env=entornos, device="cpu",
                                      custom_objects={"gamma": gamma_modelo, "gae_lambda": gae_lambda, **extra})
        else:
            modelo = MaskablePPO(
                "MlpPolicy", entornos, gamma=gamma_modelo, gae_lambda=gae_lambda, n_steps=1024,
                batch_size=min(512, 1024 * args.entornos), n_epochs=4, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[128, 128]), seed=args.semilla, device="cpu", verbose=0, **extra)
            if imitar:
                copiar_reglas(modelo, carpeta, args.carpeta, horas, args.partidas_imitar, args.semilla)
        apuntes = DiarioDePartidas(carpeta, curiosidad, copias_cada=args.copias_cada)
        try:
            modelo.learn(args.pasos, callback=CallbackList([ApuntarDescuento(), apuntes]),
                         reset_num_timesteps=not args.seguir)
        except KeyboardInterrupt:
            print("Parado a mano: se guarda lo aprendido.")
        apuntes.guardar()
    finally:
        entornos.close()
    comparar(modelo, carpeta, horas)


if __name__ == "__main__":
    main()

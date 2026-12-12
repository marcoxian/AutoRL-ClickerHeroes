"""
Entrena la IA en el simulador con MaskablePPO y la compara con el jugador de reglas.

    py -3.13 -m src.simulator.entrenar --horas 2 --pasos 5000000 --nombre prueba_2h
    py -3.13 -m src.simulator.entrenar --nombre prueba_2h --seguir --pasos 5000000
    py -3.13 -m src.simulator.entrenar --nombre curiosa --horas 24 --curiosidad 0.02
    py -3.13 -m src.simulator.entrenar --nombre con_almas --horas 24 --almas-inicio 60

Todo queda en logs/simulador/<nombre>/:
    modelo.zip       la IA entrenada
    curiosidad.pt    la parte de la curiosidad (solo con --curiosidad)
    partidas.csv     una línea por partida jugada durante el entrenamiento
    diario_ia.txt    la mejor partida de la IA al terminar, paso a paso
    diario_reglas.txt  la del jugador de reglas, para comparar
    resultado.json   la comparación final en números (la lee experimento.py)

Ctrl+C para antes de tiempo y guarda igual.
"""
import argparse
import csv
import json
import os
from functools import partial

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.simulator import diario, entorno
from src.simulator.curiosidad import Curiosidad
from src.simulator.reglas import JugadorDeReglas

COLUMNAS = ["pasos", "record", "ascensiones", "almas", "horas", "almas_inicio"]


def crear_entorno(horas: float, almas_inicio: int = 0):
    return Monitor(entorno.ClickerSimEnv(horas_de_juego=horas, almas_inicio=almas_inicio))


def _preparar_csv(ruta: str):
    """Crea el CSV, o añade la columna almas_inicio a uno antiguo."""
    if not os.path.exists(ruta):
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNAS)
        return
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.reader(f))
    if filas and filas[0] != COLUMNAS:
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([COLUMNAS] + [fila + ["0"] for fila in filas[1:]])


class DiarioDePartidas(BaseCallback):
    """Apunta cada partida terminada, avisa del progreso y guarda el modelo de vez en cuando."""

    def __init__(self, carpeta: str, curiosidad=None, cada_vueltas: int = 10):
        super().__init__()
        self.ruta_csv = os.path.join(carpeta, "partidas.csv")
        self.ruta_modelo = os.path.join(carpeta, "modelo.zip")
        self.ruta_curiosidad = os.path.join(carpeta, "curiosidad.pt")
        self.curiosidad = curiosidad
        self.cada_vueltas = cada_vueltas
        self.vueltas = 0
        self.records = []        # solo las partidas que empiezan sin almas: son las que se comparan
        self.ascensiones = []

    def guardar(self):
        self.model.save(self.ruta_modelo)
        if self.curiosidad is not None:
            self.curiosidad.guardar(self.ruta_curiosidad)

    def _on_training_start(self):
        _preparar_csv(self.ruta_csv)

    def _on_step(self) -> bool:
        terminadas = [i for i, fin in zip(self.locals["infos"], self.locals["dones"]) if fin]
        if terminadas:
            with open(self.ruta_csv, "a", newline="", encoding="utf-8") as f:
                escritor = csv.writer(f)
                for info in terminadas:
                    escritor.writerow([self.num_timesteps, info["record"], info["ascensiones"],
                                       info["almas"], round(info["horas"], 3), info.get("almas_inicio", 0)])
                    if not info.get("almas_inicio", 0):
                        self.records.append(info["record"])
                        self.ascensiones.append(info["ascensiones"])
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


def comparar(modelo, carpeta: str, horas: float, partidas: int = 5):
    """Juega varias partidas con la IA y una con las reglas, y guarda los diarios."""
    env = entorno.ClickerSimEnv(horas_de_juego=horas)
    set_random_seed(0)
    resultados = [diario.jugar(env, jugador_ia(modelo)) for _ in range(partidas)]
    records = [info["record"] for info, _ in resultados]
    ascensiones = [info["ascensiones"] for info, _ in resultados]
    _, mejor = max(resultados, key=lambda r: r[0]["record"])
    diario.guardar(os.path.join(carpeta, "diario_ia.txt"), mejor)
    info_reglas, lineas = diario.jugar(env, JugadorDeReglas())
    diario.guardar(os.path.join(carpeta, "diario_reglas.txt"), lineas)
    with open(os.path.join(carpeta, "resultado.json"), "w", encoding="utf-8") as f:
        json.dump({"horas": horas, "records": records, "ascensiones": ascensiones,
                   "reglas": info_reglas["record"]}, f)
    print(f"\nEn {horas:g} horas de juego:")
    print(f"  IA     : récord medio {sum(records) / len(records):.1f}, mejor {max(records)}, "
          f"ascensiones de media {sum(ascensiones) / len(ascensiones):.1f} ({partidas} partidas)")
    print(f"  Reglas : récord {info_reglas['record']}")
    print(f"Diarios en {carpeta}")


def main(argumentos=None):
    parser = argparse.ArgumentParser(description="Entrenar la IA en el simulador.")
    parser.add_argument("--nombre", default="prueba", help="carpeta de esta prueba dentro de logs/simulador")
    parser.add_argument("--horas", type=float, default=None, help="horas de juego por partida (2 si es nueva)")
    parser.add_argument("--pasos", type=int, default=2_000_000, help="decisiones de entrenamiento")
    parser.add_argument("--entornos", type=int, default=16, help="partidas a la vez")
    parser.add_argument("--gamma", type=float, default=0.999, help="paciencia (cuánto pesa el futuro)")
    parser.add_argument("--curiosidad", type=float, default=None,
                        help="peso del premio por situaciones nuevas (0 = sin curiosidad; prueba 0.02)")
    parser.add_argument("--almas-inicio", type=int, default=None,
                        help="la mitad de las partidas empiezan con 1 a N almas (0 = nunca)")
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
    with open(ruta_datos, "w", encoding="utf-8") as f:
        json.dump({"horas": horas, "gamma": args.gamma, "entornos": args.entornos,
                   "curiosidad": coef, "almas_inicio": almas_inicio, "semilla": args.semilla}, f)

    # La red es pequeña: con un hilo va más rápida y deja los núcleos para las partidas
    torch.set_num_threads(1 if args.entornos < 4 else 4)
    fabricas = [partial(crear_entorno, horas, almas_inicio)] * args.entornos
    entornos = SubprocVecEnv(fabricas) if args.entornos > 1 else DummyVecEnv(fabricas)
    curiosidad = None
    if coef > 0:
        entornos = curiosidad = Curiosidad(entornos, coef=coef, semilla=args.semilla)
        if args.seguir and os.path.exists(os.path.join(carpeta, "curiosidad.pt")):
            curiosidad.cargar(os.path.join(carpeta, "curiosidad.pt"))
    try:
        if args.seguir:
            modelo = MaskablePPO.load(ruta_modelo, env=entornos, device="cpu")
        else:
            modelo = MaskablePPO(
                "MlpPolicy", entornos, gamma=args.gamma, gae_lambda=0.98, n_steps=1024,
                batch_size=min(512, 1024 * args.entornos), n_epochs=4, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[128, 128]), seed=args.semilla, device="cpu", verbose=0)
        apuntes = DiarioDePartidas(carpeta, curiosidad)
        try:
            modelo.learn(args.pasos, callback=apuntes, reset_num_timesteps=not args.seguir)
        except KeyboardInterrupt:
            print("Parado a mano: se guarda lo aprendido.")
        apuntes.guardar()
    finally:
        entornos.close()
    comparar(modelo, carpeta, horas)


if __name__ == "__main__":
    main()

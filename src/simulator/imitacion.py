"""
Imitación (paso 5b): la IA empieza copiando al jugador de reglas y luego sigue con refuerzo.

1. Recoger ejemplos: partidas de `JugadorDeReglas` en `ClickerSimEnv`. En cada paso se guarda la observación,
   la máscara, la acción y el premio. Un `azar` de las veces (10 %) se hace una acción al azar, que no se
   copia, para que la IA vea situaciones fuera del camino de las reglas. Las acciones al azar no son ascender
   ni luchar 5 minutos: una sola de esas estropea la partida entera.
2. Copiar: se entrena la red de MaskablePPO (aprendizaje supervisado) para que elija la acción de las reglas,
   y el crítico para que prediga lo que de verdad ganaron las reglas desde cada situación (premios futuros
   descontados con el gamma de la IA). Un crítico ya entrenado hace que el refuerzo olvide menos lo copiado.

Los ejemplos se guardan en un archivo .npz y se reutilizan (el juego no tiene azar; las partidas cambian solo
por las acciones al azar). Lo usa entrenar.py con --imitar:

    py -3.13 -m src.simulator.entrenar --nombre copia --horas 72 --imitar --pasos 0      # solo la copia
    py -3.13 -m src.simulator.entrenar --nombre copia --seguir --pasos 40000000           # luego, refuerzo
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from src.simulator import entorno
from src.simulator.reglas import JugadorDeReglas

NO_AL_AZAR = (entorno.ASCENDER, entorno.LUCHAR_MUY_LARGO)


def ruta_ejemplos(carpeta: str, horas: float) -> str:
    return os.path.join(carpeta, f"ejemplos_{horas:g}h.npz")


def recoger_partida(horas: float, azar: float = 0.1, semilla: int = 0) -> dict:
    """Una partida de las reglas con acciones al azar. Devuelve un array por dato, uno por paso."""
    rng = np.random.default_rng(semilla)
    env = entorno.ClickerSimEnv(horas_de_juego=horas)
    obs, _ = env.reset()
    jugador = JugadorDeReglas()
    datos = {"obs": [], "mascaras": [], "acciones": [], "premios": [], "copiar": []}
    terminado = cortado = False
    while not (terminado or cortado):
        mascara = env.action_masks()
        accion = jugador(env)   # siempre se le pregunta: así sigue la cuenta de su tiempo
        copiar = rng.random() >= azar
        if not copiar:
            posibles = [a for a in np.flatnonzero(mascara) if a not in NO_AL_AZAR]
            accion = int(rng.choice(posibles))
        datos["obs"].append(obs)
        datos["mascaras"].append(mascara)
        datos["acciones"].append(accion)
        datos["copiar"].append(copiar)
        obs, premio, terminado, cortado, info = env.step(accion)
        datos["premios"].append(premio)
    resultado = {clave: np.array(valores) for clave, valores in datos.items()}
    resultado["obs"] = resultado["obs"].astype(np.float32)
    resultado["premios"] = resultado["premios"].astype(np.float32)
    resultado["record"] = np.array(info["record"])
    return resultado


def recoger(horas: float, partidas: int = 8, azar: float = 0.1, semilla: int = 0, procesos: int = 0) -> dict:
    """Varias partidas (en paralelo), juntas en un solo diccionario con la columna `partida`."""
    procesos = procesos or min(partidas, os.cpu_count() or 1)
    argumentos = [(horas, azar, semilla + p) for p in range(partidas)]
    if procesos > 1:
        with ProcessPoolExecutor(procesos) as grupo:
            resultados = list(grupo.map(recoger_partida, *zip(*argumentos)))
    else:
        resultados = [recoger_partida(*a) for a in argumentos]
    juntos = {clave: np.concatenate([r[clave] for r in resultados])
              for clave in ("obs", "mascaras", "acciones", "premios", "copiar")}
    juntos["partida"] = np.concatenate([np.full(len(r["acciones"]), p) for p, r in enumerate(resultados)])
    juntos["records"] = np.array([r["record"] for r in resultados])
    juntos["horas"] = np.array(horas)
    return juntos


def preparar(ruta: str, horas: float, partidas: int = 8, azar: float = 0.1) -> dict:
    """Lee los ejemplos de `ruta`, o los recoge y los guarda si no están."""
    if os.path.exists(ruta):
        with np.load(ruta) as f:
            return {clave: f[clave] for clave in f.files}
    print(f"Recogiendo ejemplos de las reglas: {partidas} partidas de {horas:g} h...", flush=True)
    ejemplos = recoger(horas, partidas, azar)
    print(f"  {len(ejemplos['acciones']):,} pasos; récords de las reglas con azar: "
          f"{', '.join(str(r) for r in ejemplos['records'])}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    temporal = ruta + ".tmp.npz"
    np.savez_compressed(temporal, **ejemplos)
    os.replace(temporal, ruta)
    return ejemplos


def retornos(premios: np.ndarray, partida: np.ndarray, gamma: float) -> np.ndarray:
    """Premios futuros descontados desde cada paso, sin mezclar partidas (al acabar la partida vale 0)."""
    salida = np.zeros(len(premios), dtype=np.float32)
    acumulado = 0.0
    for t in range(len(premios) - 1, -1, -1):
        if t == len(premios) - 1 or partida[t + 1] != partida[t]:
            acumulado = 0.0
        acumulado = premios[t] + gamma * acumulado
        salida[t] = acumulado
    return salida


def copiar(modelo, ejemplos: dict, epocas: int = 20, lote: int = 512, lr: float = 1e-3,
           peso_critico: float = 0.5, semilla: int = 0) -> dict:
    """Entrena la red del modelo para que elija la acción de las reglas. Devuelve aciertos y errores.

    Un 10 % de los ejemplos se aparta para medir (aciertos = la acción más probable es la de las reglas).
    """
    politica = modelo.policy
    objetivo = retornos(ejemplos["premios"], ejemplos["partida"], modelo.gamma)
    indices = np.flatnonzero(ejemplos["copiar"])
    rng = np.random.default_rng(semilla)
    rng.shuffle(indices)
    aparte = max(1, len(indices) // 10)
    prueba, entreno = indices[:aparte], indices[aparte:]

    def tensores(idx):
        return (torch.as_tensor(ejemplos["obs"][idx]), torch.as_tensor(ejemplos["acciones"][idx]),
                torch.as_tensor(ejemplos["mascaras"][idx]), torch.as_tensor(objetivo[idx]))

    optimizador = torch.optim.Adam(politica.parameters(), lr=lr)
    politica.set_training_mode(True)
    for epoca in range(epocas):
        rng.shuffle(entreno)
        for inicio in range(0, len(entreno), lote):
            obs, acciones, mascaras, valor = tensores(entreno[inicio:inicio + lote])
            valores, log_prob, _ = politica.evaluate_actions(obs, acciones, action_masks=mascaras)
            perdida = -log_prob.mean() + peso_critico * torch.nn.functional.mse_loss(valores.flatten(), valor)
            optimizador.zero_grad()
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(politica.parameters(), 0.5)
            optimizador.step()
        medida = medir(politica, *tensores(prueba))
        print(f"  copia, época {epoca + 1}/{epocas}: aciertos {medida['aciertos']:.1%}, "
              f"error del crítico {medida['error_critico']:.2f}", flush=True)
    politica.set_training_mode(False)
    return medida


def medir(politica, obs, acciones, mascaras, valor, lote: int = 4096) -> dict:
    aciertos, error = 0, 0.0
    with torch.no_grad():
        for inicio in range(0, len(acciones), lote):
            parte = slice(inicio, inicio + lote)
            distribucion = politica.get_distribution(obs[parte], action_masks=mascaras[parte].numpy())
            elegidas = distribucion.distribution.probs.argmax(dim=1)
            aciertos += int((elegidas == acciones[parte]).sum())
            error += float(((politica.predict_values(obs[parte]).flatten() - valor[parte]) ** 2).sum())
    return {"aciertos": aciertos / len(acciones), "error_critico": (error / len(acciones)) ** 0.5}

"""
Entorno Gymnasium sobre el simulador.

La IA ve números (no imagen) y decide todo. Para cada compra ve cuánto daño da por moneda (comparado con la
mejor compra: 1 es la mejor), el mismo dato que usa el jugador de reglas. Comprar, ascender y cambiar el avance no gastan tiempo de juego;
solo las acciones de luchar. El episodio acaba al agotar las horas de juego.

Premio: +1 por cada zona nueva por encima del récord.

`premio_almas`: si es mayor que 0, se suma un premio con potencial por las almas guardadas (Ng, 1999):
premio extra = gamma x valor después - valor antes, con valor = premio_almas x log(1 + almas), y valor 0 al
acabar la partida. Da una pista inmediata al ascender, pero sumado en toda la partida solo resta el valor del
principio, así que no cambia cuál es la mejor forma de jugar: la IA no puede explotarlo.

`almas_inicio`: si es mayor que 0, la mitad de las partidas empiezan con entre 1 y ese número de almas,
para que la IA vea cuánto ayudan las almas aunque aún no sepa ascender.

`vida_media_horas`: si es mayor que 0, el descuento va por tiempo de juego y no por decisión ("semi-MDP"):
cada paso descuenta gamma = 0,5 elevado a (segundos de juego del paso / vida media). Así luchar 5 minutos
cuesta 10 veces más que 30 segundos y llegar antes vale más. Cada paso cuenta al menos 1 segundo, para que
comprar o cambiar el avance no salgan gratis. El gamma de cada paso va en `info["gamma"]` (lo usa entrenar.py).

`desde_reglas`: si es True, la mitad de las partidas empiezan desde una foto de una partida del jugador de
reglas (una cada media hora de juego, con sus almas, ascensiones y horas ya gastadas). La IA no copia lo que
hacen las reglas: solo ve situaciones a las que aún no llega sola. `info["desde_reglas"]` dice la hora de la foto
(0 = partida desde cero).
"""
import copy
import math
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.simulator import datos
from src.simulator.juego import Juego, es_jefe

N = len(datos.HEROES)
CANTIDADES = (1, 10, 100)
# Primero las compras de niveles: acción = posición de la cantidad * N + héroe
COMPRAR_MEJORAS = len(CANTIDADES) * N
LUCHAR_CORTO = COMPRAR_MEJORAS + 1
LUCHAR_LARGO = COMPRAR_MEJORAS + 2
ALTERNAR_AVANCE = COMPRAR_MEJORAS + 3
ASCENDER = COMPRAR_MEJORAS + 4
LUCHAR_MUY_LARGO = COMPRAR_MEJORAS + 5
SEGUNDOS_DE_LUCHA = {LUCHAR_CORTO: 1.0, LUCHAR_LARGO: 30.0, LUCHAR_MUY_LARGO: 300.0}
SEGUNDOS_MINIMOS_DESCUENTO = 1.0
FOTOS_CADA_SEGUNDOS = 1800

_fotos_guardadas = {}


def fotos_de_reglas(horas_de_juego: float) -> list:
    """Fotos (copias del juego) de una partida del jugador de reglas, una cada media hora.

    Ni la del principio ni las de la última media hora. El juego no tiene azar, así que se calcula una vez por
    proceso y duración (tarda unos 30 s para 72 horas).
    """
    if horas_de_juego not in _fotos_guardadas:
        from src.simulator.reglas import JugadorDeReglas   # aquí: reglas importa este módulo
        env = ClickerSimEnv(horas_de_juego=horas_de_juego)
        env.reset()
        jugador = JugadorDeReglas()
        fotos, proxima = [], FOTOS_CADA_SEGUNDOS
        limite = env.segundos_limite - FOTOS_CADA_SEGUNDOS
        terminado = cortado = False
        while not (terminado or cortado) and proxima <= limite:
            _, _, terminado, cortado, _ = env.step(jugador(env))
            if env.juego.segundos >= proxima:
                fotos.append(copy.deepcopy(env.juego))
                proxima += FOTOS_CADA_SEGUNDOS
        _fotos_guardadas[horas_de_juego] = fotos
    return _fotos_guardadas[horas_de_juego]


class ClickerSimEnv(gym.Env):
    def __init__(self, horas_de_juego: float = 24.0, max_decisiones: int = 100_000, almas_inicio: int = 0,
                 premio_almas: float = 0.0, gamma: float = 1.0, vida_media_horas: float = 0.0,
                 desde_reglas: bool = False):
        super().__init__()
        self.vida_media_segundos = vida_media_horas * 3600
        self.desde_reglas = desde_reglas
        self.hora_inicio = 0.0
        self.premio_almas = premio_almas
        self.gamma = gamma   # debe ser el mismo que usa la IA, o el premio extra sí cambiaría la mejor estrategia
        self.almas_inicio_max = almas_inicio
        self.almas_inicio = 0
        self.segundos_limite = horas_de_juego * 3600
        self.max_decisiones = max_decisiones
        self.action_space = spaces.Discrete(LUCHAR_MUY_LARGO + 1)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(5 * N + 13,), dtype=np.float32)
        self.juego = Juego()
        self.decisiones = 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.juego = Juego()
        self.decisiones = 0
        self.almas_inicio = 0
        self.hora_inicio = 0.0
        if self.desde_reglas and self.np_random.random() < 0.5:
            fotos = fotos_de_reglas(self.segundos_limite / 3600)
            if fotos:
                self.juego = copy.deepcopy(fotos[int(self.np_random.integers(len(fotos)))])
                self.hora_inicio = self.juego.segundos / 3600
        elif self.almas_inicio_max > 0 and self.np_random.random() < 0.5:
            self.almas_inicio = int(self.np_random.integers(1, self.almas_inicio_max + 1))
            self.juego.almas = self.almas_inicio
        return self._observar(), self._info()

    def action_masks(self) -> np.ndarray:
        """Qué acciones se pueden usar ahora (lo usa MaskablePPO)."""
        j = self.juego
        mascara = np.ones(self.action_space.n, dtype=bool)
        for c, cantidad in enumerate(CANTIDADES):
            for i in range(N):
                mascara[c * N + i] = j.coste(i, cantidad) <= j.oro
        mejoras = j.mejoras_disponibles()
        mascara[COMPRAR_MEJORAS] = bool(mejoras) and mejoras[0][0] <= j.oro
        mascara[ASCENDER] = j.puede_ascender()
        return mascara

    def step(self, action: int):
        j = self.juego
        record_antes = j.record
        potencial_antes = self._potencial()
        segundos_antes = j.segundos
        action = int(action)
        if 0 <= action < COMPRAR_MEJORAS:
            j.comprar(action % N, CANTIDADES[action // N])
        elif action == COMPRAR_MEJORAS:
            j.comprar_mejoras()
        elif action in SEGUNDOS_DE_LUCHA:
            j.luchar(min(SEGUNDOS_DE_LUCHA[action], self.segundos_limite - j.segundos))
        elif action == ALTERNAR_AVANCE:
            j.alternar_avance()
        elif action == ASCENDER:
            j.ascender()
        else:
            raise ValueError(f"Acción no válida: {action}")

        self.decisiones += 1
        premio = float(j.record - record_antes)
        terminado = j.segundos >= self.segundos_limite - 1e-6
        cortado = not terminado and self.decisiones >= self.max_decisiones
        gamma = self.gamma
        if self.vida_media_segundos > 0:
            segundos = max(j.segundos - segundos_antes, SEGUNDOS_MINIMOS_DESCUENTO)
            gamma = 0.5 ** (segundos / self.vida_media_segundos)
        if self.premio_almas:
            # Al cortar por decisiones la IA estima el futuro, así que ahí el potencial no se pone a 0
            premio += gamma * (0.0 if terminado else self._potencial()) - potencial_antes
        info = self._info()
        info["gamma"] = gamma
        return self._observar(), premio, terminado, cortado, info

    def _potencial(self) -> float:
        return self.premio_almas * math.log1p(self.juego.almas)

    def _observar(self) -> np.ndarray:
        j = self.juego
        log = np.log1p
        heroes = [n / 200 for n in j.niveles]
        # Cuánto falta para poder pagar cada héroe (negativo = alcanza)
        precios = [(log(j.coste(i)) - log(j.oro)) / 20 for i in range(N)]
        mejoras = j.mejoras_disponibles()
        resto = [
            (log(mejoras[0][0]) - log(j.oro)) / 20 if mejoras else 1.0,
            float(j.tiene_ascension),
            log(j.oro) / 50,
            log(j.dps_total()) / 50,
            log(j.vida_restante) / 50,
            j.zona / 200,
            j.record / 200,
            (j.muertes_en_zona / datos.MONSTRUOS_POR_ZONA),
            float(es_jefe(j.zona)),
            float(j.avanzar_activado),
            log(j.almas) / 10,
            log(j.almas_pendientes()) / 10,
            1.0 - j.segundos / self.segundos_limite,
        ]
        return np.array(heroes + precios + self._dano_por_moneda() + resto, dtype=np.float32)

    def _dano_por_moneda(self) -> list:
        """Un valor de 0 a 1 por cada acción de compra, en el mismo orden que las acciones."""
        j = self.juego
        dps, lejano = j.dps_total(), j.precio_lejano()
        valores = [0.0] * COMPRAR_MEJORAS
        for c, cantidad in enumerate(CANTIDADES):
            for i in range(N):
                precio = j.coste(i, cantidad)
                if precio <= lejano:
                    ganancia, extra = j.ganancia_compra(i, cantidad, dps)
                    valores[c * N + i] = ganancia / (precio + extra)
        mejor = max(valores)
        return [v / mejor for v in valores] if mejor > 0 else valores

    def _info(self) -> dict:
        j = self.juego
        return {
            "zona": j.zona,
            "record": j.record,
            "almas": j.almas,
            "ascensiones": j.ascensiones,
            "horas": j.segundos / 3600,
            "almas_inicio": self.almas_inicio,
            "desde_reglas": self.hora_inicio,
        }

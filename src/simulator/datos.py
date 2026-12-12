"""
Todos los números del simulador, sacados de la wiki de Clicker Heroes (páginas descargadas el 2026-12-12).

Héroes: Cid y de Treebeast a Frostleaf. No están: habilidades, ancients, gilds, relics ni transcendencia.
Las líneas marcadas con SUPUESTO no salen de la wiki: comprobarlas en el juego.
"""
from dataclasses import dataclass
from typing import Tuple

# --- Zonas y monstruos (jugador que aún no ha transcendido) ---
MONSTRUOS_POR_ZONA = 10
CADA_CUANTAS_ZONAS_JEFE = 5
JEFE_MULTIPLICADOR_VIDA = 10.0
JEFE_SEGUNDOS = 30.0
ZONA_CAMBIO = 140               # hasta aquí vida = 10 * (z - 1 + 1.55 ** (z - 1))
VIDA_RAZON = 1.55
VIDA_RAZON_TARDIA = 1.145
# Oro: la vida de una curva x1.6 (no la x1.55 de la vida real) / 15, con un extra desde la zona 75 hasta x3.
# Comprobado en el juego (zona 31: 886K por monstruo) y con el 4.717e28 de la wiki en la zona 140.
ORO_VIDA_RAZON = 1.6
ORO_DIVISOR = 15.0
ORO_EXTRA_DESDE = 75
ORO_EXTRA_RAZON = 1.025
ORO_EXTRA_TOPE = 3.0
ORO_RAZON_TARDIA = 1.15         # desde la zona 140
ORO_JEFE = 10.0
PROB_COFRE = 0.01               # en zonas normales; se usa el valor medio
ORO_COFRE = 10.0
SEGUNDOS_REAPARICION = 0.1      # SUPUESTO: como mucho 10 monstruos por segundo

# --- Clic ---
CLICS_POR_SEGUNDO = 5.0         # SUPUESTO: lo que puede hacer el bot
MULT_CRITICO_BASE = 10.0

# --- Héroes ---
COSTE_CRECIMIENTO = 1.07
PRIMER_NIVEL_BONUS = 200        # x4 cada 25 niveles desde aquí; x10 en 1000, 2000... 8000

# Tipos de mejora
PROPIO, GLOBAL, CLIC, ORO, PROB_CRITICO, MULT_CRITICO, ASCENSION = (
    "propio", "global", "clic", "oro", "prob_critico", "mult_critico", "ascension")


@dataclass(frozen=True)
class Heroe:
    nombre: str
    coste_base: float
    dps_base: float
    mejoras: Tuple[tuple, ...]   # (nivel necesario, coste en oro, tipo, valor)


def _propias(c10, c25, c50, c75, ultima=1.5):
    """El patrón habitual: +100 % en los niveles 10, 25 y 50, y +150 % en el 75."""
    return ((10, c10, PROPIO, 1.0), (25, c25, PROPIO, 1.0), (50, c50, PROPIO, 1.0), (75, c75, PROPIO, ultima))


# Las mejoras que solo desbloquean habilidades no se incluyen (las habilidades no están simuladas).
HEROES = (
    # Cid no hace DPS: sus niveles y mejoras (PROPIO) son daño de clic.
    Heroe("Cid", 5, 0, (
        (10, 100, PROPIO, 1.0), (50, 1_000, PROPIO, 1.0), (75, 8_000, PROPIO, 1.0),
        (100, 80_000, PROPIO, 1.5), (125, 4e5, PROPIO, 2.0), (150, 4e6, PROPIO, 2.5))),
    Heroe("Treebeast", 50, 5, _propias(500, 1_250, 5_000, 40_000) + ((100, 4e5, CLIC, 0.005),)),
    Heroe("Ivan", 250, 22, (
        (10, 2_500, PROPIO, 1.0), (25, 6_250, PROPIO, 1.0), (50, 25_000, PROPIO, 1.0),
        (100, 2e6, CLIC, 0.005), (125, 1e7, PROPIO, 1.5))),
    Heroe("Brittany", 1_000, 74, _propias(10_000, 25_000, 1e5, 8e5)),
    Heroe("Fisherman", 4_000, 245, (
        (10, 40_000, PROPIO, 1.0), (25, 1e5, PROPIO, 1.0), (50, 4e5, PROPIO, 1.0),
        (75, 3.2e6, GLOBAL, 0.25), (100, 3.2e7, CLIC, 0.005))),
    Heroe("Betty", 20_000, 976, (
        (10, 2e5, GLOBAL, 0.2), (25, 5e5, GLOBAL, 0.2), (50, 2e6, GLOBAL, 0.2),
        (75, 1.6e7, GLOBAL, 0.2), (100, 1.6e8, CLIC, 0.005))),
    Heroe("Samurai", 100_000, 3_725, _propias(1e6, 2.5e6, 1e7, 8e7)),
    Heroe("Leon", 400_000, 10_859, (
        (10, 4e6, PROPIO, 1.0), (25, 1e7, PROPIO, 1.0), (50, 4e7, PROPIO, 1.0), (75, 3.2e8, GLOBAL, 0.25))),
    Heroe("Forest Seer", 2_500_000, 47_143, _propias(2.5e7, 6.25e7, 2.5e8, 2e9)),
    Heroe("Alexa", 15e6, 186_900, (
        (10, 1.5e8, PROB_CRITICO, 0.03), (25, 3.75e8, PROPIO, 1.25), (50, 1.5e9, PROPIO, 1.25),
        (75, 1.2e10, MULT_CRITICO, 5.0))),
    Heroe("Natalia", 1e8, 782_000, _propias(1e9, 2.5e9, 1e10, 8e10)),
    Heroe("Mercedes", 8e8, 3_721_000, _propias(8e9, 2e10, 8e10, 6.4e11) + ((100, 6.4e12, CLIC, 0.005),)),
    Heroe("Bobby", 6.5e9, 17_010_000,
          _propias(6.5e10, 1.625e11, 6.5e11, 5.2e12) + ((100, 5.2e13, PROB_CRITICO, 0.03),)),
    Heroe("Broyle", 5e10, 69_480_000, (
        (10, 5e11, GLOBAL, 0.25), (25, 1.25e12, PROPIO, 1.0), (50, 5e12, PROPIO, 1.0), (75, 4e13, PROPIO, 1.5))),
    Heroe("George", 4.5e11, 460_700_000,
          _propias(4.5e12, 1.125e13, 4.5e13, 3.6e14) + ((100, 3.6e15, CLIC, 0.005),)),
    Heroe("King Midas", 4e12, 3.017e9, (
        (10, 4e13, ORO, 0.25), (25, 1e14, ORO, 0.25), (50, 4e14, ORO, 0.25), (75, 3.2e15, ORO, 0.5),
        (125, 1.6e17, PROB_CRITICO, 0.03))),
    Heroe("Jerator", 3.6e13, 2e10, _propias(3.6e14, 9e14, 3.6e15, 2.88e16) + ((125, 2.88e17, MULT_CRITICO, 3.0),)),
    Heroe("Abaddon", 3.2e14, 1.31e11, (
        (10, 3.2e15, PROPIO, 1.25), (25, 8e15, PROPIO, 1.25), (50, 3.2e16, PROPIO, 1.25))),
    Heroe("Ma Zhu", 2.7e15, 8.147e11, _propias(2.7e16, 6.75e16, 2.7e17, 2.16e18)),
    Heroe("Amenhotep", 2.4e16, 5.335e12, (
        (10, 2.4e17, PROPIO, 1.0), (25, 6e17, GLOBAL, 0.2), (50, 2.4e18, GLOBAL, 0.2),
        (150, 1.92e19, ASCENSION, 0.0))),
    Heroe("Beastlord", 3e17, 4.914e13, (
        (10, 3e18, PROPIO, 1.0), (25, 7.5e18, PROPIO, 1.0), (50, 3e19, PROPIO, 1.0), (75, 2.4e20, GLOBAL, 0.1))),
    Heroe("Athena", 9e18, 1.086e15, (
        (10, 9e19, PROPIO, 1.0), (25, 2.25e20, PROPIO, 1.0), (50, 9e20, PROPIO, 1.0), (100, 7.2e21, PROPIO, 1.0))),
    Heroe("Aphrodite", 3.5e20, 3.112e16, (
        (10, 3.5e21, PROPIO, 1.0), (25, 8.75e21, PROPIO, 1.0), (50, 3.5e22, PROPIO, 1.0),
        (125, 2.799e24, PROPIO, 1.0))),
    Heroe("Shinatobe", 1.4e22, 9.173e17, (
        (10, 1.399e23, PROPIO, 1.0), (25, 3.499e23, GLOBAL, 0.1), (50, 1.399e24, PROPIO, 1.0),
        (75, 1.12e25, PROPIO, 1.0))),
    Heroe("Grant", 4.199e24, 2.027e20, (
        (10, 4.199e25, GLOBAL, 0.25), (25, 1.049e26, PROPIO, 1.0), (50, 4.199e26, GLOBAL, 0.25),
        (75, 3.359e27, PROPIO, 1.0))),
    Heroe("Frostleaf", 2.1e27, 7.469e22, (
        (10, 2.1e28, PROPIO, 1.0), (25, 5.249e28, PROPIO, 1.0), (50, 2.099e29, GLOBAL, 0.25),
        (75, 1.679e30, CLIC, 0.005))),
)

# --- Ascensión ---
NIVELES_POR_ALMA = 2000
PRIMERA_ZONA_PRIMAL = 100
PROB_PRIMAL = 0.25              # se usa el valor medio; las zonas múltiplo de 100 son primal siempre
BONUS_DANO_POR_ALMA = 0.10

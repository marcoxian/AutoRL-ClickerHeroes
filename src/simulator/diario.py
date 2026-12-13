"""
Juega una partida completa en el simulador y la escribe en un diario que se puede leer.

Sirve igual para el jugador de reglas y para la IA: así se comparan.
Un "jugador" es cualquier función que recibe el entorno y devuelve una acción.
"""
from typing import Callable, List, Optional

from src.simulator import datos, entorno


def nombre_accion(accion: int) -> str:
    if accion < entorno.COMPRAR_MEJORAS:
        cantidad = entorno.CANTIDADES[accion // entorno.N]
        return f"sube {datos.HEROES[accion % entorno.N].nombre} +{cantidad}"
    return {
        entorno.COMPRAR_MEJORAS: "compra mejoras",
        entorno.LUCHAR_CORTO: "lucha 1 s",
        entorno.LUCHAR_LARGO: "lucha 30 s",
        entorno.ALTERNAR_AVANCE: "cambia el avance",
        entorno.ASCENDER: "ASCIENDE",
        entorno.LUCHAR_MUY_LARGO: "lucha 5 min",
    }[accion]


def reloj(segundos: float) -> str:
    minutos, s = divmod(int(segundos), 60)
    horas, m = divmod(minutos, 60)
    return f"{horas:02d}:{m:02d}:{s:02d}"


def _foto_heroes(niveles) -> str:
    return ", ".join(f"{h.nombre} {n}" for h, n in zip(datos.HEROES, niveles) if n)


def jugar(env: entorno.ClickerSimEnv, jugador: Callable, semilla: Optional[int] = None):
    """Devuelve (info final, líneas del diario)."""
    env.reset(seed=semilla)
    lineas: List[str] = []
    bloque = None   # [texto, veces, hora de la primera, zona]

    def cerrar_bloque():
        if bloque:
            texto, veces, hora, zona = bloque
            repetido = f" (x{veces})" if veces > 1 else ""
            lineas.append(f"[{reloj(hora)}] zona {zona:>3}: {texto}{repetido}")

    terminado = cortado = False
    info = {}
    while not (terminado or cortado):
        j = env.juego
        accion = int(jugador(env))
        if accion == entorno.ASCENDER and j.puede_ascender():
            cerrar_bloque()
            bloque = None
            lineas.append(
                f"[{reloj(j.segundos)}] === ASCENSIÓN {j.ascensiones + 1}: zona máxima {j.zona_maxima_partida}, "
                f"+{j.almas_pendientes()} almas (total {j.almas + j.almas_pendientes()}). "
                f"Héroes: {_foto_heroes(j.niveles)} ===")
        texto, hora, zona = nombre_accion(accion), j.segundos, j.zona
        record_antes = j.record
        _, _, terminado, cortado, info = env.step(accion)
        if accion != entorno.ASCENDER:
            if bloque and bloque[0] == texto:
                bloque[1] += 1
            else:
                cerrar_bloque()
                bloque = [texto, 1, hora, zona]
        # Récords de jefe cada 25 zonas, como marcas en el camino
        for marca in range(record_antes // 25 * 25 + 25, env.juego.record + 1, 25):
            cerrar_bloque()
            bloque = None
            lineas.append(f"[{reloj(env.juego.segundos)}] *** récord: zona {marca} ***")
    cerrar_bloque()
    j = env.juego
    cabecera = [
        f"Récord: zona {info['record']} | ascensiones: {info['ascensiones']} | almas: {info['almas']} | "
        f"tiempo de juego: {reloj(j.segundos)} | decisiones: {env.decisiones}",
        f"Héroes al final: {_foto_heroes(j.niveles)}",
        "",
    ]
    return info, cabecera + lineas


def guardar(ruta: str, lineas: List[str]):
    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write("\n".join(lineas) + "\n")

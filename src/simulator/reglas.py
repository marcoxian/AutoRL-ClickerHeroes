"""
Jugador de reglas fijas, para tener con qué comparar a la IA.

Lo que hace, por orden:
1. Compra las mejoras que puede pagar.
2. Asciende si lleva un buen rato sin avanzar y gana bastantes almas.
3. Si el jefe le echó atrás, farmea hasta tener daño para ganarle y vuelve.
4. Ahorra para la compra que más daño da por cada moneda (y sube Amenhotep para poder ascender).
   Si pasa mucho rato sin llegar a pagarla, compra lo mejor que pueda pagar (si no, puede ahorrar para siempre).

    py -3.13 -m src.simulator.reglas --horas 24
"""
import argparse
import os

from src.simulator import datos, diario, entorno
from src.simulator.juego import es_jefe, vida_monstruo

AMENHOTEP = next(i for i, h in enumerate(datos.HEROES) if h.nombre == "Amenhotep")
NIVEL_ASCENSION = next(m[0] for m in datos.HEROES[AMENHOTEP].mejoras if m[2] == datos.ASCENSION)


class JugadorDeReglas:
    def __init__(self, atasco_minutos: float = 60.0, ganancia_almas: float = 0.2,
                 paciencia_minutos: float = 30.0):
        self.paciencia = paciencia_minutos * 60
        self.atasco = atasco_minutos * 60
        self.ganancia_almas = ganancia_almas
        self._reiniciar(0)

    def _reiniciar(self, ascensiones: int, segundos: float = 0.0):
        self.ascensiones = ascensiones
        self.inicio_partida = segundos
        self.mejor_zona = 1
        self.ultimo_avance = segundos
        self.ultima_compra = segundos  # última vez que pagó la compra que quería

    def __call__(self, env: entorno.ClickerSimEnv) -> int:
        j = env.juego
        if j.ascensiones != self.ascensiones or j.segundos < self.inicio_partida:
            self._reiniciar(j.ascensiones, j.segundos)
        if j.zona_maxima_partida > self.mejor_zona:
            self.mejor_zona, self.ultimo_avance = j.zona_maxima_partida, j.segundos

        mejoras = j.mejoras_disponibles()
        if mejoras and mejoras[0][0] <= j.oro:
            return entorno.COMPRAR_MEJORAS

        atascado = j.segundos - self.ultimo_avance > self.atasco
        if atascado and j.puede_ascender() and j.almas_pendientes() >= self.ganancia_almas * j.almas:
            return entorno.ASCENDER

        if not j.avanzar_activado:
            jefe = j.zona_maxima_partida
            if not es_jefe(jefe) or j.dps_total() * datos.JEFE_SEGUNDOS >= 1.05 * vida_monstruo(jefe):
                return entorno.ALTERNAR_AVANCE

        compra = self._compra(env)
        if compra is not None:
            return compra
        recien_empezada = j.segundos - self.inicio_partida < 300
        return entorno.LUCHAR_CORTO if recien_empezada else entorno.LUCHAR_LARGO

    def _compra(self, env: entorno.ClickerSimEnv):
        """Acción de compra, o None si conviene seguir luchando para juntar oro."""
        j = env.juego
        # Para ascender hace falta Amenhotep al nivel 150 y su mejora
        falta = NIVEL_ASCENSION - j.niveles[AMENHOTEP]
        if not j.tiene_ascension and falta > 0 and j.almas_pendientes() > 0 and j.coste(AMENHOTEP, falta) <= j.oro:
            cantidad = max(c for c in entorno.CANTIDADES if c <= falta)
            return entorno.CANTIDADES.index(cantidad) * entorno.N + AMENHOTEP

        dps = j.dps_total()
        mejor, mejor_valor = None, 0.0
        pagable, pagable_valor = None, 0.0
        for c, cantidad in enumerate(entorno.CANTIDADES):
            for i in range(entorno.N):
                precio = j.coste(i, cantidad)
                # Solo se ahorra para cosas que no queden demasiado lejos
                if precio > j.precio_lejano():
                    continue
                ganancia, extra = j.ganancia_compra(i, cantidad, dps)
                valor = ganancia / (precio + extra)
                if valor > mejor_valor:
                    mejor, mejor_valor = (c * entorno.N + i, precio), valor
                if precio <= j.oro and valor > pagable_valor:
                    pagable, pagable_valor = c * entorno.N + i, valor
        if mejor and mejor[1] <= j.oro:
            self.ultima_compra = j.segundos
            return mejor[0]
        return pagable if j.segundos - self.ultima_compra > self.paciencia else None


def main():
    parser = argparse.ArgumentParser(description="Partida del jugador de reglas fijas en el simulador.")
    parser.add_argument("--horas", type=float, default=24.0, help="horas de juego")
    parser.add_argument("--carpeta", default=os.path.join("logs", "simulador"))
    args = parser.parse_args()

    env = entorno.ClickerSimEnv(horas_de_juego=args.horas)
    _, lineas = diario.jugar(env, JugadorDeReglas())
    os.makedirs(args.carpeta, exist_ok=True)
    ruta = os.path.join(args.carpeta, f"reglas_{args.horas:g}h.txt")
    diario.guardar(ruta, lineas)
    print(lineas[0])
    print(f"Diario: {ruta}")


if __name__ == "__main__":
    main()

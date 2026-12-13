"""Motor numérico del juego: sin pantalla, sin ratón y sin azar (lo aleatorio usa su valor medio)."""
import math

from src.simulator import datos

N = len(datos.HEROES)
CID = 0


def es_jefe(zona: int) -> bool:
    return zona % datos.CADA_CUANTAS_ZONAS_JEFE == 0


def vida_monstruo(zona: int) -> float:
    corte = datos.ZONA_CAMBIO
    if zona <= corte:
        vida = 10 * (zona - 1 + datos.VIDA_RAZON ** (zona - 1))
    else:
        base = datos.VIDA_RAZON ** (corte - 1) * datos.VIDA_RAZON_TARDIA ** (zona - corte)
        vida = 10 * (corte - 1 + base)
    if es_jefe(zona):
        vida *= datos.JEFE_MULTIPLICADOR_VIDA
    return float(math.ceil(vida))


def oro_monstruo(zona: int) -> float:
    """Oro medio por matar un monstruo de la zona, sin mejoras de oro."""
    corte = datos.ZONA_CAMBIO
    base = min(zona, corte)
    oro = 10 * (base - 1 + datos.ORO_VIDA_RAZON ** (base - 1)) / datos.ORO_DIVISOR
    oro *= min(datos.ORO_EXTRA_RAZON ** max(base - datos.ORO_EXTRA_DESDE, 0), datos.ORO_EXTRA_TOPE)
    oro *= datos.ORO_RAZON_TARDIA ** max(zona - corte, 0)
    oro = float(math.ceil(oro))
    if es_jefe(zona):
        return oro * datos.ORO_JEFE
    return oro * (1 + datos.PROB_COFRE * (datos.ORO_COFRE - 1))


def multiplicador_nivel(nivel: int) -> float:
    if nivel < datos.PRIMER_NIVEL_BONUS:
        return 1.0
    bonus = (nivel - datos.PRIMER_NIVEL_BONUS) // 25 + 1
    de_diez = min(nivel // 1000, 8)
    return 4.0 ** (bonus - de_diez) * 10.0 ** de_diez


class Juego:
    def __init__(self):
        # Lo que sobrevive a la ascensión
        self.almas = 0
        self.record = 1
        self.ascensiones = 0
        self.segundos = 0.0
        self._nueva_partida()

    def _nueva_partida(self):
        self.oro = 0.0
        self.zona = 1
        self.zona_maxima_partida = 1
        self.niveles = [0] * N
        self.compradas = set()          # (héroe, número de mejora)
        self.almas_primales = 0.0
        self.ultima_zona_primal = 0
        self.avanzar_activado = True
        self.muertes_en_zona = 0
        # Efectos de las mejoras
        self.mult_propio = [1.0] * N
        self.mult_global = 1.0
        self.mult_oro = 1.0
        self.clic_por_dps = 0.0
        self.prob_critico = 0.0
        self.mult_critico = datos.MULT_CRITICO_BASE
        self.tiene_ascension = False
        self._nuevo_monstruo()

    def _nuevo_monstruo(self):
        self.vida_restante = vida_monstruo(self.zona)
        self.tiempo_jefe = datos.JEFE_SEGUNDOS

    def _ir_a_zona(self, zona: int):
        self.zona = zona
        self.muertes_en_zona = 0
        self.zona_maxima_partida = max(self.zona_maxima_partida, zona)
        self.record = max(self.record, zona)
        self._nuevo_monstruo()

    # --- Daño ---

    def multiplicador_almas(self) -> float:
        return 1.0 + datos.BONUS_DANO_POR_ALMA * self.almas

    def dps_heroes(self) -> float:
        total = 0.0
        for heroe, nivel, propio in zip(datos.HEROES, self.niveles, self.mult_propio):
            if nivel and heroe.dps_base:
                total += heroe.dps_base * nivel * multiplicador_nivel(nivel) * propio
        return total * self.mult_global * self.multiplicador_almas()

    def dps_total(self) -> float:
        heroes = self.dps_heroes()
        # SUPUESTO: Cid da 1 de daño de clic por nivel, con un mínimo de 1
        cid = max(self.niveles[CID], 1) * self.mult_propio[CID] * self.multiplicador_almas()
        critico = 1 + self.prob_critico * (self.mult_critico - 1)
        return heroes + datos.CLICS_POR_SEGUNDO * (cid + self.clic_por_dps * heroes) * critico

    # --- Compras ---

    def coste(self, indice: int, cantidad: int = 1) -> float:
        r = datos.COSTE_CRECIMIENTO
        nivel = self.niveles[indice]
        if indice == CID:
            return float(sum(((5 + n) if n < 15 else 20) * r ** n for n in range(nivel, nivel + cantidad)))
        return datos.HEROES[indice].coste_base * r ** nivel * (r ** cantidad - 1) / (r - 1)

    def comprar(self, indice: int, cantidad: int = 1) -> bool:
        precio = self.coste(indice, cantidad)
        if precio > self.oro:
            return False
        self.oro -= precio
        self.niveles[indice] += cantidad
        return True

    def mejoras_disponibles(self):
        """(coste, héroe, número) de las mejoras desbloqueadas por nivel y aún sin comprar."""
        return sorted(
            (mejora[1], i, k)
            for i, heroe in enumerate(datos.HEROES)
            for k, mejora in enumerate(heroe.mejoras)
            if self.niveles[i] >= mejora[0] and (i, k) not in self.compradas
        )

    def comprar_mejoras(self) -> int:
        """Como el botón del juego: compra todas las que se puedan pagar, de barata a cara."""
        compradas = 0
        for coste, i, k in self.mejoras_disponibles():
            if coste > self.oro:
                break
            self.oro -= coste
            self.compradas.add((i, k))
            self._aplicar(i, *datos.HEROES[i].mejoras[k][2:])
            compradas += 1
        return compradas

    def _aplicar(self, indice: int, tipo: str, valor: float):
        if tipo == datos.PROPIO:
            self.mult_propio[indice] *= 1 + valor
        elif tipo == datos.GLOBAL:
            self.mult_global *= 1 + valor
        elif tipo == datos.ORO:
            self.mult_oro *= 1 + valor
        elif tipo == datos.CLIC:
            self.clic_por_dps += valor
        elif tipo == datos.PROB_CRITICO:
            self.prob_critico += valor
        elif tipo == datos.MULT_CRITICO:
            self.mult_critico += valor
        elif tipo == datos.ASCENSION:
            self.tiene_ascension = True

    def ganancia_compra(self, indice: int, cantidad: int, dps: float):
        """Daño que sube la compra, contando las mejoras que desbloquea, y lo que cuestan esas mejoras."""
        # _aplicar cambia varios multiplicadores: se guardan todos y se devuelven al acabar
        antes = dict(vars(self), niveles=list(self.niveles), mult_propio=list(self.mult_propio))
        self.niveles[indice] += cantidad
        extra = 0.0
        for k, (nivel, coste, tipo, valor) in enumerate(datos.HEROES[indice].mejoras):
            if (antes["niveles"][indice] < nivel <= self.niveles[indice]
                    and (indice, k) not in self.compradas and tipo != datos.ASCENSION):
                extra += coste
                self._aplicar(indice, tipo, valor)
        ganancia = self.dps_total() - dps
        vars(self).update(antes)
        return ganancia, extra

    def precio_lejano(self) -> float:
        """Más caro que esto no merece la pena ahorrar todavía."""
        return max(self.oro * 10, datos.HEROES[1].coste_base)

    # --- Ascensión ---

    def almas_pendientes(self) -> int:
        return sum(self.niveles) // datos.NIVELES_POR_ALMA + int(self.almas_primales)

    def puede_ascender(self) -> bool:
        return self.tiene_ascension and self.almas_pendientes() > 0

    def ascender(self) -> bool:
        if not self.puede_ascender():
            return False
        self.almas += self.almas_pendientes()
        self.ascensiones += 1
        self._nueva_partida()
        return True

    # --- Avance y combate ---

    def alternar_avance(self):
        """Activado: pasa a la zona siguiente al limpiarla. Desactivado: se queda farmeando."""
        self.avanzar_activado = not self.avanzar_activado
        if self.avanzar_activado and self.zona < self.zona_maxima_partida:
            self._ir_a_zona(self.zona_maxima_partida)

    def luchar(self, segundos: float):
        quedan = segundos
        dps = self.dps_total()
        while quedan > 1e-9:
            necesario = max(self.vida_restante / dps, datos.SEGUNDOS_REAPARICION)
            limite = self.tiempo_jefe if es_jefe(self.zona) else float("inf")
            tramo = min(necesario, limite, quedan)
            quedan -= tramo
            self.segundos += tramo
            if tramo >= necesario - 1e-9:
                self._matar()
                continue
            self.vida_restante = max(self.vida_restante - dps * tramo, 0.0)
            if es_jefe(self.zona):
                self.tiempo_jefe -= tramo
                if self.tiempo_jefe <= 1e-9:
                    self._perder_contra_jefe()

    def _matar(self):
        jefe = es_jefe(self.zona)
        self.oro += oro_monstruo(self.zona) * self.mult_oro
        if jefe:
            self._contar_primal()
        self.muertes_en_zona += 1
        limpia = jefe or self.muertes_en_zona >= datos.MONSTRUOS_POR_ZONA
        if limpia and self.avanzar_activado:
            self._ir_a_zona(self.zona + 1)
        else:
            self._nuevo_monstruo()

    def _contar_primal(self):
        """Cada jefe puede ser primal solo la primera vez que se mata en cada ascensión."""
        zona = self.zona
        if zona < datos.PRIMERA_ZONA_PRIMAL or zona <= self.ultima_zona_primal:
            return
        self.ultima_zona_primal = zona
        almas = math.floor(((zona - 80) / 25) ** 1.3)
        if zona % 100 == 0:
            self.almas_primales += max(almas, 1)
        else:
            self.almas_primales += datos.PROB_PRIMAL * almas

    def _perder_contra_jefe(self):
        # Como en el juego: se apaga el avance y vuelve a la zona anterior
        self.avanzar_activado = False
        self.zona -= 1
        self.muertes_en_zona = 0
        self._nuevo_monstruo()

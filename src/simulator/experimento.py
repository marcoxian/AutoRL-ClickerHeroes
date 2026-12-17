"""
Compara varias formas de entrenar, cada una con varias semillas (una semilla = un agente distinto).

    py -3.13 -m src.simulator.experimento --nombre exp1 --horas 24 --pasos 20000000 --semillas 2
    py -3.13 -m src.simulator.experimento --nombre exp1 --solo-resumen

Variantes:
    base        como hasta ahora: solo premia batir el récord
    curiosidad  + premio pequeño por situaciones nuevas (RND)
    almas       la mitad de las partidas empiezan con algunas almas
    las_dos     curiosidad y almas a la vez
    potencial   + premio con potencial por las almas guardadas (pista inmediata al ascender)
    lambda      gae_lambda 0,995: une cada acción con lo que pasa mucho después
    pot_lambda  potencial y lambda a la vez
    tiempo      descuento por tiempo de juego (vida media de 30 horas) en vez de por decisión
    desde_reglas  la mitad de las partidas empiezan desde una foto de una partida de las reglas
    tiempo_reglas  las dos a la vez
    imitacion   empieza copiando al jugador de reglas y sigue con refuerzo y desde_reglas
                (los ejemplos de las reglas se recogen una vez, antes de lanzar los agentes)

Cada agente guarda copias de su modelo durante el entrenamiento; el resumen dice también cuál jugó mejor.

Cada agente se entrena en su propio proceso (entrenar.py) y deja su carpeta en
logs/simulador/<nombre>/<variante>_s<semilla>/ con su registro en entrenamiento.log.
Si un agente ya terminó (tiene resultado.json), no se repite: se puede parar y volver a lanzar.
Al final escribe logs/simulador/<nombre>/resumen.md.
"""
import argparse
import json
import os
import subprocess
import sys
import time

PROYECTO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VARIANTES = {
    "base": [],
    "curiosidad": ["--curiosidad", "0.02"],
    "almas": ["--almas-inicio", "60"],
    "las_dos": ["--curiosidad", "0.02", "--almas-inicio", "60"],
    "potencial": ["--premio-almas", "2"],
    "lambda": ["--gae-lambda", "0.995"],
    "pot_lambda": ["--premio-almas", "2", "--gae-lambda", "0.995"],
    "tiempo": ["--vida-media", "30"],
    "desde_reglas": ["--desde-reglas"],
    "tiempo_reglas": ["--vida-media", "30", "--desde-reglas"],
    "imitacion": ["--imitar", "--desde-reglas"],
}


def _media(valores):
    return sum(valores) / len(valores) if valores else float("nan")


def _mejor_copia(nombre: str, resultado: dict) -> str:
    mejor = max(resultado["copias"], key=lambda c: c["record_medio"])
    return (f"{nombre.rsplit('_s', 1)[1]}: {mejor['record_medio']:.0f} a los {mejor['pasos'] / 1e6:g} M "
            f"({mejor['ascensiones']:.1f} asc.)")


def resumen(carpeta: str) -> str:
    """Tabla con la nota de cada variante (media de sus agentes)."""
    filas, reglas = {}, None
    for nombre in sorted(os.listdir(carpeta)):
        ruta = os.path.join(carpeta, nombre, "resultado.json")
        if not os.path.exists(ruta):
            continue
        with open(ruta, encoding="utf-8") as f:
            r = json.load(f)
        reglas = r["reglas"]
        variante = nombre.rsplit("_s", 1)[0]
        filas.setdefault(variante, []).append((nombre, r))

    lineas = ["| Variante | Agentes | Récord medio | Mejor | Ascensiones de media | Cada agente (récord medio) "
              "| Mejor copia de cada agente |",
              "|---|---|---|---|---|---|---|"]
    for variante, agentes in filas.items():
        records = [x for _, r in agentes for x in r["records"]]
        ascensiones = [x for _, r in agentes for x in r["ascensiones"]]
        cada = ", ".join(f"{n.rsplit('_s', 1)[1]}: {_media(r['records']):.0f}" for n, r in agentes)
        copias = ", ".join(_mejor_copia(n, r) for n, r in agentes if r.get("copias")) or "-"
        lineas.append(f"| {variante} | {len(agentes)} | {_media(records):.1f} | {max(records)} | "
                      f"{_media(ascensiones):.1f} | {cada} | {copias} |")
    if reglas is not None:
        lineas.append(f"\nJugador de reglas: zona {reglas}.")
        lineas.append("\nLa mejor copia se elige con las mismas 5 partidas con las que se mide: sale algo optimista.")
    return "\n".join(lineas)


def main(argumentos=None):
    parser = argparse.ArgumentParser(description="Comparar variantes de entrenamiento con varios agentes.")
    parser.add_argument("--nombre", default="experimento")
    parser.add_argument("--variantes", nargs="+", default=["base", "curiosidad", "almas"], choices=VARIANTES)
    parser.add_argument("--semillas", type=int, default=2, help="agentes por variante")
    parser.add_argument("--horas", type=float, default=24.0)
    parser.add_argument("--pasos", type=int, default=20_000_000)
    parser.add_argument("--gamma", type=float, default=0.9995)
    parser.add_argument("--entornos", type=int, default=8, help="partidas a la vez en cada agente")
    parser.add_argument("--copias-cada", type=int, default=4_000_000, help="copia del modelo cada N decisiones")
    parser.add_argument("--a-la-vez", type=int, default=2, help="agentes entrenando a la vez")
    parser.add_argument("--solo-resumen", action="store_true")
    parser.add_argument("--carpeta", default=os.path.join("logs", "simulador"))
    args = parser.parse_args(argumentos)

    carpeta = os.path.abspath(os.path.join(args.carpeta, args.nombre))
    os.makedirs(carpeta, exist_ok=True)
    pendientes = []
    for variante in ([] if args.solo_resumen else args.variantes):
        for semilla in range(args.semillas):
            agente = f"{variante}_s{semilla}"
            ruta = os.path.join(carpeta, agente)
            if os.path.exists(os.path.join(ruta, "resultado.json")):
                continue
            if os.path.exists(os.path.join(ruta, "modelo.zip")):
                print(f"{agente}: quedó a medias; bórralo o sigue a mano con entrenar.py --seguir. Se salta.")
                continue
            orden = [sys.executable, "-m", "src.simulator.entrenar", "--nombre", agente, "--carpeta", carpeta,
                     "--horas", str(args.horas), "--pasos", str(args.pasos), "--gamma", str(args.gamma),
                     "--entornos", str(args.entornos), "--semilla", str(semilla),
                     "--copias-cada", str(args.copias_cada)] + VARIANTES[variante]
            pendientes.append((agente, orden))

    if any("--imitar" in orden for _, orden in pendientes):
        # Una vez para todos: si cada agente los recogiera a la vez, se pisarían
        from src.simulator import imitacion
        imitacion.preparar(imitacion.ruta_ejemplos(carpeta, args.horas), args.horas)

    en_marcha = []
    inicio = time.time()
    while pendientes or en_marcha:
        while pendientes and len(en_marcha) < args.a_la_vez:
            agente, orden = pendientes.pop(0)
            os.makedirs(os.path.join(carpeta, agente), exist_ok=True)
            registro = open(os.path.join(carpeta, agente, "entrenamiento.log"), "w", encoding="utf-8")
            print(f"[{(time.time() - inicio) / 60:5.0f} min] empieza {agente}", flush=True)
            en_marcha.append((agente, subprocess.Popen(orden, stdout=registro, stderr=subprocess.STDOUT,
                                                      cwd=PROYECTO), registro))
        time.sleep(5)
        for tarea in list(en_marcha):
            agente, proceso, registro = tarea
            if proceso.poll() is not None:
                registro.close()
                en_marcha.remove(tarea)
                estado = "termina" if proceso.returncode == 0 else f"FALLA (código {proceso.returncode})"
                print(f"[{(time.time() - inicio) / 60:5.0f} min] {estado} {agente}", flush=True)

    tabla = resumen(carpeta)
    with open(os.path.join(carpeta, "resumen.md"), "w", encoding="utf-8") as f:
        f.write(f"# {args.nombre}\n\n{tabla}\n")
    print(tabla)


if __name__ == "__main__":
    main()

import importlib.util
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gymnasium.utils.env_checker import check_env

from src.simulator import datos, diario, entorno, reglas
from src.simulator.juego import Juego, multiplicador_nivel, oro_monstruo, vida_monstruo


class TestJuego(unittest.TestCase):
    def test_matar_diez_monstruos_avanza_de_zona(self):
        j = Juego()
        j.niveles[1] = 100
        j.luchar(1.0)  # 10 monstruos por segundo como máximo
        self.assertEqual(j.zona, 2)
        self.assertGreater(j.oro, 0)

    def test_dano_se_acumula_entre_tramos(self):
        j = Juego()  # 5 de daño por segundo contra 10 de vida
        j.luchar(1.0)
        self.assertEqual(j.oro, 0)
        j.luchar(1.0)
        self.assertGreater(j.oro, 0)

    def test_perder_contra_jefe_apaga_el_avance(self):
        j = Juego()
        j._ir_a_zona(5)
        j.luchar(datos.JEFE_SEGUNDOS + 1)
        self.assertEqual(j.zona, 4)
        self.assertFalse(j.avanzar_activado)
        j.alternar_avance()
        self.assertEqual(j.zona, 5)
        self.assertEqual(j.vida_restante, vida_monstruo(5))

    def test_comprar_cobra_y_sin_oro_no_compra(self):
        j = Juego()
        self.assertFalse(j.comprar(1))
        j.oro = j.coste(1, 10)
        self.assertTrue(j.comprar(1, 10))
        self.assertEqual(j.niveles[1], 10)
        self.assertAlmostEqual(j.oro, 0, places=6)

    def test_ascender_da_almas_y_conserva_el_record(self):
        j = Juego()
        self.assertFalse(j.ascender())
        j._ir_a_zona(40)
        j.niveles[1] = datos.NIVELES_POR_ALMA
        self.assertFalse(j.ascender())  # falta la mejora ASCENSION de Amenhotep
        j.tiene_ascension = True
        self.assertTrue(j.ascender())
        self.assertEqual((j.almas, j.zona, j.record, sum(j.niveles)), (1, 1, 40, 0))


    def test_formulas_de_la_wiki(self):
        self.assertEqual((vida_monstruo(1), oro_monstruo(5)), (10, 80))  # zona 5 es jefe: 8 de oro x10
        self.assertAlmostEqual(oro_monstruo(140) / 10, 4.717e28, delta=0.01e28)
        self.assertEqual([multiplicador_nivel(n) for n in (199, 200, 225)], [1, 4, 16])
        self.assertEqual(multiplicador_nivel(1000), 4.0 ** 32 * 10)
        j = Juego()
        j.niveles[1] = 1
        self.assertEqual(j.dps_heroes(), 5)
        self.assertAlmostEqual(j.coste(1), 50 * 1.07)

    def test_zona_31_como_en_el_juego(self):
        # Medido el 2026-12-12: vida 5,128K; monedas de 177K (x5), 221K (x4) o 295K (x3)
        self.assertEqual(int(vida_monstruo(31) / 1000), 5128)
        oro = oro_monstruo(31) / (1 + datos.PROB_COFRE * (datos.ORO_COFRE - 1))
        self.assertEqual([int(oro / monedas / 1000) for monedas in (5, 4, 3)], [177, 221, 295])

    def test_mejoras_multiplican_el_dano(self):
        j = Juego()
        j.niveles[1], j.oro = 75, 46_750
        self.assertEqual(j.comprar_mejoras(), 4)
        self.assertEqual(j.dps_heroes(), 5 * 75 * 20)  # +1900 % como dice la wiki
        self.assertEqual(j.oro, 0)

    def test_el_mismo_jefe_no_da_almas_dos_veces(self):
        j = Juego()
        j.avanzar_activado = False
        j.zona = 100
        j._matar()
        j._matar()
        self.assertEqual(j.almas_pendientes(), 1)


class TestEntorno(unittest.TestCase):
    def test_cumple_la_api_de_gymnasium(self):
        check_env(entorno.ClickerSimEnv(horas_de_juego=0.1), skip_render_check=True)

    def test_solo_premia_batir_el_record(self):
        env = entorno.ClickerSimEnv()
        env.reset()
        env.juego.niveles[1] = 100
        _, premio, *_ = env.step(entorno.LUCHAR_CORTO)
        self.assertEqual(premio, 1.0)
        env.juego.zona = 1  # repetir una zona ya alcanzada no paga
        _, premio, *_ = env.step(entorno.LUCHAR_CORTO)
        self.assertEqual(premio, 0.0)

    def test_almas_al_inicio_solo_en_parte_de_las_partidas(self):
        env = entorno.ClickerSimEnv(horas_de_juego=0.1, almas_inicio=60)
        env.reset(seed=1)
        iniciales = [env.reset()[1]["almas_inicio"] for _ in range(200)]
        self.assertTrue(0 in iniciales and max(iniciales) <= 60)
        self.assertTrue(40 < sum(1 for a in iniciales if a) < 160)
        self.assertEqual(env.juego.almas, iniciales[-1])
        self.assertEqual(entorno.ClickerSimEnv().reset(seed=1)[1]["almas_inicio"], 0)

    def test_termina_al_agotar_el_tiempo(self):
        env = entorno.ClickerSimEnv(horas_de_juego=60 / 3600)
        env.reset()
        env.step(entorno.LUCHAR_LARGO)
        _, _, terminado, _, info = env.step(entorno.LUCHAR_LARGO)
        self.assertTrue(terminado)
        self.assertAlmostEqual(info["horas"], 60 / 3600)

    def test_ve_el_dano_por_moneda_de_cada_compra(self):
        env = entorno.ClickerSimEnv()
        env.reset()
        env.juego.oro = 50
        valores = env._observar()[2 * entorno.N:5 * entorno.N]
        self.assertEqual(valores[entorno.N], 1.0)                  # ahorrar para Cid +10 (desbloquea una mejora)
        self.assertEqual(valores[entorno.N - 1], 0.0)              # Frostleaf queda demasiado lejos
        self.assertEqual(sum(env.juego.niveles), 0)

    def test_premio_con_potencial_por_almas(self):
        env = entorno.ClickerSimEnv(premio_almas=2.0, gamma=0.9)
        env.reset()
        j = env.juego
        j.almas, j.tiene_ascension = 9, True
        j.niveles[1] = 3 * datos.NIVELES_POR_ALMA
        _, premio, *_ = env.step(entorno.ALTERNAR_AVANCE)      # sin cambiar almas: pierde un poco cada decisión
        self.assertAlmostEqual(premio, (0.9 - 1) * 2 * math.log(10))
        _, premio, *_ = env.step(entorno.ASCENDER)              # 9 -> 12 almas: pista inmediata
        self.assertAlmostEqual(premio, 0.9 * 2 * math.log(13) - 2 * math.log(10))
        self.assertGreater(premio, 0)
        _, premio, *_ = entorno.ClickerSimEnv(gamma=0.9).step(entorno.ALTERNAR_AVANCE)
        self.assertEqual(premio, 0.0)                           # sin la opción, nada cambia

    def test_el_potencial_vale_cero_al_acabar(self):
        env = entorno.ClickerSimEnv(horas_de_juego=60 / 3600, premio_almas=2.0, gamma=0.9)
        env.reset()
        env.juego.almas = 9
        env.step(entorno.LUCHAR_LARGO)
        record_antes = env.juego.record
        _, premio, terminado, _, info = env.step(entorno.LUCHAR_LARGO)
        self.assertTrue(terminado)
        self.assertAlmostEqual(premio, info["record"] - record_antes - 2 * math.log(10))

    def test_luchar_cinco_minutos(self):
        env = entorno.ClickerSimEnv()
        env.reset()
        _, _, _, _, info = env.step(entorno.LUCHAR_MUY_LARGO)
        self.assertAlmostEqual(info["horas"], 300 / 3600)

    def test_descuento_por_tiempo_de_juego(self):
        env = entorno.ClickerSimEnv(vida_media_horas=1.0)
        env.reset()
        _, _, _, _, corto = env.step(entorno.LUCHAR_LARGO)
        _, _, _, _, largo = env.step(entorno.LUCHAR_MUY_LARGO)
        _, _, _, _, avance = env.step(entorno.ALTERNAR_AVANCE)   # no gasta tiempo: cuenta 1 segundo
        self.assertAlmostEqual(corto["gamma"], 0.5 ** (30 / 3600))
        self.assertAlmostEqual(math.log(largo["gamma"]), 10 * math.log(corto["gamma"]))
        self.assertAlmostEqual(avance["gamma"], 0.5 ** (1 / 3600))
        # Sin vida media, el gamma es el de siempre
        env = entorno.ClickerSimEnv(gamma=0.99)
        env.reset()
        self.assertEqual(env.step(entorno.LUCHAR_MUY_LARGO)[4]["gamma"], 0.99)

    def test_partidas_desde_fotos_de_las_reglas(self):
        fotos = entorno.fotos_de_reglas(2.0)
        self.assertEqual([f.segundos // 1800 for f in fotos], [1, 2, 3])
        self.assertIs(entorno.fotos_de_reglas(2.0), fotos)        # se calcula una sola vez
        env = entorno.ClickerSimEnv(horas_de_juego=2.0, desde_reglas=True)
        inicios = [round(env.reset(seed=s)[1]["desde_reglas"], 1) for s in range(40)]
        self.assertTrue(0 < inicios.count(0.0) < 40)
        self.assertTrue(set(inicios) <= {0.0, 0.5, 1.0, 1.5}, set(inicios))
        env.reset(seed=next(s for s, h in enumerate(inicios) if h > 0))
        self.assertIsNot(env.juego, fotos[0])
        self.assertGreater(env.juego.segundos, 0)
        segundos_foto = [f.segundos for f in fotos]
        for _ in range(5):
            env.step(entorno.LUCHAR_MUY_LARGO)
        self.assertEqual([f.segundos for f in fotos], segundos_foto)   # jugar no estropea las fotos


class TestReglasYDiario(unittest.TestCase):
    def test_no_ahorran_para_siempre(self):
        env = entorno.ClickerSimEnv()
        env.reset()
        jugador = reglas.JugadorDeReglas(paciencia_minutos=30)
        env.juego.oro = 50
        self.assertEqual(jugador(env), entorno.LUCHAR_CORTO)      # ahorran para Cid +10
        env.juego.segundos = 31 * 60
        accion = jugador(env)                                     # se cansan: compran algo que puedan pagar
        self.assertLess(accion, entorno.COMPRAR_MEJORAS)
        self.assertLessEqual(env.juego.coste(accion % entorno.N, entorno.CANTIDADES[accion // entorno.N]), 50)

    def test_probar_una_compra_no_cambia_el_juego(self):
        j = Juego()
        j.niveles[16] = 9  # King Midas: su primera mejora da oro
        antes = (list(j.niveles), j.mult_oro, j.mult_global, list(j.mult_propio))
        _, extra = j.ganancia_compra(16, 1, j.dps_total())
        self.assertGreater(extra, 0)
        self.assertEqual((j.niveles, j.mult_oro, j.mult_global, j.mult_propio), antes)

    def test_las_reglas_avanzan_y_quedan_en_el_diario(self):
        env = entorno.ClickerSimEnv(horas_de_juego=0.5)
        info, lineas = diario.jugar(env, reglas.JugadorDeReglas())
        self.assertGreaterEqual(info["record"], 25)
        self.assertIn(f"Récord: zona {info['record']}", lineas[0])
        self.assertTrue(any("récord: zona 25" in linea for linea in lineas))


class TestCuriosidad(unittest.TestCase):
    def setUp(self):
        from stable_baselines3.common.vec_env import DummyVecEnv
        from src.simulator.curiosidad import Curiosidad
        self.env = Curiosidad(DummyVecEnv([lambda: entorno.ClickerSimEnv(horas_de_juego=0.1)] * 2), coef=0.5, cada=4)

    def test_premio_extra_nunca_negativo_y_guarda_el_del_juego(self):
        self.env.reset()
        for _ in range(20):
            self.env.step_async([entorno.LUCHAR_CORTO] * 2)
            _, premios, _, infos = self.env.step_wait()
            for premio, info in zip(premios, infos):
                self.assertGreaterEqual(premio, info["premio_juego"])

    def test_lo_repetido_deja_de_ser_nuevo(self):
        obs = self.env.reset()
        self.env.stats_obs.update(obs[:, :-1].astype("float64"))
        self.env.stats_obs.update(obs[:, :-1].astype("float64") + 1)
        rara = obs.copy()
        rara[:, :-1] += 3
        for _ in range(300):
            self.env.memoria = [obs] * 8
            self.env._entrenar_aprendiz()
        self.assertLess(self.env.errores(obs).mean() * 10, self.env.errores(rara).mean())
        self.env.error_media, self.env.error_var = float(self.env.errores(obs).mean()), 1e-6
        self.assertEqual(self.env.novedad(obs, actualizar=False).max(), 0.0)
        self.assertGreater(self.env.novedad(rara, actualizar=False).min(), 0.0)

    def test_guardar_y_cargar_da_lo_mismo(self):
        from stable_baselines3.common.vec_env import DummyVecEnv
        from src.simulator.curiosidad import Curiosidad
        obs = self.env.reset()
        self.env.stats_obs.update(obs[:, :-1].astype("float64"))
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = os.path.join(carpeta, "c.pt")
            self.env.guardar(ruta)
            otra = Curiosidad(DummyVecEnv([lambda: entorno.ClickerSimEnv()]), semilla=7)
            otra.cargar(ruta)
        self.assertTrue((otra.errores(obs) == self.env.errores(obs)).all())


@unittest.skipUnless(importlib.util.find_spec("sb3_contrib"), "falta sb3-contrib")
class TestDescuento(unittest.TestCase):
    def _buffer(self, gamma):
        import numpy as np
        from gymnasium import spaces
        from src.simulator.descuento import BufferConTiempo
        buffer = BufferConTiempo(4, spaces.Box(-1, 1, (1,)), spaces.Discrete(2), device="cpu",
                                 gamma=gamma, gae_lambda=0.9, n_envs=2)
        buffer.rewards[:] = np.arange(8).reshape(4, 2)
        buffer.values[:] = 0.5
        buffer.episode_starts[:] = [[1, 1], [0, 0], [0, 1], [0, 0]]
        return buffer

    def test_con_gamma_fijo_da_lo_mismo_que_sb3(self):
        import numpy as np
        import torch
        from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
        nuevo = self._buffer(0.9)
        viejo = self._buffer(0.9)
        MaskableRolloutBuffer.compute_returns_and_advantage(viejo, torch.ones(2), np.array([0, 1]))
        nuevo.compute_returns_and_advantage(torch.ones(2), np.array([0, 1]))
        np.testing.assert_allclose(nuevo.advantages, viejo.advantages)

    def test_usa_el_gamma_de_cada_paso(self):
        import numpy as np
        import torch
        buffer = self._buffer(0.9)
        buffer.gammas[2, 0] = 0.0        # el paso 2 no mira al futuro
        buffer.compute_returns_and_advantage(torch.ones(2), np.array([0, 0]))
        self.assertAlmostEqual(buffer.advantages[2, 0], buffer.rewards[2, 0] - 0.5)


class TestEntrenamiento(unittest.TestCase):
    def test_entrena_y_guarda_modelo_y_diarios(self):
        from src.simulator import entrenar
        with tempfile.TemporaryDirectory() as carpeta:
            entrenar.main(["--nombre", "x", "--horas", "0.02", "--pasos", "1024",
                           "--entornos", "1", "--carpeta", carpeta])
            for archivo in ("modelo.zip", "partidas.csv", "diario_ia.txt", "diario_reglas.txt", "resultado.json"):
                self.assertTrue(os.path.exists(os.path.join(carpeta, "x", archivo)), archivo)

    def test_curiosidad_y_almas_se_guardan_y_se_siguen(self):
        import json
        from src.simulator import entrenar
        with tempfile.TemporaryDirectory() as carpeta:
            base = ["--nombre", "x", "--pasos", "1024", "--entornos", "1", "--carpeta", carpeta]
            entrenar.main(base + ["--horas", "0.02", "--curiosidad", "0.1", "--almas-inicio", "5",
                                  "--premio-almas", "2", "--gae-lambda", "0.99", "--gamma", "0.995"])
            self.assertTrue(os.path.exists(os.path.join(carpeta, "x", "curiosidad.pt")))
            entrenar.main(base + ["--seguir"])
            with open(os.path.join(carpeta, "x", "config.json"), encoding="utf-8") as f:
                config = json.load(f)
            self.assertEqual((config["horas"], config["curiosidad"], config["almas_inicio"], config["premio_almas"],
                              config["gae_lambda"], config["gamma"]), (0.02, 0.1, 5, 2.0, 0.99, 0.995))
            modelo = entrenar.MaskablePPO.load(os.path.join(carpeta, "x", "modelo.zip"), device="cpu")
            self.assertEqual((modelo.gamma, modelo.gae_lambda), (0.995, 0.99))
            with open(os.path.join(carpeta, "x", "partidas.csv"), encoding="utf-8") as f:
                self.assertEqual(f.readline().strip(), ",".join(entrenar.COLUMNAS))

    def test_guarda_copias_y_las_evalua(self):
        import json
        from src.simulator import entrenar
        with tempfile.TemporaryDirectory() as carpeta:
            entrenar.main(["--nombre", "x", "--horas", "0.02", "--pasos", "1024", "--entornos", "1",
                           "--copias-cada", "512", "--carpeta", carpeta])
            copias = sorted(os.listdir(os.path.join(carpeta, "x", "copias")))
            self.assertEqual(copias, ["modelo_1024.zip", "modelo_512.zip"])
            with open(os.path.join(carpeta, "x", "resultado.json"), encoding="utf-8") as f:
                self.assertEqual([c["pasos"] for c in json.load(f)["copias"]], [512, 1024])
            self.assertTrue(os.path.exists(os.path.join(carpeta, "x", "copias.csv")))

    def test_csv_antiguo_gana_la_columna_nueva(self):
        from src.simulator import entrenar
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = os.path.join(carpeta, "partidas.csv")
            with open(ruta, "w", encoding="utf-8") as f:
                f.write("pasos,record,ascensiones,almas,horas\n10,95,0,0,24.0\n")
            entrenar._preparar_csv(ruta)
            with open(ruta, encoding="utf-8") as f:
                self.assertEqual(f.read().split(), [",".join(entrenar.COLUMNAS), "10,95,0,0,24.0,0,0"])

    def test_tiempo_y_desde_reglas_se_guardan_y_se_siguen(self):
        import json
        from src.simulator import entrenar
        from src.simulator.descuento import BufferConTiempo, gamma_por_segundo
        with tempfile.TemporaryDirectory() as carpeta:
            base = ["--nombre", "x", "--pasos", "1024", "--entornos", "2", "--carpeta", carpeta,
                    "--copias-cada", "0"]
            entrenar.main(base + ["--horas", "1", "--vida-media", "30", "--desde-reglas"])
            entrenar.main(base + ["--seguir"])
            with open(os.path.join(carpeta, "x", "config.json"), encoding="utf-8") as f:
                config = json.load(f)
            self.assertEqual((config["vida_media"], config["desde_reglas"]), (30.0, True))
            modelo = entrenar.MaskablePPO.load(os.path.join(carpeta, "x", "modelo.zip"), device="cpu")
            self.assertAlmostEqual(modelo.gamma, gamma_por_segundo(30))
            self.assertIs(modelo.rollout_buffer_class, BufferConTiempo)


class TestImitacion(unittest.TestCase):
    def test_recoge_ejemplos_validos_y_azar_sin_copiar(self):
        from src.simulator import imitacion
        e = imitacion.recoger(0.5, partidas=2, azar=0.2, procesos=1)
        n = len(e["acciones"])
        self.assertEqual({len(e[k]) for k in ("obs", "mascaras", "premios", "copiar", "partida")}, {n})
        self.assertEqual(set(e["partida"]), {0, 1})
        self.assertTrue(e["mascaras"][range(n), e["acciones"]].all())        # nunca una acción prohibida
        self.assertTrue(0.7 < e["copiar"].mean() < 0.9, e["copiar"].mean())
        al_azar = e["acciones"][~e["copiar"]]
        self.assertFalse(set(al_azar) & set(imitacion.NO_AL_AZAR))
        self.assertEqual(e["records"].tolist(), [1 + sum(e["premios"][e["partida"] == p]) for p in (0, 1)])

    def test_retornos_no_mezclan_partidas(self):
        from src.simulator import imitacion
        r = imitacion.retornos([1, 0, 2, 5, 1], [0, 0, 0, 1, 1], 0.5)
        self.assertEqual(r.tolist(), [1.5, 1.0, 2.0, 5.5, 1.0])

    def test_la_copia_aprende_las_acciones_de_las_reglas(self):
        from src.simulator import entrenar, imitacion
        e = imitacion.recoger(0.5, partidas=2, azar=0.1, procesos=1)
        env = entorno.ClickerSimEnv(horas_de_juego=0.5)
        modelo = entrenar.MaskablePPO("MlpPolicy", env, gamma=0.999, policy_kwargs=dict(net_arch=[128, 128]),
                                      seed=0, device="cpu")
        idx = e["copiar"]
        antes = imitacion.medir(modelo.policy, *(entrenar.torch.as_tensor(x[idx]) for x in (
            e["obs"], e["acciones"], e["mascaras"],
            imitacion.retornos(e["premios"], e["partida"], 0.999))))
        despues = imitacion.copiar(modelo, e, epocas=8)
        self.assertGreater(despues["aciertos"], 0.5)
        self.assertGreater(despues["aciertos"], antes["aciertos"] + 0.2)
        self.assertLess(despues["error_critico"], antes["error_critico"])

    def test_entrenar_con_imitar_guarda_ejemplos_y_la_copia(self):
        import json
        from src.simulator import entrenar
        with tempfile.TemporaryDirectory() as carpeta:
            base = ["--nombre", "x", "--pasos", "512", "--entornos", "1", "--carpeta", carpeta,
                    "--copias-cada", "0"]
            entrenar.main(base + ["--horas", "0.05", "--imitar", "--partidas-imitar", "2"])
            self.assertTrue(os.path.exists(os.path.join(carpeta, "ejemplos_0.05h.npz")))
            with open(os.path.join(carpeta, "x", "imitacion.json"), encoding="utf-8") as f:
                self.assertEqual(len(json.load(f)["records"]), 3)
            entrenar.main(base + ["--seguir"])
            with open(os.path.join(carpeta, "x", "config.json"), encoding="utf-8") as f:
                self.assertTrue(json.load(f)["imitar"])


@unittest.skipUnless(importlib.util.find_spec("sb3_contrib"), "falta sb3-contrib")
class TestExperimento(unittest.TestCase):
    def test_entrena_agentes_y_hace_el_resumen(self):
        from src.simulator import experimento
        with tempfile.TemporaryDirectory() as carpeta:
            experimento.main(["--nombre", "e", "--carpeta", carpeta, "--variantes", "base", "curiosidad",
                              "--semillas", "1", "--horas", "0.02", "--pasos", "512", "--entornos", "1",
                              "--copias-cada", "256"])
            with open(os.path.join(carpeta, "e", "resumen.md"), encoding="utf-8") as f:
                texto = f.read()
            self.assertIn("| base | 1 |", texto)
            self.assertIn("| curiosidad | 1 |", texto)
            self.assertRegex(texto, r"\| 0: \d+ a los [\d.]+ M")                # mejor copia del agente
            self.assertIn("Jugador de reglas", texto)


if __name__ == "__main__":
    unittest.main()

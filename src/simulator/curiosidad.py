"""
Curiosidad (RND, "Random Network Distillation"): un premio extra por llegar a situaciones nuevas.

Dos redes pequeñas miran la misma situación. Una (el objetivo) es fija y al azar. La otra (el aprendiz)
intenta dar la misma salida. Donde el aprendiz se equivoca mucho, la situación es nueva y se da premio.
Al repetir situaciones, el aprendiz aprende y el premio se apaga solo.

Solo se premia lo que es más nuevo de lo normal (error por encima de la media). Si no, compensaría dar
vueltas con acciones gratis (cambiar el avance, compras sueltas) solo para cobrar premio.
No se mira el tiempo que queda: si no, cada segundo sería "nuevo".
"""
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecEnvWrapper

TOPE = 5.0          # premio máximo por paso, antes de multiplicar por el coeficiente


def _red(entrada: int, salida: int = 64) -> nn.Module:
    return nn.Sequential(nn.Linear(entrada, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, salida))


class Curiosidad(VecEnvWrapper):
    """Suma `coef` x novedad al premio del juego. El premio original queda en info["premio_juego"]."""

    def __init__(self, venv, coef: float = 0.02, cada: int = 64, semilla: int = 0, ignorar_ultimas: int = 1):
        super().__init__(venv)
        self.coef = coef
        self.cada = cada                                  # pasos entre entrenamientos del aprendiz
        self.columnas = venv.observation_space.shape[0] - ignorar_ultimas
        torch.manual_seed(semilla)
        self.objetivo = _red(self.columnas)
        self.aprendiz = _red(self.columnas)
        for p in self.objetivo.parameters():
            p.requires_grad_(False)
        self.optimizador = torch.optim.Adam(self.aprendiz.parameters(), lr=1e-4)
        self.stats_obs = RunningMeanStd(shape=(self.columnas,))
        # Media y varianza del error que se olvidan poco a poco: el error baja según aprende el aprendiz
        self.error_media, self.error_var = None, 1.0
        self.memoria = []
        self.pasos = 0
        self.ultimo_premio_medio = 0.0

    def reset(self):
        return self.venv.reset()

    def _normalizar(self, obs: np.ndarray) -> torch.Tensor:
        z = (obs[:, :self.columnas] - self.stats_obs.mean) / np.sqrt(self.stats_obs.var + 1e-8)
        return torch.as_tensor(np.clip(z, -5, 5), dtype=torch.float32)

    def errores(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = self._normalizar(obs)
            return ((self.aprendiz(x) - self.objetivo(x)) ** 2).mean(dim=1).numpy()

    def novedad(self, obs: np.ndarray, actualizar: bool = True) -> np.ndarray:
        """Premio de curiosidad (0 a TOPE) para un lote de observaciones."""
        error = self.errores(obs)
        if self.error_media is None:
            self.error_media, self.error_var = float(error.mean()), float(error.var()) + 1e-8
        premio = np.clip((error - self.error_media) / np.sqrt(self.error_var), 0.0, TOPE)
        if actualizar:
            olvido = 0.01
            self.error_media += olvido * (float(error.mean()) - self.error_media)
            self.error_var += olvido * (float(((error - self.error_media) ** 2).mean()) - self.error_var)
        return premio

    def step_wait(self):
        obs, premios, fines, infos = self.venv.step_wait()
        # En las partidas que acaban, obs ya es la de la partida siguiente: se mira la última de verdad
        vistas = obs.copy()
        for i, fin in enumerate(fines):
            if fin and "terminal_observation" in infos[i]:
                vistas[i] = infos[i]["terminal_observation"]
        self.stats_obs.update(vistas[:, :self.columnas].astype(np.float64))
        extra = self.novedad(vistas)
        for info, premio in zip(infos, premios):
            info["premio_juego"] = float(premio)
        self.memoria.append(vistas)
        self.pasos += 1
        if self.pasos % self.cada == 0:
            self._entrenar_aprendiz()
        self.ultimo_premio_medio = float(extra.mean())
        return obs, premios + self.coef * extra.astype(np.float32), fines, infos

    def _entrenar_aprendiz(self):
        datos = self._normalizar(np.concatenate(self.memoria))
        self.memoria = []
        orden = torch.randperm(len(datos))
        for inicio in range(0, len(datos), 256):
            x = datos[orden[inicio:inicio + 256]]
            perdida = ((self.aprendiz(x) - self.objetivo(x)) ** 2).mean()
            self.optimizador.zero_grad()
            perdida.backward()
            self.optimizador.step()

    # --- Guardar y seguir otro día ---

    def guardar(self, ruta: str):
        torch.save({
            "objetivo": self.objetivo.state_dict(), "aprendiz": self.aprendiz.state_dict(),
            "optimizador": self.optimizador.state_dict(),
            "obs": (self.stats_obs.mean, self.stats_obs.var, self.stats_obs.count),
            "error": (self.error_media, self.error_var), "coef": self.coef,
        }, ruta)

    def cargar(self, ruta: str):
        estado = torch.load(ruta, weights_only=False)
        self.objetivo.load_state_dict(estado["objetivo"])
        self.aprendiz.load_state_dict(estado["aprendiz"])
        self.optimizador.load_state_dict(estado["optimizador"])
        self.stats_obs.mean, self.stats_obs.var, self.stats_obs.count = estado["obs"]
        self.error_media, self.error_var = estado["error"]

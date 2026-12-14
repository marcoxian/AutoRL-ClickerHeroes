"""
Descuento por tiempo de juego para MaskablePPO ("semi-MDP").

MaskablePPO descuenta igual cada decisión (un solo `gamma`). Aquí cada paso tiene su propio `gamma`, el que
el entorno pone en `info["gamma"]` (0,5 elevado a segundos de juego / vida media). Hacen falta dos piezas:

- `BufferConTiempo`: guarda el `gamma` de cada paso y lo usa al calcular las ventajas (GAE).
- `ApuntarDescuento`: un callback que copia `info["gamma"]` en el buffer justo antes de que se guarde el paso.

El `gamma` del modelo debe ser el de 1 segundo: solo se usa al cortar una partida por número de decisiones
(para estimar lo que faltaba), y ahí el error es muy pequeño.
"""
import numpy as np
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback


def gamma_por_segundo(vida_media_horas: float) -> float:
    return 0.5 ** (1.0 / (vida_media_horas * 3600))


class BufferConTiempo(MaskableRolloutBuffer):
    def reset(self) -> None:
        super().reset()
        self.gammas = np.full((self.buffer_size, self.n_envs), self.gamma, dtype=np.float64)

    def compute_returns_and_advantage(self, last_values, dones: np.ndarray) -> None:
        """Igual que en Stable-Baselines3, pero con el `gamma` de cada paso en vez de uno fijo."""
        last_values = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            gamma = self.gammas[step]
            delta = self.rewards[step] + gamma * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values


class ApuntarDescuento(BaseCallback):
    """Se llama después de cada paso de las partidas y antes de que MaskablePPO lo guarde en el buffer."""

    def _on_step(self) -> bool:
        buffer = self.model.rollout_buffer
        if isinstance(buffer, BufferConTiempo):
            buffer.gammas[buffer.pos] = [info.get("gamma", buffer.gamma) for info in self.locals["infos"]]
        return True

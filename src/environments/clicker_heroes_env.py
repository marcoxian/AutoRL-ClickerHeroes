from typing import Dict, List, Tuple, Optional, Any
import time
import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np




from src.utils.screen_capture import ScreenCapture
from src.utils.input_controller import InputController
from src.utils.reward_extractor import RewardExtractor
from src.utils.smart_vision import SmartVisionController
from src.utils.window_finder import find_game_window
from src.utils.debug_captures import save_debug_capture


class ClickerHeroesEnv(gym.Env):
    """
    Gymnasium Environment for Clicker Heroes using visual screen state, virtual clicks, and scroll actions.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(
        self,
        region: Optional[Dict[str, int]] = None,
        target_size: Tuple[int, int] = (84, 84),
        max_steps: int = 200,
        action_delay: float = 0.05,
        mock_mode: bool = True,
        render_mode: Optional[str] = None,
    ):
        """
        :param region: Screen capture region bounding box {'top', 'left', 'width', 'height'}.
        :param target_size: Observation image dimensions (width, height).
        :param max_steps: Maximum steps per episode.
        :param action_delay: Sleep time in seconds after executing a virtual click.
        :param mock_mode: If True, uses synthetic frames and simulated mouse control.
        :param render_mode: Gymnasium render mode ("rgb_array" or "human").
        """
        super().__init__()

        self.max_steps = max_steps
        self.mock_mode = mock_mode
        self.render_mode = render_mode

        # Define Observation Space: (C, H, W) RGB uint8
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(3, target_size[1], target_size[0]),
            dtype=np.uint8,
        )

        # Define Action Space: 8 Discrete Actions
        # 0: Click, 1: Upgrade, 2: Hero Skills, 3: Global Skills, 4: Next Zone, 5: Scroll Down, 6: Scroll Up, 7: No-Op
        self.action_space = spaces.Discrete(8)


        self.target_size = target_size
        self.channel_first = True
        self.scroll_depth = 0  # también aquí: step() antes de reset() no debe fallar

        # Initialize sub-modules
        self.screen_capture = ScreenCapture(
            region=region,
            target_size=target_size,
            channel_first=True,
            mock_mode=mock_mode,
        )

        self.input_controller = InputController(
            region=self.screen_capture.region,
            action_delay=action_delay,
            mock_mode=mock_mode,
        )
        self.reward_extractor = RewardExtractor(
            mock_mode=mock_mode,
        )

        self.current_step = 0
        self.current_zone = 1
        self.max_zone_reached = 1
        self.retreated_from_boss = False
        self.can_advance_to_new_zone = False
        self.steps_in_current_zone = 0
        self.advance_locked = False
        self.upgrades_purchased_since_retreat = 0
        self.steps_fighting_current_boss = 0
        self.boss_fight_start_time = 0.0
        self.max_zone_steps = 300  # ~60 segundos en la misma zona
        # M6: el premio por mejora crece con la profundidad del scroll, pero con tope
        self.max_rewarded_scroll_depth = 3      # 1 + 1.5 * 3 = +5.5 como máximo
        # M6: fracción mínima de píxeles del botón que deben cambiar para dar la compra por buena
        # (antes bastaban 5 píxeles de 48.000). Sin calibrar con capturas reales: revisar
        # logs/debug_captures/upgrade_check/ tras una sesión en vivo.
        self.upgrade_min_changed_fraction = 0.003
        self.last_observation: Optional[np.ndarray] = None
        self.last_raw_rgb: Optional[np.ndarray] = None
        self.smart_vision = SmartVisionController()
        self.zone_detection_history: List[int] = []
        self.last_action_name: str = "Inicio"
        self.last_step_reward: float = 0.0
        self.episode_total_reward: float = 0.0
        self.has_boss_timer_active: bool = False
        self.last_event_msg: Optional[str] = None
        self.new_zone_candidate: Optional[int] = None  # Zona candidata a confirmar como nuevo récord
        self.zone_advance_rewarded: bool = False  # Evita doble recompensa por el mismo avance
        self.needs_to_press_a: bool = False  # Flag estricto que indica si la bota se ha apagado y necesita reactivarse
        self.global_steps_stuck: int = 0  # Steps since max zone was reached
        # M9: la "pestaña incorrecta" debe verse varios pasos seguidos, y tras actuar se espera
        self.wrong_tab_streak: int = 0
        self.wrong_tab_cooldown: int = 0
        self.wrong_tab_needed_streak: int = 3
        self.wrong_tab_cooldown_steps: int = 30


    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Resets environment state for a new episode.
        En modo EN VIVO preserva la zona alcanzada en el juego para mantener coherencia.
        """
        super().reset(seed=seed)

        self.current_step = 0
        self.zone_detection_history.clear()
        self.last_action_name = "Reset"
        self.last_step_reward = 0.0
        self.episode_total_reward = 0.0
        self.has_boss_timer_active = False
        self.last_event_msg = "🔄 [RESET] Nuevo episodio iniciado"

        if self.mock_mode or (options and options.get("hard_reset", False)):
            self.current_zone = 1
            self.max_zone_reached = 1
            self.retreated_from_boss = False
            self.can_advance_to_new_zone = False
            self.advance_locked = False
            self.upgrades_purchased_since_retreat = 0
            self.steps_fighting_current_boss = 0
            self.boss_fight_start_time = 0.0
            self.steps_in_current_zone = 0

        self.last_observation = None
        self.last_raw_rgb = None
        self.new_zone_candidate = None
        self.zone_advance_rewarded = False
        self.needs_to_press_a = False
        # M6: en vivo la lista de héroes sigue donde estaba; volver a 0 haría pagar otra vez el mismo scroll
        if self.mock_mode:
            self.scroll_depth = 0
        self.reward_extractor.reset()



        # Capturar fotograma en resolución nativa para OpenCV y redimensionar para la CNN
        raw_rgb = self.screen_capture.capture_raw_rgb()
        self.last_raw_rgb = raw_rgb

        # Sincronizar visualmente la zona real desde la pantalla con OpenCV
        if not self.mock_mode:
            detected_zone = self.smart_vision.detect_zone_number_from_screen(raw_rgb)
            if detected_zone is not None and 1 <= detected_zone <= 1000:
                # Filtrar glitches en el primer frame del reset:
                # Aceptar si acabamos de iniciar el script (todo en 1), si reseteamos (<= 5), o salto <= 50
                if (self.current_zone == 1 and self.max_zone_reached == 1) or detected_zone <= 5 or abs(detected_zone - self.current_zone) <= 50:
                    self.current_zone = detected_zone
                    self.max_zone_reached = max(self.max_zone_reached, self.current_zone)

        obs = cv2.resize(raw_rgb, self.target_size, interpolation=cv2.INTER_AREA)
        if self.channel_first:
            obs = np.transpose(obs, (2, 0, 1))
        self.last_observation = obs

        info = {
            "is_mock": self.mock_mode,
            "region": self.screen_capture.region,
            "current_zone": self.current_zone,
            "max_zone_reached": self.max_zone_reached,
            "advance_locked": self.advance_locked,
        }

        # La tecla 'a' es un conmutador: solo se pulsa si la bota está APAGADA en pantalla.
        # Si el candado está activo (se perdió contra un jefe), no se enciende aquí: la IA debe
        # comprar 5 mejoras y pulsarla ella misma con la acción 4.
        if not self.mock_mode and self.smart_vision.is_auto_progression_off(raw_rgb):
            if self.advance_locked:
                self.needs_to_press_a = True
            else:
                self.input_controller.execute_action(InputController.ACTION_NEXT_ZONE_PROGRESS, frame_rgb=raw_rgb)

        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes action with Native High-Res OpenCV Vision, Manual Progression, and Single Boss Retreat Lock.
        """
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action} is invalid for action space {self.action_space}.")
        blocked_action_penalty = 0.0
        advance_bonus_reward = 0.0
        actual_action_executed = action
        
        self.global_steps_stuck += 1

        # 0. Detección y cierre automático de Popups (Ej: Reliquias o Anuncios)
        if not self.mock_mode and self.last_raw_rgb is not None:
            self._close_popup_if_confirmed()

        # 0.05 Detección de pestaña incorrecta (Mercenarios, Logros, etc.)
        # Si la IA ha hecho clic en otra pestaña que no es la de Héroes, volvemos automáticamente.
        if not self.mock_mode and self.last_raw_rgb is not None:
            if self.wrong_tab_cooldown > 0:
                self.wrong_tab_cooldown -= 1
            elif self.smart_vision.is_on_wrong_tab(self.last_raw_rgb):
                self.wrong_tab_streak += 1
            else:
                self.wrong_tab_streak = 0

            if self.wrong_tab_streak >= self.wrong_tab_needed_streak:
                save_debug_capture("wrong_tab", self.last_raw_rgb, note="antes_del_clic")
                # Clic en la primera pestaña (icono de espada = Héroes) en la esquina superior izquierda
                self.input_controller.click(0.025, 0.055, clicks=1)
                self.wrong_tab_streak = 0
                self.wrong_tab_cooldown = self.wrong_tab_cooldown_steps
                self.last_event_msg = "🔀 [PESTAÑA INCORRECTA] Volviendo a la pestaña de Héroes automáticamente"
                print(f"\n{self.last_event_msg}\n")
                time.sleep(0.3)
                self.last_raw_rgb = self.screen_capture.capture_raw_rgb()

        # 0.1 Lógica de ASCENSIÓN FORZADA (macro, no la decide la IA)
        # Si lleva estancada mucho tiempo (300 pasos sin récord de zona) y hay al menos 10 almas pendientes.
        # A4: después de la macro se comprueba con OCR que la zona volvió a ser <= 5. Solo entonces se
        # reinicia el estado. No da premio: la IA no la provoca, y premiarla enseñaría a quedarse atascada.
        if not self.mock_mode and self.last_raw_rgb is not None:
            if self.global_steps_stuck > 300 and self.max_zone_reached >= 135:
                souls_to_ascend = self.smart_vision.detect_hero_souls_to_ascend(self.last_raw_rgb)
                if souls_to_ascend is not None and souls_to_ascend >= 10:
                    print(f"\n🔄 [ASCENSIÓN FORZADA] {souls_to_ascend} almas listas tras {self.global_steps_stuck} pasos atascado.\n")
                    self.input_controller.force_ascension()
                    ascended, zone_after = self._confirm_ascension()
                    if ascended:
                        self._reset_state_after_ascension(zone_after)
                        self.last_event_msg = (f"🔄 [ASCENSIÓN CONFIRMADA] {souls_to_ascend} almas. "
                                               f"Zona leída tras la macro: {zone_after}")
                    else:
                        # No se reinicia nada. Esperar otros 300 pasos antes de reintentar.
                        self.global_steps_stuck = 0
                        self.last_event_msg = (f"⚠️ [ASCENSIÓN FALLIDA] Tras la macro la zona leída es {zone_after}. "
                                               f"No se reinicia el estado; reintento en 300 pasos.")
                    print(f"\n{self.last_event_msg}\n")

                    obs = cv2.resize(self.last_raw_rgb, self.target_size, interpolation=cv2.INTER_AREA)
                    if self.channel_first:
                        obs = np.transpose(obs, (2, 0, 1))
                    self.last_observation = obs

                    # Misma contabilidad que el resto de pasos (paso, telemetría e info)
                    reward = 0.0
                    self.last_action_name = "Ascensión" if ascended else "Ascensión fallida"
                    self.has_boss_timer_active = False
                    self.last_step_reward = reward
                    self.episode_total_reward += reward
                    self.current_step += 1
                    truncated = self.current_step >= self.max_steps
                    info = self._build_step_info(reward_capped=False, blocked_action=False)
                    info["msg"] = self.last_event_msg
                    info["ascended"] = ascended
                    return obs, reward, False, truncated, info

        # Detección del estado del Jefe y cronometraje
        has_boss_timer = False
        # Solo comprobar el temporizador de jefe si matemáticamente estamos en un nivel de Jefe (múltiplo de 5)
        if self.current_zone % 5 == 0 and self.last_raw_rgb is not None:
            has_boss_timer = self.smart_vision.detect_boss_timer(self.last_raw_rgb)

        if has_boss_timer:
            if self.boss_fight_start_time == 0.0:
                self.boss_fight_start_time = time.time()
            self.steps_fighting_current_boss += 1
        else:
            self.steps_fighting_current_boss = 0
            self.boss_fight_start_time = 0.0

        # ----------------------------------------------------------------------
        # 1. ACCIÓN 4 (Avanzar a Siguiente Zona / Reintentar Boss)
        # ----------------------------------------------------------------------
        if action == InputController.ACTION_NEXT_ZONE_PROGRESS:
            if self.needs_to_press_a and not self.advance_locked:
                actual_action_executed = InputController.ACTION_NEXT_ZONE_PROGRESS
                blocked_action_penalty = 0.0
                self.needs_to_press_a = False  # Ya pulsó la 'a', se enciende la bota
            else:
                actual_action_executed = InputController.ACTION_NOOP
                blocked_action_penalty = -0.5

                if self.mock_mode:
                    # En modo Mock simulamos avance para pruebas unitarias
                    if self.current_zone < self.max_zone_reached:
                        self.current_zone += 1
                        self.steps_in_current_zone = 0
                        self.steps_fighting_current_boss = 0
                        self.boss_fight_start_time = 0.0
                    elif self.can_advance_to_new_zone:
                        is_boss_defeat = (self.current_zone % 5 == 0) or has_boss_timer
                        self.current_zone += 1
                        self.max_zone_reached = max(self.max_zone_reached, self.current_zone)
                        self.global_steps_stuck = 0
                        self.can_advance_to_new_zone = False
                        self.retreated_from_boss = False
                        self.steps_in_current_zone = 0
                        self.steps_fighting_current_boss = 0
                        self.boss_fight_start_time = 0.0
                        advance_bonus_reward = 100.0 if is_boss_defeat else 20.0


        # Incrementar contador de pasos en la zona actual
        self.steps_in_current_zone += 1

        upgrade_bonus_reward = 0.0
        real_upgrade_count = 0

        # Contar habilidades COMPRADA antes de ejecutar la acción (slot-based, estable)
        skills_bought_before = 0
        btns_before = []
        if actual_action_executed == InputController.ACTION_SMART_HERO_SKILLS and self.last_raw_rgb is not None:
            skills_bought_before = self.smart_vision.count_bought_hero_skills(self.last_raw_rgb)

        # Capturar botones +NV ANTES del clic para verificación post-acción
        if actual_action_executed == InputController.ACTION_SMART_UPGRADE and self.last_raw_rgb is not None:
            btns_before = self.smart_vision.detect_buyable_upgrade_buttons(self.last_raw_rgb)

        if actual_action_executed == InputController.ACTION_GLOBAL_SKILLS_BAR:
            self.last_event_msg = "⚡ [HABILIDADES ACTIVAS] Botones 1-9 ejecutados"

        # 2. Ejecutar acción de entrada virtual usando el fotograma a ALTA RESOLUCIÓN NATIVA para OpenCV
        clicked_coords = self.input_controller.execute_action(actual_action_executed, frame_rgb=self.last_raw_rgb)

        # 3. Simulate damage in mock mode for testing
        if self.mock_mode and actual_action_executed == InputController.ACTION_MONSTER_CLICK:
            self.reward_extractor.simulate_mock_damage(0.15)

        # Guardar explícitamente el fotograma de ANTES de la acción para la comparación de píxeles
        frame_before_action = self.last_raw_rgb
        
        # 4. Capturar nuevo estado: Fotograma nativo HD para OpenCV y (84, 84) para PyTorch CNN
        raw_rgb = self.screen_capture.capture_raw_rgb()
        self.last_raw_rgb = raw_rgb

        # B) Recompensar Scroll Efectivo (Enseñar a la IA a bajar)
        if actual_action_executed in [InputController.ACTION_SCROLL_DOWN, InputController.ACTION_SCROLL_UP] and clicked_coords is not None:
            # Comparamos la zona central (panel de héroes) para ver si realmente se movió la lista
            h, w = raw_rgb.shape[:2]
            y1, y2 = int(0.3 * h), int(0.9 * h)
            x1, x2 = int(0.05 * w), int(0.45 * w)
            roi_before_scroll = frame_before_action[y1:y2, x1:x2]
            roi_after_scroll = raw_rgb[y1:y2, x1:x2]
            
            if roi_before_scroll.size > 0 and roi_before_scroll.shape == roi_after_scroll.shape:
                # M6: solo cuenta como scroll si el contenido se desplazó en la dirección pedida
                # (antes bastaba con que cambiaran 500 píxeles: un botón que cambia de color valía).
                shift = self.smart_vision.panel_vertical_shift(roi_before_scroll, roi_after_scroll)
                wanted_down = actual_action_executed == InputController.ACTION_SCROLL_DOWN
                moved = (shift > 0) if wanted_down else (shift < 0)

                if moved:
                    if wanted_down:
                        self.scroll_depth += 1
                        # Recompensa directa e inmediata por bajar (tope de seguridad para evitar farmeo infinito)
                        if self.scroll_depth < 15:
                            advance_bonus_reward += 2.0
                        self.last_event_msg = f"📜 [SCROLL ABAJO] Profundidad: {self.scroll_depth} (+2.0 pts)"
                    else:
                        self.scroll_depth = max(0, self.scroll_depth - 1)
                        # Castigo fuerte por subir sin motivo
                        blocked_action_penalty = -2.0
                        self.last_event_msg = f"📜 [SCROLL ARRIBA] Profundidad: {self.scroll_depth} (-2.0 pts)"
                else:
                    # Chocó contra el fondo o el tope (no se movió nada)
                    blocked_action_penalty = -0.5
                    if wanted_down:
                        self.last_event_msg = f"🧱 [FONDO ALCANZADO] No se puede bajar más (-0.5 pts)"
                    else:
                        self.scroll_depth = 0
                        self.last_event_msg = f"🧱 [TOPE ALCANZADO] Arriba del todo (-0.5 pts)"

        # Verificación estricta DESPUÉS de la acción: ¿Realmente se compró algo?

        # A) Verificar compra de +NV
        # Comparamos la zona del botón antes y después del clic. Si el clic fue exitoso,
        # el texto del precio dentro del botón habrá cambiado. Si los píxeles son idénticos,
        # el clic falló o la compra fue rechazada por el juego.
        if actual_action_executed == InputController.ACTION_SMART_UPGRADE and btns_before and clicked_coords is not None:
            # Esperar suficiente tiempo para que el juego renderice el nuevo número (incluso si hay lag)
            time.sleep(0.25)
            raw_rgb = self.screen_capture.capture_raw_rgb() # Recapturar estado actualizado
            
            abs_x, abs_y = clicked_coords
            h, w = raw_rgb.shape[:2]
            
            # Extraer un ROI amplio que cubra TODO el botón (el precio está en la parte inferior)
            # El botón mide aprox 250x120 píxeles a 2560x1440: ±150 x ±80 allí, en proporción a la ventana (M11).
            # clicked_coords son de pantalla: pasarlas a coordenadas de la captura
            region = self.screen_capture.region
            abs_x -= region.get("left", 0)
            abs_y -= region.get("top", 0)
            half_w, half_h = int(round(0.0586 * w)), int(round(0.0556 * h))
            y1, y2 = max(0, abs_y - half_h), min(h, abs_y + half_h)
            x1, x2 = max(0, abs_x - half_w), min(w, abs_x + half_w)
            
            roi_before = frame_before_action[y1:y2, x1:x2]
            roi_after = raw_rgb[y1:y2, x1:x2]
            
            if roi_before.size > 0 and roi_before.shape == roi_after.shape:
                diff = cv2.absdiff(roi_before, roi_after)
                # Contamos cuántos píxeles han cambiado significativamente (ignorando ruido leve)
                changed_pixels = np.count_nonzero(diff > 15)
                changed_fraction = changed_pixels / float(diff.size)
                purchase_ok = changed_fraction >= self.upgrade_min_changed_fraction
                if not self.mock_mode:
                    save_debug_capture(
                        "upgrade_check",
                        np.hstack([roi_before, roi_after]),
                        note=f"{'ok' if purchase_ok else 'ignorado'}_{changed_fraction:.4f}",
                        max_per_tag=100,
                        scale=1.0,
                    )

                if purchase_ok:
                    real_upgrade_count = 1
                    
                    # Si el grifo está cerrado por llevar demasiado tiempo estancado en la misma zona, anular puntos por mejoras
                    if self.steps_in_current_zone > self.max_zone_steps:
                        upgrade_bonus_reward = 0.0
                    else:
                        # Bonus multiplicador basado en la profundidad del scroll!
                        # Comprar en la superficie = +1.0 pts. Comprar a prof. 3 = +5.5 pts!
                        upgrade_bonus_reward = 1.0 + (min(self.scroll_depth, self.max_rewarded_scroll_depth) * 1.5)
                        
                    msg = f"🛒 [MEJORA HÉROE] +NV comprado (+{upgrade_bonus_reward:.1f} pts)"
                    if self.advance_locked:
                        msg += f" | Mejoras: {self.upgrades_purchased_since_retreat + 1}/5"
                    self.last_event_msg = msg
                else:
                    self.last_event_msg = f"⚠️ [CLIC IGNORADO] El precio no cambió (cambió {changed_fraction:.2%} del botón), clic no registrado."

        # B) Verificar compra de habilidad de héroe: Tick verde ✔ nuevo
        # Solo cuenta si de verdad hubo clic, y como máximo 1 por paso: un clic compra una sola
        # habilidad, así que un salto mayor del conteo es ruido de la detección.
        if actual_action_executed == InputController.ACTION_SMART_HERO_SKILLS and clicked_coords is not None:
            skills_bought_after = self.smart_vision.count_bought_hero_skills(raw_rgb)
            if skills_bought_after > skills_bought_before:
                real_upgrade_count = 1
                upgrade_bonus_reward = 10.0
                self.last_event_msg = f"🌟 [HABILIDAD HÉROE] ¡Habilidad desbloqueada (+{upgrade_bonus_reward:.1f} pts)!"

        if real_upgrade_count > 0:
            self.upgrades_purchased_since_retreat += real_upgrade_count
            # Al comprar 5 mejoras reales de héroes o habilidades, se desbloquea volver a desafiar al jefe
            if self.upgrades_purchased_since_retreat >= 5:
                if self.advance_locked:
                    self.last_event_msg = f"🔓 [CERROJO DESBLOQUEADO] ¡5 mejoras acumuladas! Desafío al jefe listo"
                self.advance_locked = False


        obs = cv2.resize(raw_rgb, self.target_size, interpolation=cv2.INTER_AREA)
        if self.channel_first:
            obs = np.transpose(obs, (2, 0, 1))
        self.last_observation = obs

        # 5. Sincronización visual del nivel real mediante OCR con estabilidad temporal (M4)
        if not self.mock_mode and (self.current_step % 5 == 0 or actual_action_executed == InputController.ACTION_NEXT_ZONE_PROGRESS):
            detected_zone = self.smart_vision.detect_zone_number_from_screen(self.last_raw_rgb)
            if detected_zone is not None and 1 <= detected_zone <= 1000:
                advance_bonus_reward += self._sync_zone_from_ocr(detected_zone)

            # INVARIANTE: max_zone_reached solo se actualiza cuando se confirma con estabilidad (arriba)
            # Pero siempre debe ser >= current_zone en caso de que se establezca por primera vez
            if self.max_zone_reached < self.current_zone and self.zone_advance_rewarded:
                self.max_zone_reached = self.current_zone

        # 6. REWARD CAPPING (Grifo Cerrado): Si lleva > 60s (300 steps) en la misma zona, apagar recompensa de daño
        cap_damage_reward = self.steps_in_current_zone > self.max_zone_steps
        
        # NUEVO: Habilidades Activas (1-9) NUNCA dan recompensa de daño/oro directa.
        # Las habilidades siguen ejecutándose y matando monstruos, pero la IA solo se beneficia
        # indirectamente (avance de zona, que sí da +20 pts). Esto evita el exploit de spamear 1-9.
        if actual_action_executed == InputController.ACTION_GLOBAL_SKILLS_BAR:
            cap_damage_reward = True
        
        # Si el cerrojo está desbloqueado y la IA se niega a avanzar al jefe (pereza), apagar recompensa
        # Esto incluye estar en una zona anterior, o estar en la zona máxima con el modo de progresión apagado.
        is_progression_off = False
        if not self.mock_mode and self.last_raw_rgb is not None:
            is_progression_off = self.smart_vision.is_auto_progression_off(self.last_raw_rgb)
            # Si la bota se ve apagada, la acción 4 debe poder encenderla. No se marca en el mismo
            # paso en que se acaba de pulsar 'a': la captura puede ser anterior al cambio de icono.
            if is_progression_off and actual_action_executed != InputController.ACTION_NEXT_ZONE_PROGRESS:
                self.needs_to_press_a = True

        if not self.advance_locked and (self.current_zone < self.max_zone_reached or is_progression_off):
            cap_damage_reward = True
            
        zone_changed = (actual_action_executed == InputController.ACTION_NEXT_ZONE_PROGRESS and self.current_zone < self.max_zone_reached)

        # Evaluar recompensa a ALTA RESOLUCIÓN NATIVA (con CERO penalización por retroceso táctico de boss)
        reward, reward_info = self.reward_extractor.compute_reward(
            self.last_raw_rgb,
            actual_action_executed,
            zone_changed=zone_changed,
            cap_damage_reward=cap_damage_reward,
            is_retreat_from_boss=False,
            is_boss_zone=(self.current_zone % 5 == 0)
        )
        
        # Penalización por pereza (Bleeding): Si el candado está abierto y NO estamos avanzando,
        # la IA está perdiendo el tiempo farmeando. Penalizamos.
        bleeding_penalty = 0.0
        if not self.advance_locked and (self.current_zone < self.max_zone_reached or is_progression_off):
            bleeding_penalty = -0.2  # Pierde puntos por cada paso que pasa sin avanzar
            if self.steps_in_current_zone % 50 == 0:
                self.last_event_msg = f"⚠️ [PEREZA] ¡Pierdes puntos por no avanzar a la Zona {self.max_zone_reached + 1 if is_progression_off else self.max_zone_reached}!"

        # Registrar métricas para el display en tiempo real
        ACTION_NAME_MAP = {
            InputController.ACTION_NOOP: "NoOp",
            InputController.ACTION_SMART_UPGRADE: "+NV Mejora",
            InputController.ACTION_SMART_HERO_SKILLS: "Hab Heroe",
            InputController.ACTION_GLOBAL_SKILLS_BAR: "Hab Global(H)",
            InputController.ACTION_NEXT_ZONE_PROGRESS: "Avanzar/Boss",
            InputController.ACTION_MONSTER_CLICK: "Click",
            InputController.ACTION_SCROLL_DOWN: "Scroll Abajo",
            InputController.ACTION_SCROLL_UP: "Scroll Arriba",
        }
        self.last_action_name = ACTION_NAME_MAP.get(actual_action_executed, str(actual_action_executed))
        self.has_boss_timer_active = has_boss_timer

        if reward_info.get("stage_completed", False):
            self.can_advance_to_new_zone = True
            self.retreated_from_boss = False
            
            # Ejecutar avance automático para no quedarse farmeando
            if (self.current_zone % 5 == 0) or (self.steps_fighting_current_boss > 0):
                self.advance_locked = False
                
                # Si el sistema nativo necesita pulsar 'a' porque falló el jefe, se lo indicamos
                if self.needs_to_press_a:
                    self.input_controller.execute_action(InputController.ACTION_NEXT_ZONE_PROGRESS, frame_rgb=self.last_raw_rgb)
                    self.needs_to_press_a = False
                
                if self.mock_mode:
                    # Nuevo récord validado
                    self.current_zone = self.new_zone_candidate if self.new_zone_candidate is not None else max(self.current_zone + 1, self.max_zone_reached + 1)
                    self.max_zone_reached = max(self.max_zone_reached, self.current_zone)
                    self.global_steps_stuck = 0
                    advance_bonus_reward += 20.0  # Gran premio por avanzar
                    self.last_event_msg = f"🏰 [¡NUEVO RÉCORD!] Avanza a Zona {self.current_zone} (+20 pts)"
                    self.zone_advance_rewarded = True
                else:
                    # En modo LIVE: la recompensa vendrá del OCR cuando confirme la zona nueva
                    self.last_event_msg = f"🔄 [AVANCE AUTOMÁTICO] Intentando avanzar desde Zona {self.current_zone} (recompensa pendiente de confirmación OCR)"
                self.steps_fighting_current_boss = 0
                self.boss_fight_start_time = 0.0

        # Suma final (después del avance automático, para que su premio sí se cobre)
        reward += blocked_action_penalty + advance_bonus_reward + upgrade_bonus_reward + bleeding_penalty
        self.last_step_reward = float(reward)
        self.episode_total_reward += float(reward)








        # 6. Increment step counter and check termination
        self.current_step += 1
        terminated = False
        truncated = self.current_step >= self.max_steps

        info = self._build_step_info(
            reward_capped=cap_damage_reward,
            blocked_action=actual_action_executed != action,
            reward_info=reward_info,
        )

        return obs, reward, terminated, truncated, info

    # M4: reglas para aceptar una zona leída por OCR
    ZONE_SMALL_ADVANCE = 3        # subida normal entre dos lecturas (cada ~5 pasos)
    ZONE_STABLE_READS = 4         # lecturas iguales (de las 6 últimas) para un salto raro
    ZONE_MAX_JUMP = 200

    def _sync_zone_from_ocr(self, detected_zone: int) -> float:
        """
        M4: actualiza la zona con una lectura de OCR y devuelve el premio a sumar.
        Un OCR sobre una imagen quieta se equivoca siempre igual, así que "4 de 6 lecturas" no basta
        para fiarse de un salto raro. Reglas:
        1. Subida pequeña (+1 a +3) confirmada 2 veces: avance normal (paga récord si lo es).
        2. Bajada de exactamente 1 desde una zona de jefe (múltiplo de 5): derrota contra el jefe
           (el juego te devuelve a la zona anterior). Activa el candado.
        3. Cualquier otro cambio (subida grande, bajada rara): solo con 4 de 6 lecturas iguales Y una
           segunda lectura con otro tratamiento de la imagen que dé lo mismo. Se resincroniza SIN
           premio y sin candado. Si no, se ignora (casi seguro error de lectura).
        """
        self.zone_detection_history.append(detected_zone)
        if len(self.zone_detection_history) > 6:
            self.zone_detection_history.pop(0)

        confirmations = self.zone_detection_history.count(detected_zone)
        if confirmations < 2 or detected_zone == self.current_zone:
            return 0.0

        delta = detected_zone - self.current_zone
        if 0 < delta <= self.ZONE_SMALL_ADVANCE:
            return self._apply_zone_advance(detected_zone)

        if delta == -1 and self.current_zone % 5 == 0:
            self._apply_boss_retreat(detected_zone)
            return 0.0

        if (confirmations >= self.ZONE_STABLE_READS and abs(delta) <= self.ZONE_MAX_JUMP
                and self.smart_vision.read_zone_number_alt(self.last_raw_rgb) == detected_zone):
            self._resync_zone(detected_zone)
        return 0.0

    def _apply_zone_advance(self, detected_zone: int) -> float:
        """Subida pequeña confirmada. Devuelve el premio (solo si es zona récord)."""
        boss_steps_before_reset = self.steps_fighting_current_boss
        self.steps_in_current_zone = 0
        self.steps_fighting_current_boss = 0
        self.boss_fight_start_time = 0.0
        reward = 0.0

        # ¿Es una zona NUEVA RÉCORD que nunca se ha alcanzado?
        if detected_zone > self.max_zone_reached:
            is_boss_defeat = ((detected_zone - 1) % 5 == 0) or (boss_steps_before_reset > 0)
            reward = 200.0 if is_boss_defeat else 20.0
            self.max_zone_reached = detected_zone
            self.global_steps_stuck = 0
            self.can_advance_to_new_zone = False
            self.retreated_from_boss = False
            self.advance_locked = False
            self.last_event_msg = f"🏰 [¡NUEVO RÉCORD!] Avanza a Zona {detected_zone} (+{reward:.0f} pts)"
        else:
            # Volviendo a una zona ya alcanzada (ej: farm -> boss zone)
            self.last_event_msg = f"↩️ [REGRESO] Volviendo a Zona {detected_zone} (ya alcanzada)"
        self.current_zone = detected_zone
        return reward

    def _apply_boss_retreat(self, detected_zone: int) -> None:
        """Derrota contra el jefe: el juego devuelve a la zona anterior. Activa el candado."""
        self.steps_in_current_zone = 0
        self.steps_fighting_current_boss = 0
        self.boss_fight_start_time = 0.0
        self.new_zone_candidate = None
        self.zone_advance_rewarded = False
        # Obligar a la IA a farmear 5 mejoras antes de volver
        self.advance_locked = True
        self.needs_to_press_a = True
        self.upgrades_purchased_since_retreat = 0
        self.can_advance_to_new_zone = False
        self.current_zone = detected_zone
        self.last_event_msg = f"🛡️ [FARMEANDO] Retroceso forzado a Zona {detected_zone} (Candado Activado)"

    def _resync_zone(self, detected_zone: int) -> None:
        """
        Salto raro confirmado por dos lecturas distintas: se corrige la zona SIN premio.
        Hacia abajo solo lo explica una ascensión o un cambio manual (la IA no puede retroceder),
        así que la zona récord también se corrige.
        """
        old_zone = self.current_zone
        self.current_zone = detected_zone
        if detected_zone > self.max_zone_reached or detected_zone < old_zone:
            self.max_zone_reached = detected_zone
        self.steps_in_current_zone = 0
        self.steps_fighting_current_boss = 0
        self.boss_fight_start_time = 0.0
        self.global_steps_stuck = 0
        self.advance_locked = False
        self.can_advance_to_new_zone = False
        self.last_event_msg = f"🔁 [RESINCRONIZACIÓN] Zona {old_zone} -> {detected_zone} (doble lectura OCR, sin premio)"

    def _close_popup_if_confirmed(self) -> bool:
        """
        A3: cierra un popup solo si la X se ve en dos capturas seguidas en el mismo sitio (un popup
        está quieto; monstruos, monedas y animaciones se mueven). Guarda una captura de cada clic
        en logs/debug_captures/popup_click/ y, de vez en cuando, de los candidatos rechazados
        (popup_rejected/), para revisarlos caso a caso.
        """
        candidates = self.smart_vision.find_popup_close_candidates(self.last_raw_rgb)
        ok = [c for c in candidates if c["status"] == "ok"]
        if not ok:
            near_misses = [c for c in candidates if c["status"] not in ("abajo", "zona_fija")]
            if near_misses and self.current_step % 25 == 0:
                miss = near_misses[0]
                save_debug_capture("popup_rejected", self.last_raw_rgb, note=miss["status"], mark_rel=miss["center"])
            return False

        first = ok[0]["center"]
        time.sleep(0.15)
        second_frame = self.screen_capture.capture_raw_rgb()
        second = self.smart_vision.detect_popup_close_button(second_frame)
        self.last_raw_rgb = second_frame
        if second is None or abs(second[0] - first[0]) > 0.01 or abs(second[1] - first[1]) > 0.01:
            save_debug_capture("popup_not_still", second_frame, note=f"{first[0]:.3f}_{first[1]:.3f}", mark_rel=first)
            return False

        save_debug_capture("popup_click", second_frame, note=f"{second[0]:.3f}_{second[1]:.3f}", mark_rel=second)
        self.input_controller.click(second[0], second[1], clicks=1)
        self.last_event_msg = f"🚨 [POPUP DETECTADO] Cerrando ventana emergente en ({second[0]:.3f}, {second[1]:.3f})"
        time.sleep(0.5)
        # Recapturar la pantalla limpia antes de continuar con la acción de la IA
        self.last_raw_rgb = self.screen_capture.capture_raw_rgb()
        return True

    def _confirm_ascension(self, attempts: int = 3, wait_s: float = 1.0) -> Tuple[bool, Optional[int]]:
        """
        A4: tras la macro de ascensión, lee la zona con OCR hasta `attempts` veces.
        Devuelve (True, zona) si alguna lectura es <= 5; si no, (False, última lectura o None).
        Deja en self.last_raw_rgb la última captura.
        """
        zone = None
        for _ in range(attempts):
            time.sleep(wait_s)
            self.last_raw_rgb = self.screen_capture.capture_raw_rgb()
            zone = self.smart_vision.detect_zone_number_from_screen(self.last_raw_rgb)
            if zone is not None and 1 <= zone <= 5:
                return True, zone
        return False, zone

    def _reset_state_after_ascension(self, zone_after: int) -> None:
        """Estado de partida nueva tras una ascensión confirmada."""
        self.current_zone = zone_after
        self.max_zone_reached = zone_after
        self.global_steps_stuck = 0
        self.steps_in_current_zone = 0
        self.steps_fighting_current_boss = 0
        self.boss_fight_start_time = 0.0
        self.scroll_depth = 0
        self.advance_locked = False
        self.upgrades_purchased_since_retreat = 0
        self.can_advance_to_new_zone = False
        self.retreated_from_boss = False
        self.zone_detection_history.clear()
        self.reward_extractor.reset()
        # Como en reset(): la acción 4 solo sirve si la bota se ve apagada
        self.needs_to_press_a = bool(
            self.last_raw_rgb is not None and self.smart_vision.is_auto_progression_off(self.last_raw_rgb)
        )

    def _build_step_info(
        self,
        reward_capped: bool,
        blocked_action: bool,
        reward_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Diccionario info común a todos los pasos."""
        return {
            "step": self.current_step,
            "current_zone": self.current_zone,
            "max_zone_reached": self.max_zone_reached,
            "steps_in_current_zone": self.steps_in_current_zone,
            "can_advance": self.can_advance_to_new_zone,
            "retreated_from_boss": self.retreated_from_boss,
            "advance_locked": self.advance_locked,
            "reward_capped": reward_capped,
            "blocked_action": blocked_action,
            **(reward_info or {}),
        }




    def render(self) -> Optional[np.ndarray]:
        """
        Renders observation according to render_mode.
        """
        if self.last_observation is None:
            return None

        # Convert (C, H, W) -> (H, W, C) for visualization
        rgb_frame = np.transpose(self.last_observation, (1, 2, 0))

        if self.render_mode == "rgb_array":
            return rgb_frame
        return None

    def close(self) -> None:
        """
        Clean up resources.
        """
        self.screen_capture.close()

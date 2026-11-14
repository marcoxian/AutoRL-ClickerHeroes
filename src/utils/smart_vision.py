"""
Módulo de Visión Inteligente (Smart Vision) con OpenCV para Clicker Heroes / Idle Slayer.
Detecta automáticamente mediante visión por computador:
1. Botones de mejoría de héroes disponibles (color azul brillante).
2. Pequeñas habilidades de héroes y barra de habilidades globales.
3. Estado de Boss / Jefe (reloj de tiempo, calavera de vida y velocidad de daño).
4. Detección de atasco (Boss sin suficiente DPS) para retroceder y farmear oro.
"""

from typing import Dict, List, Tuple, Optional, Any
import cv2
import numpy as np



# --- Lector OCR compartido (una sola copia en memoria) ---
_OCR_READER = None
_OCR_WARNED = False


def get_ocr_reader():
    """Devuelve el lector EasyOCR único. Si no se puede crear, avisa una sola vez y devuelve None."""
    global _OCR_READER
    if _OCR_READER is None:
        import easyocr
        _OCR_READER = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)
    return _OCR_READER


def warn_ocr_failure_once(exc):
    """Avisa una sola vez de que el OCR falla (antes se ignoraba en silencio)."""
    global _OCR_WARNED
    if not _OCR_WARNED:
        _OCR_WARNED = True
        print(f"⚠️ [OCR] EasyOCR falla y se desactiva la lectura de texto: {type(exc).__name__}: {exc}")

# --- M11: umbrales de píxeles proporcionales al tamaño de la ventana ---
# Todos los conteos de píxeles se ajustaron a 2560x1440. A ese tamaño estas funciones devuelven
# exactamente el valor original; con otra ventana se escalan en proporción.
REF_W, REF_H = 2560, 1440


def px_area(count: float, h: int, w: int) -> float:
    """Conteo de píxeles (área) ajustado a 2560x1440, escalado al fotograma de h x w."""
    return count * (h * w) / float(REF_W * REF_H)


def px_len(length: int, w: int) -> int:
    """Longitud en píxeles ajustada a 2560 de ancho, escalada al ancho w (mínimo 1)."""
    return max(1, int(round(length * w / float(REF_W))))


def button_kernel(w: int):
    """Núcleo de cierre morfológico para los botones +NV (15x10 a 2560 de ancho)."""
    return cv2.getStructuringElement(cv2.MORPH_RECT, (px_len(15, w), px_len(10, w)))


class SmartVisionController:
    """
    Controlador de Visión Computacional Avanzada.
    En lugar de coordenadas ciegas, analiza el fotograma de pantalla en tiempo real
    y detecta exactamente qué elementos son interactivos y utilizables.
    """

    def __init__(self):
        # Rango HSV para botones azules brillantes comprables (+ NV / CONT)
        # Excluye botones desaturados/oscuros no comprables (azul flojo o gris)
        self.LOWER_BLUE = np.array([90, 140, 160], dtype=np.uint8)
        self.UPPER_BLUE = np.array([125, 255, 255], dtype=np.uint8)




    def detect_buyable_upgrade_buttons(self, frame_rgb: np.ndarray) -> List[Tuple[float, float]]:

        """
        Analiza el panel izquierdo de héroes y devuelve las coordenadas relativas (x_rel, y_rel)
        de TODOS los botones azules brillantes (+NV) que están COMPRABLES en este instante.
        Restringido a la columna de botones de héroe (x=0.03 a 0.16, y=0.38 a 0.98) para ignorar pestañas superiores.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return []

        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h, w = frame_rgb.shape[:2]

        # Enfocar estrictamente en la columna de botones +NV (x=0.03 a 0.16, y=0.38 a 0.98)
        y_min, y_max = int(h * 0.38), int(h * 0.98)
        x_min, x_max = int(w * 0.03), int(w * 0.16)
        hero_btn_col = frame_rgb[y_min:y_max, x_min:x_max]
        if hero_btn_col.size == 0:
            return []

        hsv = cv2.cvtColor(hero_btn_col, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.LOWER_BLUE, self.UPPER_BLUE)

        mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, button_kernel(w))

        contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = px_area(800, h, w)
        buyable_centers = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > min_area:
                x, y, bw, bh = cv2.boundingRect(cnt)
                # Ignorar botones cortados por los bordes superior/inferior del scroll (altura relativa < 0.065)
                if float(bh) / h > 0.065:
                    center_x_rel = float(x_min + x + bw / 2.0) / w
                    center_y_rel = float(y_min + y + bh / 2.0) / h
                    buyable_centers.append((center_x_rel, center_y_rel))

        buyable_centers.sort(key=lambda item: item[1])
        return buyable_centers

    def detect_grey_upgrade_buttons(self, frame_rgb: np.ndarray) -> List[Tuple[float, float]]:
        """
        Botones +NV grises (no comprables por falta de oro) en la columna de botones de héroe.
        Devuelve centros relativos ordenados de arriba abajo. Exige forma de botón (más ancho
        que alto) para no tomar cualquier mancha gris del fondo.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return []
        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h, w = frame_rgb.shape[:2]
        y_min, y_max = int(h * 0.38), int(h * 0.98)
        x_min, x_max = int(w * 0.03), int(w * 0.16)
        hero_btn_col = frame_rgb[y_min:y_max, x_min:x_max]
        if hero_btn_col.size == 0:
            return []

        hsv = cv2.cvtColor(hero_btn_col, cv2.COLOR_RGB2HSV)
        # Los botones grises tienen saturación baja y valor medio/bajo
        mask_grey = cv2.inRange(hsv, np.array([0, 0, 40]), np.array([180, 60, 160]))
        mask_cleaned = cv2.morphologyEx(mask_grey, cv2.MORPH_CLOSE, button_kernel(w))
        contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        centers = []
        for cnt in contours:
            if cv2.contourArea(cnt) <= px_area(800, h, w):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Ignorar botones cortados por el borde del scroll; el botón (~250x120) es más ancho que alto
            if float(bh) / h > 0.065 and 1.2 <= float(bw) / max(1, bh) <= 4.0:
                centers.append((float(x_min + x + bw / 2.0) / w, float(y_min + y + bh / 2.0) / h))
        centers.sort(key=lambda item: item[1])
        return centers

    HERO_ROW_SPACING = 0.14                      # distancia vertical entre tarjetas de héroe
    DEFAULT_HERO_ROWS = [0.455, 0.595, 0.735, 0.875]  # sin scroll, si no se ve ningún botón

    def hero_rows_y(self, frame_rgb: np.ndarray) -> List[float]:
        """
        A9: posiciones Y de las filas de héroe con un ancla ESTABLE.
        Antes el ancla era el primer botón azul o, si no había, el primer contorno gris sin ordenar:
        al gastar oro los botones pasan de azul a gris, el ancla saltaba y con ella toda la rejilla,
        y el conteo de habilidades compradas cambiaba sin que se comprara nada.
        Ahora se juntan todos los botones +NV (azules y grises) y se elige como ancla el que está
        alineado (en la rejilla de 0.14) con más botones; a igualdad, el de más arriba. Mientras los
        botones sigan en su sitio, la rejilla es la misma aunque cambien de color.
        """
        buttons = sorted(
            [c[1] for c in self.detect_buyable_upgrade_buttons(frame_rgb)]
            + [c[1] for c in self.detect_grey_upgrade_buttons(frame_rgb)]
        )
        if not buttons:
            return list(self.DEFAULT_HERO_ROWS)

        spacing = self.HERO_ROW_SPACING

        def support(y_ref: float) -> int:
            count = 0
            for y in buttons:
                k = (y - y_ref) / spacing
                if abs(k - round(k)) < 0.15:  # a menos de ~0.02 de una fila de la rejilla
                    count += 1
            return count

        ref_y = max(buttons, key=lambda y: (support(y), -y))
        # Afinar con la media de los botones alineados (quita el ruido de un solo botón)
        aligned = [y - round((y - ref_y) / spacing) * spacing for y in buttons
                   if abs((y - ref_y) / spacing - round((y - ref_y) / spacing)) < 0.15]
        ref_y = float(np.mean(aligned))

        rows = []
        y = ref_y
        while y > 0.40:
            rows.append(y)
            y -= spacing
        y = ref_y + spacing
        while y < 0.95:
            rows.append(y)
            y += spacing
        rows.sort()
        return rows

    def detect_hero_skills_detailed(self, frame_rgb: np.ndarray) -> List[Dict[str, Any]]:
        """
        Analiza con OpenCV todos los slots de habilidades visibles de los héroes y clasifica su estado:
        - "COMPRADA": Ya comprada (tiene la marca de verificación verde ✔).
        - "COMPRABLE": Desbloqueada con icono a todo color, lista para comprar (sin tick verde).
        - "BLOQUEADA": Silueta oscura/gris, requiere subir más nivel de héroe.
        Ignora automáticamente los huecos vacíos de pergamino que aún no tienen habilidad.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return []

        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h, w = frame_rgb.shape[:2]

        hero_rows_y = self.hero_rows_y(frame_rgb)

        # Las habilidades de los héroes están separadas horizontalmente por ~0.030
        # Expandido a 7 slots (algunos héroes como Cira tienen 7 habilidades)
        skill_x_offsets = [0.168, 0.198, 0.228, 0.258, 0.288, 0.318, 0.348]
        results = []
        min_edges = px_area(18, h, w)
        min_green = px_area(10, h, w)
        min_gold = px_area(25, h, w)

        for row_y in hero_rows_y:
            skill_y = row_y + 0.038
            for sx in skill_x_offsets:
                # Región del cuadro de la habilidad
                y1, y2 = int((skill_y - 0.016) * h), int((skill_y + 0.016) * h)
                x1, x2 = int((sx - 0.012) * w), int((sx + 0.012) * w)

                if y1 < 0 or y2 > h or x1 < 0 or x2 > w:
                    continue

                slot_roi = frame_rgb[y1:y2, x1:x2]
                if slot_roi.size == 0:
                    continue

                # 0. COMPROBACIÓN: ¿Existe realmente una caja de habilidad o es pergamino vacío?
                gray = cv2.cvtColor(slot_roi, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray, 30, 100)
                edge_pixels = cv2.countNonZero(edges)
                std_val = float(np.std(gray))

                # Si es pergamino liso beige uniforme sin bordes ni marco, no hay habilidad
                if edge_pixels < min_edges and std_val < 18.0:
                    continue

                hsv = cv2.cvtColor(slot_roi, cv2.COLOR_RGB2HSV)
                mean_v = float(np.mean(hsv[:, :, 2]))

                # 1. Comprobar si tiene el Tick Verde ✔ (Comprada)
                # El tick verde siempre aparece en la esquina superior izquierda. 
                h_roi, w_roi = hsv.shape[:2]
                hsv_top_left = hsv[0:int(h_roi*0.4), 0:int(w_roi*0.4)]
                
                # Usamos una máscara equilibrada: [50, 150, 150] evita hojas apagadas pero detecta el tick brillante
                mask_green = cv2.inRange(hsv_top_left, np.array([50, 150, 150]), np.array([85, 255, 255]))
                green_pixels = cv2.countNonZero(mask_green)

                if green_pixels > min_green:
                    results.append({"coords": (sx, skill_y), "status": "COMPRADA"})
                    continue

                # 2. Comprobar si tiene Marco Dorado Brillante (Comprable con oro)
                mask_gold_frame = cv2.inRange(hsv, np.array([10, 120, 150]), np.array([40, 255, 255]))
                gold_pixels = cv2.countNonZero(mask_gold_frame)

                # Eliminamos la restricción de `mean_v > 90` porque algunos iconos son oscuros de por sí (ej. escudo de León)
                # Si tiene suficientes píxeles dorados puros en el marco, es comprable 100%.
                if gold_pixels > min_gold:
                    results.append({"coords": (sx, skill_y), "status": "COMPRABLE"})
                    continue

                # 3. Si no está comprada y no es comprable, verificar si es un candado gris (Bloqueada)
                # 3. Si no está comprada y no es comprable, verificar si es un candado gris (Bloqueada)
                # 3. Revisar el fondo de la casilla (Descubrimiento del usuario)
                # El juego usa #0A0A0A (V~10) para el fondo si está bloqueada/inasequible.
                # Usa #333333 (V~51) para el fondo si es comprable pero no es la siguiente.
                # Extraemos el color más oscuro de la imagen (el percentil 10) que corresponde al fondo de la caja.
                v_channel = hsv[:, :, 2]
                p10 = np.percentile(v_channel, 10)
                
                if p10 < 25:
                    # Fondo negro puro #0A0A0A
                    results.append({"coords": (sx, skill_y), "status": "BLOQUEADA"})
                elif p10 < 80:
                    # Fondo gris oscuro #333333
                    # Es comprable, así que la devolvemos como COMPRABLE para que la IA la pinche.
                    results.append({"coords": (sx, skill_y), "status": "COMPRABLE"})

        return results

    def count_bought_hero_skills(self, frame_rgb: np.ndarray) -> int:
        """Cuenta con precisión el número de habilidades de héroe con status COMPRADA usando detección por slots exactos.
        NO busca contornos verdes aleatorios en el panel (que capturarían textos de oro, bordes de botones, etc.)."""
        all_skills = self.detect_hero_skills_detailed(frame_rgb)
        return sum(1 for s in all_skills if s["status"] == "COMPRADA")

    def detect_buyable_hero_skills(self, frame_rgb: np.ndarray) -> List[Tuple[float, float]]:
        """Devuelve únicamente las coordenadas de habilidades de héroe que están COMPRABLES."""
        all_skills = self.detect_hero_skills_detailed(frame_rgb)
        return [s["coords"] for s in all_skills if s["status"] == "COMPRABLE"]

    def detect_hero_skill_icons(self, frame_rgb: np.ndarray) -> List[Tuple[float, float]]:
        """Alias para compatibilidad."""
        return self.detect_buyable_hero_skills(frame_rgb)












    @staticmethod
    def panel_vertical_shift(before_rgb: np.ndarray, after_rgb: np.ndarray,
                             max_shift_rel: float = 0.6, min_gain: float = 0.3) -> int:
        """
        M6: ¿se desplazó verticalmente el contenido entre dos recortes del panel de héroes?
        Busca el desplazamiento vertical s que mejor encaja after[y] con before[y + s].
        Devuelve s en filas del recorte original (> 0: el contenido subió = scroll abajo;
        < 0: scroll arriba) o 0 si no hay un desplazamiento claro. Un botón que solo cambia
        de color no desplaza nada, así que da 0.
        """
        if before_rgb is None or after_rgb is None or before_rgb.shape != after_rgb.shape or before_rgb.size == 0:
            return 0
        h0 = before_rgb.shape[0]
        # Reducir para que sea rápido (ancho 64) manteniendo la proporción
        small_w = 64
        small_h = max(8, int(round(h0 * small_w / float(before_rgb.shape[1]))))
        g1 = cv2.resize(cv2.cvtColor(before_rgb, cv2.COLOR_RGB2GRAY), (small_w, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        g2 = cv2.resize(cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY), (small_w, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)

        def cost(shift: int) -> float:
            if shift >= 0:
                a, b = g1[shift:], g2[:small_h - shift]
            else:
                a, b = g1[:small_h + shift], g2[-shift:]
            return float(np.mean(np.abs(a - b)))

        base = cost(0)
        if base < 1.0:  # imagen prácticamente igual
            return 0
        max_shift = int(small_h * max_shift_rel)
        best_shift, best_cost = 0, base
        for shift in range(-max_shift, max_shift + 1):
            if shift == 0:
                continue
            c = cost(shift)
            if c < best_cost:
                best_shift, best_cost = shift, c
        min_shift = max(2, int(0.02 * small_h))
        if abs(best_shift) < min_shift or best_cost > base * (1.0 - min_gain):
            return 0
        return int(round(best_shift * h0 / float(small_h)))

    def detect_boss_timer(self, frame_rgb: np.ndarray) -> bool:
        """
        Detecta mediante OpenCV si el indicador de tiempo del Boss (reloj + texto "XX.X s")
        está activo en la pantalla en la región exacta del cuadro bajo la calavera.
        ROI Calibrado: Y rel [0.215, 0.265], X rel [0.705, 0.795].
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return False

        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h, w = frame_rgb.shape[:2]
        # Región milimétrica justo debajo del contador de monstruos
        y1, x1, y2, x2 = int(0.215 * h), int(0.705 * w), int(0.265 * h), int(0.795 * w)
        roi = frame_rgb[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

        # 1. Filtrar el icono circular del reloj (rojo/azul del temporizador)
        lower_red1 = np.array([0, 100, 120], dtype=np.uint8)
        upper_red1 = np.array([15, 255, 255], dtype=np.uint8)
        lower_red2 = np.array([165, 100, 120], dtype=np.uint8)
        upper_red2 = np.array([180, 255, 255], dtype=np.uint8)
        mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

        # 2. Filtrar el texto blanco brillante del temporizador ("XX.X s")
        lower_white = np.array([0, 0, 220], dtype=np.uint8)
        upper_white = np.array([180, 30, 255], dtype=np.uint8)
        mask_white = cv2.inRange(hsv, lower_white, upper_white)

        active_timer_pixels = cv2.countNonZero(mask_red) + cv2.countNonZero(mask_white)
        # Requiere al menos 90 píxeles activos combinados en la zona estricta del reloj
        return active_timer_pixels > px_area(90, h, w)

    def detect_zone_number_from_screen(self, frame_rgb: np.ndarray) -> Optional[int]:
        """
        Lee directamente de la pantalla mediante OCR y OpenCV el número exacto del nivel actual (e.g. 'Desierto Nv. 17' -> 17).
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return None

        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h, w = frame_rgb.shape[:2]
        # ROI de la cabecera de nivel centrada (ampliado a la derecha para niveles altos): Y rel [0.115, 0.175], X rel [0.55, 0.92]
        crop = frame_rgb[int(0.115 * h):int(0.175 * h), int(0.55 * w):int(0.92 * w)]
        if crop.size == 0:
            return None

        try:

            # Escalar x2 mejora drásticamente la lectura de EasyOCR para fuentes pequeñas
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            gray_2x = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            
            results = get_ocr_reader().readtext(gray_2x, detail=0)
            text = " ".join(results)
            import re
            
            # Buscar cualquier número en el texto. En esta zona de la pantalla, los únicos números son los del nivel.
            matches = re.findall(r'\d+', text)
            if matches:
                # Tomar el PRIMER número encontrado, ya que la zona está en la parte superior izquierda.
                # Tomar el último provocaba que a veces leyera la vida del monstruo u otros números por debajo.
                val = int(matches[0]) 
                if 1 <= val <= 9999:
                    return val
        except Exception as e:
            warn_ocr_failure_once(e)



        return None

    def read_zone_number_alt(self, frame_rgb: np.ndarray) -> Optional[int]:
        """
        M4: segunda lectura de la zona con OTRO tratamiento de imagen (x3 y blanco/negro con Otsu),
        para confirmar saltos raros. Un OCR sobre la misma imagen repite el mismo error; con otro
        tratamiento es menos probable que se equivoque igual.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return None
        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))
        h, w = frame_rgb.shape[:2]
        crop = frame_rgb[int(0.115 * h):int(0.175 * h), int(0.55 * w):int(0.92 * w)]
        if crop.size == 0:
            return None
        try:
            import re
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            gray_3x = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            _, binary = cv2.threshold(gray_3x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            text = " ".join(get_ocr_reader().readtext(binary, detail=0))
            # Preferir el número que va detrás de "Nv"; si no aparece, el primer número
            after_nv = re.findall(r'[Nn][Vv]\.?\s*(\d+)', text)
            matches = after_nv or re.findall(r'\d+', text)
            if matches:
                val = int(matches[0])
                if 1 <= val <= 9999:
                    return val
        except Exception as e:
            warn_ocr_failure_once(e)
        return None

    def detect_hero_souls_to_ascend(self, frame_rgb: np.ndarray) -> Optional[int]:
        """
        Lee el texto del panel superior derecho de los héroes (en la cabecera marrón)
        para saber cuántas 'Almas de héroe' se obtendrán al ascender (ej: '+7 tras ascensión').
        Devuelve el número entero si lo encuentra, o None en caso contrario.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return None

        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h, w = frame_rgb.shape[:2]
        
        # ROI ajustado a la caja marrón superior derecha del panel de héroes (según la captura del usuario)
        y1, y2 = int(0.23 * h), int(0.32 * h)
        x1, x2 = int(0.32 * w), int(0.44 * w)
        crop = frame_rgb[y1:y2, x1:x2]
        
        if crop.size == 0:
            return None

        try:

            # Escalar x2 mejora drásticamente la lectura de EasyOCR
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            gray_2x = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            
            results = get_ocr_reader().readtext(gray_2x, detail=0)
            text = " ".join(results).lower()
            
            import re
            # Buscar el patrón de "+\d+ tras ascensión", tolerando errores del OCR
            match = re.search(r'\+(\d+)\s*(tras|ascens)', text)
            if match:
                return int(match.group(1))
        except Exception as e:
            warn_ocr_failure_once(e)

        return None

    def is_auto_progression_off(self, frame_rgb: np.ndarray) -> bool:
        """
        Detecta si el botón de Progresión Automática (Bota alada en la parte derecha) está APAGADO.
        Cuando está apagado, tiene un símbolo de prohibición rojo muy llamativo encima.
        ROI: Y rel [0.20, 0.35], X rel [0.83, 0.95].
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return False

        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h, w = frame_rgb.shape[:2]
        y1, x1, y2, x2 = int(0.20 * h), int(0.83 * w), int(0.35 * h), int(0.95 * w)
        roi = frame_rgb[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        
        # Filtro para el símbolo de prohibición rojo (rojo puro/fuerte)
        lower_red1 = np.array([0, 150, 100], dtype=np.uint8)
        upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
        lower_red2 = np.array([170, 150, 100], dtype=np.uint8)
        upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

        mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
        red_pixels = cv2.countNonZero(mask_red)
        # Si vemos bastantes píxeles rojos en esa zona exacta, la bota está apagada
        return red_pixels > px_area(30, h, w)

    # Zonas con botones fijos del juego donde una mancha roja con blanco NO es la X de un popup (A3).
    # (x_min, x_max, y_min, y_max) en coordenadas relativas del centro detectado.
    POPUP_EXCLUDED_ZONES = (
        (0.70, 0.81, 0.20, 0.28),   # reloj del jefe
        (0.00, 0.30, 0.00, 1.00),   # panel izquierdo (pestañas, héroes, mercenarios...)
        (0.92, 1.00, 0.00, 1.00),   # columna derecha: portal de ascensión y botones fijos
        (0.83, 0.95, 0.20, 0.35),   # bota de progresión automática
    )

    @staticmethod
    def _looks_like_x(mask_white: np.ndarray) -> bool:
        """
        ¿La parte blanca dibuja una X? Debe haber blanco en las dos diagonales y poco blanco en
        la cruz recta (+) fuera del centro. Un número, una moneda o un brillo no cumplen las dos cosas.
        """
        hh, ww = mask_white.shape[:2]
        n = min(hh, ww)
        if n < 8:
            return False
        m = cv2.resize(mask_white, (n, n), interpolation=cv2.INTER_NEAREST) > 0
        # Engordar un poco para tolerar trazos finos
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        idx = np.arange(int(0.28 * n), int(0.72 * n))
        diag1 = float(np.mean(m[idx, idx]))
        diag2 = float(np.mean(m[idx, n - 1 - idx]))
        mid = n // 2
        arm = np.arange(int(0.18 * n), int(0.34 * n))
        straight = float(np.mean(np.concatenate([
            m[arm, mid], m[n - 1 - arm, mid], m[mid, arm], m[mid, n - 1 - arm]
        ])))
        return diag1 >= 0.5 and diag2 >= 0.5 and straight <= 0.35

    def find_popup_close_candidates(self, frame_rgb: np.ndarray) -> List[Dict[str, Any]]:
        """
        A3: todas las manchas rojas/naranjas que podrían ser la X de cierre de un popup, con el motivo
        por el que se aceptan o se rechazan. Sirve para revisar capturas; la decisión la toma
        detect_popup_close_button (solo las 'ok').
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return []
        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))

        h_frame, w_frame = frame_rgb.shape[:2]
        hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)

        # Rojo brillante / naranja del botón X
        mask_red = cv2.inRange(hsv, np.array([0, 100, 100], dtype=np.uint8), np.array([30, 255, 255], dtype=np.uint8)) | \
                   cv2.inRange(hsv, np.array([160, 100, 100], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            # El botón de cerrar no es minúsculo ni gigante (hasta el 2 % de la pantalla)
            if not (px_area(150, h_frame, w_frame) < area < (h_frame * w_frame * 0.02)):
                continue
            x, y, w, h = cv2.boundingRect(c)
            aspect_ratio = float(w) / max(1, h)
            # Debe ser más o menos cuadrado (la base de la X es un círculo)
            if not (0.7 < aspect_ratio < 1.3):
                continue
            center = ((x + w / 2.0) / w_frame, (y + h / 2.0) / h_frame)
            cand = {"center": center, "bbox": (x, y, w, h), "status": "ok"}
            candidates.append(cand)

            # Las X de popup están en la mitad superior de la pantalla
            if center[1] >= 0.6:
                cand["status"] = "abajo"
                continue
            if any(x0 <= center[0] <= x1 and y0 <= center[1] <= y1 for x0, x1, y0, y1 in self.POPUP_EXCLUDED_ZONES):
                cand["status"] = "zona_fija"
                continue
            # Círculo relleno (~78 % de su caja) o cuadrado redondeado (~90-95 %); un anillo o una forma rara, mucho menos
            fill = area / float(max(1, w * h))
            if not (0.55 <= fill <= 0.96):
                cand["status"] = f"no_circulo_{fill:.2f}"
                continue
            roi_hsv = hsv[y:y + h, x:x + w]
            mask_white = cv2.inRange(roi_hsv, np.array([0, 0, 180], dtype=np.uint8), np.array([180, 80, 255], dtype=np.uint8))
            white_pixels = cv2.countNonZero(mask_white)
            # La X blanca ocupa entre el 5 % y el 45 % de la caja
            if not ((w * h * 0.05) < white_pixels < (w * h * 0.45)):
                cand["status"] = "blanco_fuera_de_rango"
                continue
            if not self._looks_like_x(mask_white):
                cand["status"] = "no_es_x"
                continue
        return candidates

    def detect_popup_close_button(self, frame_rgb: np.ndarray) -> Optional[Tuple[float, float]]:
        """
        Devuelve el centro relativo de la X de cierre de un popup, o None.
        A3: antes valía cualquier mancha roja/naranja casi cuadrada con algo blanco (miles de clics
        falsos en los logs). Ahora exige círculo + X de verdad y excluye las zonas con botones fijos.
        El entorno además comprueba que siga en el mismo sitio en una segunda captura.
        """
        for cand in self.find_popup_close_candidates(frame_rgb):
            if cand["status"] == "ok":
                return cand["center"]
        return None

    def is_on_wrong_tab(self, frame_rgb: np.ndarray) -> bool:
        """
        Detecta si el panel izquierdo NO muestra la pestaña de Héroes.
        Comprueba si hay botones azules '+NV' o texto de héroes en la zona habitual.
        Si no hay NADA azul/verde en el panel de héroes, probablemente estamos en otra pestaña
        (Mercenarios, Logros, etc.).
        ROI: Panel izquierdo Y [0.30, 0.95], X [0.0, 0.15]
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return False
            
        if frame_rgb.ndim == 3 and frame_rgb.shape[0] in (1, 3, 4):
            frame_rgb = np.transpose(frame_rgb, (1, 2, 0))
            
        h, w = frame_rgb.shape[:2]
        # Zona donde deberían estar los botones azules "+NV" de héroes
        y1, x1, y2, x2 = int(0.30 * h), int(0.0 * w), int(0.95 * h), int(0.15 * w)
        roi = frame_rgb[y1:y2, x1:x2]
        if roi.size == 0:
            return False
            
        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        
        # Buscar azul brillante (botones +NV comprables)
        lower_blue = np.array([90, 120, 140], dtype=np.uint8)
        upper_blue = np.array([125, 255, 255], dtype=np.uint8)
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
        blue_pixels = cv2.countNonZero(mask_blue)
        
        # Buscar verde brillante (botones +NV comprables verdes de bajo nivel)
        lower_green = np.array([35, 100, 140], dtype=np.uint8)
        upper_green = np.array([85, 255, 255], dtype=np.uint8)
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        green_pixels = cv2.countNonZero(mask_green)
        
        total_interactive_pixels = blue_pixels + green_pixels

        # Hay botones azules/verdes: es la pestaña de Héroes
        if total_interactive_pixels >= px_area(50, h, w):
            return False
        # M9: sin oro todos los botones +NV están grises, pero siguen ahí. Si se ven, es la pestaña
        # de Héroes (antes esto se tomaba por "pestaña incorrecta" y se hacía un clic en cada paso).
        return len(self.detect_grey_upgrade_buttons(frame_rgb)) == 0



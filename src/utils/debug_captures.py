"""
Capturas de depuración para revisar a mano las detecciones de visión (A3, M6, M9).
Se guardan en logs/debug_captures/<etiqueta>/ (logs/ no se sube a git), con un tope por etiqueta
para no llenar el disco. Desactivar con la variable de entorno CH_DEBUG_CAPTURES=0.
"""
import datetime
import os
from typing import Dict, Optional

import cv2
import numpy as np

DEBUG_DIR = os.path.join("logs", "debug_captures")
_saved: Dict[str, int] = {}


def debug_captures_enabled() -> bool:
    return os.environ.get("CH_DEBUG_CAPTURES", "1") != "0"


def save_debug_capture(
    tag: str,
    frame_rgb: Optional[np.ndarray],
    note: str = "",
    max_per_tag: int = 150,
    scale: float = 0.5,
    mark_rel: Optional[tuple] = None,
) -> Optional[str]:
    """
    Guarda frame_rgb (H, W, 3 en RGB) como JPEG reducido. mark_rel=(x_rel, y_rel) dibuja un círculo
    donde se detectó algo. Devuelve la ruta o None si no se guardó. Nunca lanza excepciones.
    """
    if frame_rgb is None or not debug_captures_enabled():
        return None
    if _saved.get(tag, 0) >= max_per_tag:
        return None
    try:
        img = cv2.cvtColor(np.ascontiguousarray(frame_rgb), cv2.COLOR_RGB2BGR)
        if mark_rel is not None:
            h, w = img.shape[:2]
            center = (int(mark_rel[0] * w), int(mark_rel[1] * h))
            cv2.circle(img, center, max(12, w // 60), (255, 0, 255), 3)
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        folder = os.path.join(DEBUG_DIR, tag)
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_note = "".join(c if c.isalnum() or c in "-_." else "_" for c in note)[:60]
        path = os.path.join(folder, f"{stamp}_{safe_note}.jpg" if safe_note else f"{stamp}.jpg")
        if cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            _saved[tag] = _saved.get(tag, 0) + 1
            return path
    except Exception:
        pass
    return None

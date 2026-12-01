"""Small drawing helpers shared by the live viewer and the sweep tool."""
from __future__ import annotations

import cv2
import numpy as np


def colorize(depth_mm: np.ndarray, near: float = 40.0, far: float = 400.0) -> np.ndarray:
    """Depth [mm] → BGR image (near = red, far = blue, no data = black)."""
    d = np.clip((depth_mm.astype(np.float32) - near) / max(far - near, 1.0), 0, 1)
    img = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[depth_mm == 0] = 0
    return img


def put_lines(img, lines, origin=(10, 26), step=29, scale=0.55):
    """Draw ``[(text, bgr), ...]`` with a dark outline so it reads on any background."""
    x, y = origin
    for i, (text, color) in enumerate(lines):
        p = (x, y + step * i)
        cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

"""讀寫影像。用位元組讀寫，Windows 的中文路徑也能用。影像一律是 RGB。"""
from pathlib import Path
import cv2
import numpy as np


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), 1)[..., ::-1].copy()


def load(path):
    return decode(Path(path).read_bytes())


def save_png(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    x = img if img.ndim == 2 else img[..., ::-1]
    Path(path).write_bytes(cv2.imencode(".png", x)[1].tobytes())

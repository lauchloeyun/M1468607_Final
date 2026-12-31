"""UDUP（2023）：把同一塊 30×30 圖案像貼磁磚一樣鋪滿背景，沒有藏任何編號。
圖案 advpatch_27.png 取自 UAW 作者公開的程式庫（MIT 授權，見本資料夾 LICENSE），不是本專題訓練的。"""
from pathlib import Path
import numpy as np
from common.io import load

HERE = Path(__file__).resolve().parent


def pattern():
    return load(HERE / "advpatch_27.png")


def embed(img):
    p = pattern()
    h, w = img.shape[:2]
    tiled = np.tile(p, (h // 30 + 1, w // 30 + 1, 1))[:h, :w]            # 同一塊重複平鋪
    background = img.astype(int).sum(-1) >= 216 * 3                      # 只鋪在淺色背景，文字保持原樣
    return np.where(background[..., None], tiled, img).astype(np.uint8)

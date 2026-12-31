"""Metric definitions (denominators are documented in docs/METRICS.md)."""
from __future__ import annotations
import numpy as np
from skimage.metrics import structural_similarity


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def ssim(a, b):
    return float(structural_similarity(a, b, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def counts(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    return dict(tp=int((p & g).sum()), fp=int((p & ~g).sum()), fn=int((~p & g).sum()), tn=int((~p & ~g).sum()))


def scores(tp, fp, fn, tn):
    """nan = undefined (zero denominator); undefined values are excluded from means and counted."""
    d = lambda a, b: a / b if b else float("nan")
    return dict(precision=d(tp, tp + fp), recall=d(tp, tp + fn), f1=d(2 * tp, 2 * tp + fp + fn),
                iou=d(tp, tp + fp + fn), fpr=d(fp, fp + tn))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, q = k / n, z * z / n
    c, h = (p + q / 2) / (1 + q), z * np.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return max(0, c - h), min(1, c + h)

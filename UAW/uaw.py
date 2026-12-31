"""NumPy port of the official UAW embedding and extraction (github.com/yfjn/UAW, commit 4d1ba08,
MIT License, Copyright (c) 2025 Fangjun Yan; see LICENSE in this folder).

The algorithm follows UAWUP/eval_watermark/{embed_utils,extract_utils}.py; only the implementation is
vectorised. Adapted for this project to optionally return grid alignment.
Images are uint8 RGB. Templates: the authors' released pair, iteration 27 (MUI 0.09)."""
from __future__ import annotations
from collections import Counter
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from scipy import fft as sfft

S, G = 30, 8
DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def templates():
    f = lambda k: cv2.imdecode(np.frombuffer((DIR / f"advpatch{k}_27.png").read_bytes(), np.uint8), 1)[..., ::-1]
    return f(1).copy(), f(2).copy()                     # bit 0, bit 1


def mui():
    return float(np.mean([1 - t.mean() / 255 for t in templates()]))


def embed(rgb, bits):
    """Bit mapping -> mirrored tiling -> replace every pixel with mean RGB >= 216 by the underpainting."""
    t = templates()
    p = np.vstack([np.hstack([t[int(b)] for b in row]) for row in np.asarray(bits).reshape(G, G)])
    q = np.vstack([np.hstack([p, p[:, ::-1]]), np.hstack([p[::-1], p[::-1, ::-1]])])
    h, w = rgb.shape[:2]
    u = np.tile(q, (h // q.shape[0] + 1, w // q.shape[1] + 1, 1))[:h, :w]
    paper = rgb.astype(np.int32).sum(-1) >= 216 * 3
    return np.where(paper[..., None], u, rgb).astype(np.uint8)


def _mirror(a, b):
    """sum over rows and k of a[j-1-k]*b[j+k] + b[j-1-k]*a[j+k], for every column boundary j (via FFT)."""
    W = a.shape[-1]
    n = sfft.next_fast_len(2 * W, real=True)
    f = lambda z: sfft.rfft(z, n, axis=-1)
    spec = (f(a) * f(b)).reshape(-1, n // 2 + 1).sum(0)
    full = sfft.irfft(spec, n)
    j = np.arange(1, W)
    return full[2 * j - 1].astype(np.float64)


def _symmetry(img, bg):
    """Eq. (13): zero-centred symmetry over background pixels, about every column boundary.

    Speed-up over the original O(W^2 H) loops: mirror products are convolutions. The two one-sided cross
    terms are replaced by their average, after centring on the background mean; the neglected part is
    (m2-m1)*(L-R)/2 and is second order."""
    C, H, W = img.shape
    g = np.float32((img * bg).sum() / max(bg.sum() * C, 1))
    a = (img - g) * bg
    s11, s1, s0 = _mirror(a, a) / 2, _mirror(a.sum(0), bg) / 2, _mirror(bg, bg) / 2
    c1 = np.r_[0, np.cumsum(img.sum((0, 1), dtype=np.float64))]
    c2 = np.r_[0, np.cumsum((img.astype(np.float64) ** 2).sum((0, 1)))]
    j = np.arange(1, W)
    d = np.minimum(j, W - j)
    n = C * H * d

    def stat(lo, hi):
        mean = (c1[hi] - c1[lo]) / n
        return mean - g, np.sqrt(np.maximum((c2[hi] - c2[lo]) - n * mean ** 2, 0) / np.maximum(n - 1, 1)) + 1e-10
    (m1, d1), (m2, d2) = stat(j - d, j), stat(j, j + d)
    out = np.zeros(W, np.float32)
    out[1:] = (s11 - (m1 + m2) * s1 + m1 * m2 * C * s0) / (d1 * d2) / n
    return out


def _peaks(sig, k):
    """Eq. (14) as implemented by the authors: best local peak in each of k segments."""
    n = len(sig)
    score = np.empty(n, np.float32)
    score[1:-1] = ((sig[1:-1] - sig[:-2]) + (sig[1:-1] - sig[2:])) / 2
    score[0], score[-1] = sig[0] - sig[1], sig[-1] - sig[-2]
    size = n // k
    return [i * size + int(np.argmax(score[i * size:(i + 1) * size if i < k - 1 else n])) for i in range(k)]


def _axis(sig, n, repeats):
    pk = _peaks(sig, (repeats or n // S // G) + 1)
    diffs = [b - a for a, b in zip(pk, pk[1:]) if b - a > 2]
    if len(pk) < 2 or not diffs:
        raise ValueError("no block size")
    size = Counter(diffs).most_common(1)[0][0]
    f = Counter(p % size for p in pk)
    return size, min(k for k, v in f.items() if v == max(f.values()))


@lru_cache(maxsize=1)
def _bank():
    """Templates pushed through the 8 flip/rotation states: rows 2*state + bit, z-scored."""
    idx = np.arange(S * S).reshape(S, S)
    r1, r3 = np.rot90(idx, 1), np.rot90(idx, -1)
    inv = [idx, idx[:, ::-1], idx[::-1], idx[::-1, ::-1], r1[:, ::-1], r1, r3, r3[:, ::-1]]
    rows = []
    for perm in inv:
        for t in templates():
            z = t.reshape(-1, 3).astype(np.float32) / 255
            b = np.empty_like(z)
            b[perm.ravel()] = z
            rows.append(b.ravel())
    b = np.array(rows)
    b -= b.mean(1, keepdims=True)
    return b / (b.std(1, ddof=1, keepdims=True) + 1e-10), inv


def extract(rgb, repeats=None, sync=None):
    """64 bits as an 8x8 array, or None if synchronisation raises. There is no built-in validity check.

    repeats = (columns, rows) of watermark blocks. None: estimated from the size as in extract_dir.py, which
    assumes no rescaling. The authors' robustness script (extract_noise.py) passes this number in."""
    img = rgb.transpose(2, 0, 1).astype(np.float32) / 255
    h, w = img.shape[1:]
    bg = ((.299 * img[0] + .587 * img[1] + .114 * img[2]) > .604).astype(np.float32)
    try:
        bw, x = _axis(_symmetry(img, bg), w, repeats and repeats[0])
        bh, y = _axis(_symmetry(img.transpose(0, 2, 1), bg.T), h, repeats and repeats[1])
    except ValueError:
        return None
    if sync is not None: sync.update(x=x,y=y,bw=bw,bh=bh)
    T = S * G
    if bw != T or bh != T:
        fy, fx = T / bh, T / bw
        nh, nw = round(h * fy), round(w * fx)
        if nh * nw > 6e7 or nh < S or nw < S:
            return None
        z = cv2.resize(img.transpose(1, 2, 0), (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = np.floor(z * 255).clip(0, 255).transpose(2, 0, 1) / np.float32(255)
        x, y = round(x * fx), round(y * fy)
    Y, X, img = y // S, x // S, img[:, y % S:, x % S:]
    R, C = img.shape[1] // S, img.shape[2] // S
    if R < 1 or C < 1:
        return None
    # rows are completed from their mirror image, as in watermark_block_state_determination
    new, mask = img.copy(), [(i % 2 == 1) if Y % 2 else (i % 2 == 0) for i in range(R)]
    for i in range(R):
        f = i + (G * 2 - 1 - ((i - Y) % G) * 2)
        if 0 <= f < R and mask[i] != mask[f]:
            src, dst = (i, f) if mask[i] else (f, i)
            new[:, dst * S:(dst + 1) * S] = img[:, src * S:(src + 1) * S][:, ::-1]
            mask[dst] = True
    blk = new[:, :R * S, :C * S].reshape(3, R, S, C, S).transpose(1, 3, 2, 4, 0).reshape(R * C, -1)
    bank, inv = _bank()
    sim = (blk @ bank.T).reshape(R, C, 8, 2)              # block mean/scale cancel in every comparison
    state = sim.max(3).argmax(2)
    votes, total = np.zeros((G, G), int), np.zeros((G, G), int)
    used = np.zeros((R, C), bool)
    cells = np.arange(G * G).reshape(G, G)
    big = [cells, cells[:, ::-1], cells[::-1], cells[::-1, ::-1], np.rot90(cells, 1)[:, ::-1], np.rot90(cells, 1),
           np.rot90(cells, -1), np.rot90(cells, -1)[:, ::-1]]
    bit = sim[..., 1] > sim[..., 0]                       # [R, C, state]
    for i in range(Y % G, R - G + 1, G):
        for j in range(X % G, C - G + 1, G):
            st = int(np.bincount(state[i:i + G, j:j + G].ravel(), minlength=8).argmax())
            votes += bit[i:i + G, j:j + G, st].ravel()[big[st]]
            total += 1
            used[i:i + G, j:j + G] = True
    for i, j in np.argwhere(~used):
        st, a, b = state[i, j], (i - Y) % G, (j - X) % G
        a, b = G - 1 - a if st in (2, 3) else a, G - 1 - b if st in (1, 3) else b
        votes[a, b] += bit[i, j, st]
        total[a, b] += 1
    return (votes * 2 > total).astype(np.uint8)


def id_bits(doc_id):
    return np.unpackbits(np.frombuffer(int(doc_id).to_bytes(8, "big"), np.uint8)).reshape(G, G)


def bits_id(bits):
    return int.from_bytes(np.packbits(np.asarray(bits, np.uint8).ravel()).tobytes(), "big")

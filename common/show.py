"""畫圖用的小工具。中文字型放在 common/fonts，Windows、Mac、Colab 都不用另外安裝。"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from UAW_Tag import seam

_font = Path(__file__).resolve().parent / "fonts" / "NotoSansTC-Regular.otf"
font_manager.fontManager.addfont(str(_font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(_font)).get_name(), "axes.unicode_minus": False,
                     "font.size": 13, "axes.titlesize": 15, "figure.dpi": 100, "figure.facecolor": "white"})
RED, PURPLE = "#d32020", "#7a2fb0"


def images(items, height=6, zoom=None, captions=None, smooth=True):
    """並排顯示幾張圖。zoom=(上, 下, 左, 右) 只看這個範圍。"""
    items = list(items.items())
    crop = (lambda x: x[zoom[0]:zoom[1], zoom[2]:zoom[3]]) if zoom else (lambda x: x)
    ratio = [crop(x).shape[1] / crop(x).shape[0] for _, x in items]
    fig, ax = plt.subplots(1, len(items), figsize=(sum(ratio) * height + .3 * len(items), height + .6), width_ratios=ratio, squeeze=False)
    for k, (a, (name, x)) in enumerate(zip(ax[0], items)):
        a.imshow(crop(x), interpolation="antialiased" if smooth else "nearest")
        a.set_title(name)
        a.set_xticks([]), a.set_yticks([])
        if captions:
            a.set_xlabel(captions[k])
    fig.tight_layout()
    return fig, ax[0]


def red_boxes(ax, bad, shape, offset=(0, 0), lw=1.8):
    """把標籤對不上的區塊用紅框標出來。"""
    for b, (y, x, v, u, _) in zip(bad, seam.rects(shape)):
        if b:
            ax.add_patch(Rectangle((x - offset[1] - .5, y - offset[0] - .5), u - x, v - y, fill=False, ec=RED, lw=lw))


def window(p, pad=45, shape=(1525, 1031)):
    """某一組修改位置附近的範圍，方便放大看。"""
    t, l, h, w = (int(p[k]) for k in ("top", "left", "height", "width"))
    return max(t - pad, 0), min(t + h + pad, shape[0]), max(l - pad, 0), min(l + w + pad, shape[1])


def id_grid(bits, doc_id, zero, one):
    """左邊是 8×8 的文件編號，右邊是換成兩種圖案的樣子。"""
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].imshow(bits, cmap="Blues", vmin=0, vmax=1.6)
    ax[0].set_title(f"文件編號 {doc_id:016X}")
    for (r, c), b in np.ndenumerate(bits):
        ax[0].text(c, r, b, ha="center", va="center", fontsize=15)
    ax[1].imshow(np.vstack([np.hstack([one if b else zero for b in row]) for row in bits]))
    ax[1].set_title("換成 UAW 的兩種圖案")
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    plt.show()


def examples(before, edited, edits):
    """上排是改之前，下排是 AI 改過之後。edited = {編號: 影像}"""
    fig, ax = plt.subplots(2, len(edited), figsize=(5.2 * len(edited), 6), squeeze=False)
    for k, (i, img) in enumerate(edited.items()):
        t, l, h, w = (int(edits[i][c]) for c in ("top", "left", "height", "width"))
        cy, cx = t + h // 2, max(l + w // 2, 125)
        for a, x in zip(ax[:, k], (before, img)):
            a.imshow(x[cy - 62:cy + 62, cx - 125:cx + 125])
            a.set_xticks([]), a.set_yticks([])
        ax[0, k].set_title(edits[i]["category"])
    ax[0, 0].set_ylabel("改之前"), ax[1, 0].set_ylabel("AI 改過之後")
    fig.tight_layout()
    plt.show()


def result(before, edited, bad, zoom):
    """改之前、改過之後、系統標出的位置。"""
    _, ax = images({"改之前": before, "AI 改過之後": edited, "系統標出的位置": edited}, height=4, zoom=zoom)
    red_boxes(ax[2], bad, edited.shape, offset=(zoom[0], zoom[2]), lw=2.5)
    plt.show()


def cases(checked, edits):
    """一次看多張：每張放大修改位置附近，紅框是標籤對不上的區塊。第一排、第二排是同一種修改位置。"""
    ids = sorted(checked)
    order = ids[::2] + ids[1::2]
    n = (len(ids) + 1) // 2
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.6), squeeze=False)
    for a in axes.flat:
        a.axis("off")
    for a, i in zip(axes.flat, order):
        img, r = checked[i]
        z = window(edits[i], pad=40)
        a.imshow(img[z[0]:z[1], z[2]:z[3]])
        a.set_title(f"{i:02d}　{edits[i]['category']}\n標出 {r['failed_blocks']} 塊，實際改變 {r['changed_blocks']} 塊")
        if r["bad"] is not None:
            red_boxes(a, r["bad"], img.shape, offset=(z[0], z[2]))
    fig.tight_layout()
    plt.show()


def anomaly_window(boxes, shape, pad=45):
    """從異常區塊邊界決定畫面範圍，無異常時顯示全圖。"""
    h, w = shape[:2]
    if not boxes:
        return 0, h, 0, w
    top, left, bottom, right = zip(*boxes)
    return (max(0, min(top) - pad), min(h, max(bottom) + pad),
            max(0, min(left) - pad), min(w, max(right) + pad))


def compare_methods(pages, bad, zoom):
    """對照同一組改圖。僅加標籤組有逐塊驗證結果，其他兩組沒有定位輸出。"""
    items = {"UDUP": pages["UDUP"], "UAW": pages["UAW"], "UAW 加入標籤": pages["UAW_Tag"]}
    captions = ["不支援竄改定位", "不支援竄改定位", f"標出 {int(bad.sum())} 個異常區塊"]
    _, axes = images(items, height=4, zoom=zoom, captions=captions)
    red_boxes(axes[2], bad, pages["UAW_Tag"].shape, offset=(zoom[0], zoom[2]), lw=2.5)
    plt.show()

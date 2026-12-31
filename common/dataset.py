"""Reproducible synthetic text documents. All names, IDs, scores and sentences are fictional."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .io import save_png

FONTS = Path(__file__).resolve().parent / "fonts"
ZH = ["NotoSansTC-Regular.otf", "NotoSerifTC-Regular.otf"]
EN = ["LiberationSans-Regular.ttf", "LiberationSerif-Regular.ttf", "LiberationMono-Regular.ttf"]
CATS = ["chinese", "english", "mixed", "transcript", "exam", "layout"]
SIZES = [(1280, 1024), (1400, 1000), (1200, 896), (1754, 1240)]     # (height, width)

SUR, GIV = "陳林黃張李王吳劉蔡楊許鄭謝郭洪", "子宜家雅怡承書柏欣宥品翔語安哲彥筱晴睿妤"
EFN = "Alden Briony Corin Delia Edric Fenna Galen Hollis Isolde Jarek Kestrel Linnea".split()
ELN = "Ashdown Brackley Corwell Dunmere Eastlake Farrow Greystone Harwick Ivers Kenworth".split()
SZH = """本研究以合成文件作為實驗材料，所有內容均為虛構。
系統會先檢查輸入影像的尺寸與格式，再進行後續處理。
請於期限內完成表單填寫，並確認所有欄位皆正確無誤。
圖書館於週末調整開放時間，詳細資訊請參閱公告。
會議紀錄應包含日期、地點、出席人員與決議事項。
文件的版本編號有助於追蹤修改歷程與發送對象。
實驗結果顯示，不同的參數設定會影響整體表現。
申請人須檢附相關證明文件，逾期恕不受理。
校園網路維護期間，部分服務可能暫時無法使用。
每一份副本皆具有獨立的識別碼，以利後續查核。
若對內容有任何疑問，請與承辦單位聯繫。
資料保存期限為五年，期滿後將依規定銷毀。
課程內容涵蓋基礎理論、實務操作與專題討論。
本季預算執行率較去年同期略有提升。""".splitlines()
SEN = """All records in this document are synthetic and describe no real person.
The committee reviewed the proposal and requested two minor revisions.
Each copy carries a separate identifier for later inspection.
Please return the completed form to the registry before the deadline.
The laboratory will be closed for maintenance during the first week.
Results may vary depending on the selected parameters and image size.
A short summary of the discussion is attached to the final report.
Participants should bring printed material and a valid entry pass.
The archive keeps every revision for a period of five years.
Average response time decreased after the scheduler was replaced.
No additional budget is required for the second phase of the project.
The appendix lists all symbols and abbreviations used in the text.""".splitlines()
SUBJ = ["國文", "英文", "微積分", "線性代數", "普通物理", "計算機概論", "資料結構", "密碼學導論", "機率論", "作業系統", "離散數學", "演算法"]
QZH = ["請說明對稱式與非對稱式加密的主要差異。", "計算下列數列前 {a} 項的總和。", "若 x + {a} = {b}，求 x 的值。",
       "請列舉雜湊函數應具備的三項性質。", "說明二元搜尋的時間複雜度並舉例。", "一矩形長 {a} 公分、寬 {b} 公分，求其面積。"]
QEN = ["Define a message authentication code.", "Compute {a} x {b} and show your work.",
       "Explain the difference between a stack and a queue.", "Solve for x: {a}x = {b}."]


class Page:
    def __init__(self, h, w, rng, bg=255, ink=0):
        self.im = Image.new("L", (w, h), bg)
        self.d, self.h, self.w, self.rng, self.bg, self.ink = ImageDraw.Draw(self.im), h, w, rng, bg, ink
        self.fields = []

    def font(self, name, size):
        return ImageFont.truetype(str(FONTS / name), size)

    def text(self, x, y, s, font, size, kind="text", ink=None):
        f, ink = self.font(font, size), self.ink if ink is None else ink
        self.d.text((x, y), s, font=f, fill=ink)
        box = self.d.textbbox((x, y), s, font=f)
        self.fields.append(dict(kind=kind, text=s, x=int(x), y=int(y), font=font, size=int(size), ink=int(ink),
                                bbox=[int(np.floor(box[0])), int(np.floor(box[1])), int(np.ceil(box[2])), int(np.ceil(box[3]))]))
        return box[2]


def _names(rng):
    zh = rng.choice(list(SUR)) + "".join(rng.choice(list(GIV), 2, replace=False))
    return str(zh), f"{rng.choice(EFN)} {rng.choice(ELN)}"


def _wrap(p, words, font, size, width, joiner):
    f, line, lines = p.font(font, size), "", []
    for w in words:
        t = line + (joiner if line else "") + w
        if f.getlength(t) > width and line:
            lines.append(line)
            line = w
        else:
            line = t
    return lines + [line]


def _para(p, x, y, width, bottom, lang, fz, fe, size, lead):
    rng = p.rng
    while y + size * lead < bottom:
        zh = lang == "zh" or (lang == "mix" and rng.random() < .5)
        pool = SZH if zh else SEN
        s = [pool[i] for i in rng.choice(len(pool), int(rng.integers(2, 5)), replace=False)]
        lines = _wrap(p, list("".join(s)), fz, size, width, "") if zh else _wrap(p, " ".join(s).split(), fe, size, width, " ")
        for ln in lines:
            if y + size * lead > bottom:
                return
            p.text(x, y, ln, fz if zh else fe, size)
            y += size * lead
        y += size * .7


def _header(p, title, lang, fz, fe, size, m):
    rng, (zh, en) = p.rng, _names(p.rng)
    p.text(m, m, title, fz, int(size * 1.6))
    y = m + size * 3
    if lang == "en":
        x = p.text(m, y, "Name: ", fe, size)
        x = p.text(x, y, en, fe, size, "name")
        x = p.text(x + size * 2, y, "No. ", fe, size)
        p.text(x, y, str(rng.integers(10 ** 7, 10 ** 8)), fe, size, "number")
    else:
        x = p.text(m, y, "姓名：", fz, size)
        x = p.text(x, y, zh if lang == "zh" or rng.random() < .5 else en, fz, size, "name")
        x = p.text(x + size * 2, y, "編號：", fz, size)
        p.text(x, y, str(rng.integers(10 ** 7, 10 ** 8)), fz, size, "number")
    return y + size * 2.4


def make(cat, seed):
    rng = np.random.default_rng(seed)
    h, w = SIZES[rng.integers(len(SIZES))]
    bg = int(rng.choice([255, 255, 255, 250, 244]))
    p = Page(h, w, rng, bg, int(rng.choice([0, 0, 20, 45])))
    fz, fe = str(rng.choice(ZH)), str(rng.choice(EN))
    size, lead, m = int(rng.integers(18, 30)), float(rng.uniform(1.4, 2.0)), int(rng.integers(50, 100))
    if cat in ("chinese", "english", "mixed"):
        lang = dict(chinese="zh", english="en", mixed="mix")[cat]
        y = _header(p, dict(zh="內部通知文件", en="Internal Notice", mix="專案說明 Project Memo")[lang], lang, fz, fe, size, m)
        _para(p, m, y, w - 2 * m, h - m, lang, fz, fe, size, lead)
    elif cat == "transcript":
        y = _header(p, "模擬大學 學期成績單", "zh", fz, fe, size, m)
        cols = np.linspace(m, w - m, 5).astype(int)
        rh, top = int(size * 2), int(y)
        subs = rng.choice(SUBJ, int(rng.integers(7, 13)), replace=False)
        p.d.rectangle([m, top, w - m, top + rh], fill=int(bg * .9))
        for c, t in enumerate(["科目", "學分", "成績", "等第"]):
            p.text(cols[c] + 10, top + size * .35, t, fz, size)
        for i, sname in enumerate(subs, 1):
            sc, yy = int(rng.integers(45, 100)), top + i * rh + size * .35
            p.text(cols[0] + 10, yy, str(sname), fz, size)
            p.text(cols[1] + 10, yy, str(rng.integers(1, 5)), fz, size, "number")
            p.text(cols[2] + 10, yy, str(sc), fz, size, "score")
            p.text(cols[3] + 10, yy, "FFFFFFDCBAA"[sc // 10], fz, size)
        for i in range(len(subs) + 2):
            p.d.line([m, top + i * rh, w - m, top + i * rh], fill=90, width=1)
        for c in cols:
            p.d.line([c, top, c, top + (len(subs) + 1) * rh], fill=90, width=1)
        p.text(m, top + (len(subs) + 1.6) * rh, "本成績單為研究用模擬資料，不具任何效力。", fz, size)
    elif cat == "exam":
        y = _header(p, "模擬期末考試卷", "zh", fz, fe, size, m)
        x = p.text(m, y, "得分：", fz, size)
        p.text(x, y, str(rng.integers(40, 101)), fz, size, "score")
        y, i = y + size * 2.5, 1
        while y < h - m - size * 4:
            pool = QZH if rng.random() < .7 else QEN
            q = str(rng.choice(pool)).format(a=rng.integers(3, 40), b=rng.integers(41, 99))
            p.text(m, y, f"{i}. ({rng.choice([5, 10, 15])}%) {q}", fz, size)
            y += size * float(rng.uniform(2.5, 5))
            i += 1
    else:                                               # density / size / layout variety
        v = seed % 5
        if v == 0:                                      # dense small type
            y = _header(p, "Dense Layout 高密度文件", "mix", fz, fe, 15, 40)
            _para(p, 40, y, w - 80, h - 40, "mix", fz, fe, 13, 1.25)
        elif v == 1:                                    # sparse large type
            y = _header(p, "公告", "zh", fz, fe, 40, m)
            _para(p, m, y, w - 2 * m, h * .55, "zh", fz, fe, 40, 1.8)
        elif v == 2:                                    # two columns
            y = _header(p, "Two-column Article", "en", fz, fe, 20, m)
            cw = (w - 2 * m - 40) // 2
            for x in (m, m + cw + 40):
                _para(p, x, y, cw, h - m, "en", fz, fe, 17, 1.35)
        elif v == 3:                                    # shaded panels
            y = int(_header(p, "區塊排版 Panels", "mix", fz, fe, 22, m))
            ph = (h - m - y) // 3
            for k in range(3):
                p.d.rectangle([m, y + k * ph, w - m, y + (k + 1) * ph - 20], fill=[232, 214, bg][k], outline=120)
                _para(p, m + 20, y + k * ph + 15, w - 2 * m - 40, y + (k + 1) * ph - 40, "mix", fz, fe, 20, 1.5)
        else:                                           # mixed font sizes
            y = _header(p, "多種字級 Mixed Sizes", "mix", fz, fe, 24, m)
            for sz in (14, 20, 28, 36, 48):
                y2 = y + (h - m - y) / 3
                _para(p, m, y, w - 2 * m, y2, "mix", fz, fe, sz, 1.5)
                y = y2
    ids = np.random.default_rng([seed, 99]).integers(0, 256, 8, dtype=np.uint8).tobytes()
    meta = dict(category=cat, seed=int(seed), height=h, width=w, background=bg, ink=p.ink, font_zh=fz, font_en=fe,
                font_size=size, doc_id=ids.hex(), fields=p.fields)
    img = np.asarray(p.im).copy()
    meta["ink_ratio"] = float((img < bg * .6).mean())
    return img, meta


def build(root, per_cat, base_seed):
    root = Path(root)
    (root / "original").mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    out = []
    for ci, cat in enumerate(CATS):
        for i in range(per_cat):
            name = f"{cat}_{i:03d}"
            f = root / "meta" / f"{name}.json"
            if not f.exists():
                img, meta = make(cat, base_seed + 1000 * ci + i)
                save_png(root / "original" / f"{name}.png", img)
                f.write_text(json.dumps(dict(name=name, **meta), ensure_ascii=False, indent=1), encoding="utf-8")
            out.append(name)
    return out

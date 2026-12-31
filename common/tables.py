"""把檢查結果算成報告的 Table 1 和 Table 2，直接用 print 印成終端機的文字網格。數字全部由傳進來的結果計算。"""
from .evaluate import CATEGORIES, plan

NS = "Not supported"
REGION = dict(zip(CATEGORIES, ["Date", "Rank and numbers", "Body text", "Logo and issuer", "Border and blank"]))


def grid(header, rows, total=False):
    """印出文字網格。第一欄靠左，其他欄置中；欄名裡的 \\n 表示折成兩行；total=True 時最後一列上方用雙線。"""
    head = [h.split("\n") for h in header]
    lines = max(map(len, head))
    top = [[""] * (lines - len(h)) + h for h in head]                    # 欄名靠下對齊
    body = [[str(c) for c in r] for r in rows]
    w = [max(len(x) for x in top[k] + [r[k] for r in body]) for k in range(len(header))]
    rule = lambda ch: "+" + "+".join(ch * (n + 2) for n in w) + "+"
    text = lambda r: "|" + "|".join(f" {c.ljust(n) if k == 0 else c.center(n)} " for k, (c, n) in enumerate(zip(r, w))) + "|"
    out = [rule("-")] + [text([t[i] for t in top]) for i in range(lines)] + [rule("=")]
    for i, r in enumerate(body):
        out += [text(r), rule("=" if total and i == len(body) - 2 else "-")]
    print("\n".join(out))


def _count(rows, key):
    return f"{sum(r[key] for r in rows)}/{len(rows)}"


def _mean(rows, key):
    return f"{sum(r[key] for r in rows) / len(rows):.3f}"


def table1(rows, caption=None):
    pick = lambda m, clean=False: [r for r in rows if r["method"] == m and (r["case"] == 0) == clean]
    a, t = pick("UAW"), pick("UAW_Tag")
    if caption:
        print(caption)
    grid(["Method", "ID\nrecovered", "Tampering\ndetected", "Exact\nlocalization", "False\nalarm"],
         [["UDUP", NS, NS, NS, NS],
          ["UAW", _count(a, "id_correct"), NS, NS, NS],
          ["UAW + Tag", _count(t, "id_correct"), _count(t, "detected"), _count(t, "located"), _count(pick("UAW_Tag", True), "detected")]])


def table2(rows, caption=None):
    p, out = plan(), []
    tagged = [r for r in rows if r["method"] == "UAW_Tag" and r["case"]]
    for name in CATEGORIES + ["Total"]:
        g = [r for r in tagged if name == "Total" or p[r["case"]]["category"] == name]
        out.append([REGION.get(name, name), len(g), _count(g, "id_correct"), _count(g, "detected"), _count(g, "located"),
                    _mean(g, "block_f1"), _mean(g, "pixel_f1")])
    if caption:
        print(caption)
    grid(["Edited region", "Images", "ID\nrecovered", "Detected", "Exact\nlocalization", "Block\nF1", "Pixel\nF1"], out, total=True)

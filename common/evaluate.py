"""檢查一張圖，並和「修改前的底圖」比對，算出表格要用的數字。三種方法共用同一套算法。
檢查本身只用到待檢查的影像和金鑰；底圖只拿來當標準答案。"""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from UAW_Tag import seam

ROOT = Path(__file__).resolve().parent.parent
METHODS = ["UDUP", "UAW", "UAW_Tag"]
LABEL = {"UDUP": "UDUP", "UAW": "UAW", "UAW_Tag": "UAW 加入標籤"}
CATEGORIES = ["日期", "名次與數字", "內文文字", "標誌與單位名稱", "邊框與空白處"]


@lru_cache(maxsize=1)
def _samples():
    """實驗輸入只有重繪區域與設定，不包含評分結果。"""
    with np.load(ROOT / "Test_Data" / "samples.npz", allow_pickle=False) as archive:
        config = json.loads(archive["plan_json"].item())
        cases = {int(r["case"]): r for r in config}
        patches = {(m, i): archive[f"{m}_{i:02d}"] for m in METHODS for i in cases}
    return cases, patches


def plan():
    return _samples()[0]


def demo_ids():
    """每個修改類別各取第一組和最後一組。"""
    ids = []
    for category in CATEGORIES:
        group = [i for i, r in plan().items() if r["category"] == category]
        ids.extend([min(group), max(group)])
    return sorted(ids)


def f1(a, b):
    n = int(a.sum() + b.sum())
    return 2 * int((a & b).sum()) / n if n else 1.0


def check_one(method, case, img, base, key, doc_id):
    rects = list(seam.rects(img.shape))
    diff = (img != base).any(-1)                                         # 標準答案：真正改變的像素
    truth = np.array([diff[y:v, x:u].any() for y, x, v, u, _ in rects])  # 真正改變的區塊
    row = dict(case=case, method=method, changed_pixels=int(diff.sum()), changed_blocks=int(truth.sum()),
               id_correct=None, failed_blocks=None, verdict=None, detected=None, located=None, block_f1=None, pixel_f1=None, bad=None)
    if method == "UDUP":                                                 # 沒有編號，也沒有檢查標籤
        return row
    read_id = seam.decode(img)
    row["id_correct"] = int(read_id == doc_id)
    if method == "UAW":                                                  # 只有編號
        return row
    bad = row["bad"] = seam.check(img, key, read_id)
    row["verdict"] = seam.verdict(bad)
    if bad is None:
        row.update(failed_blocks=0, detected=0, located=0, block_f1=0.0, pixel_f1=0.0)
        return row
    marked = np.zeros_like(diff)
    for b, (y, x, v, u, _) in zip(bad, rects):
        marked[y:v, x:u] = b
    row.update(failed_blocks=int(bad.sum()), detected=int(bad.any()), located=int((bad == truth).all()),
               block_f1=round(f1(bad, truth), 4), pixel_f1=round(f1(marked, diff), 4))
    return row


def run_test_data(ids, bases, key, doc_id):
    """還原並檢查三種方法的示範圖。回傳結果，以及本專題方法的影像和逐塊結果（畫圖用）。"""
    def job(a):
        m, i = a
        img = edited_page(i, bases[m], m)
        return img, check_one(m, i, img, bases[m], key, doc_id)

    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(job, [(m, i) for i in ids for m in METHODS]))
    rows = [r for _, r in out]
    return rows, {r["case"]: (img, r) for img, r in out if r["method"] == "UAW_Tag"}


def edited_page(case, base, method="UAW_Tag"):
    """把 AI 改過的方框貼回底圖，還原成完整的圖（方框外的像素本來就和底圖相同）。"""
    r, img = plan()[case], base.copy()
    patch = _samples()[1][method, case]
    t, l = int(r["top"]), int(r["left"])
    img[t:t + patch.shape[0], l:l + patch.shape[1]] = patch
    return img


def run_all(bases, key, doc_id, progress=True):
    """重新檢查全部 150 張改過的圖和 3 張沒改過的底圖。"""
    def job(a):
        m, i = a
        img = edited_page(i, bases[m], m) if i else bases[m]
        return check_one(m, i, img, bases[m], key, doc_id)

    jobs = [(m, i) for m in METHODS for i in [0, *sorted(plan())]]
    out = []
    with ThreadPoolExecutor(4) as ex:
        for n, r in enumerate(ex.map(job, jobs), 1):
            out.append(r)
            if progress and n % (len(plan()) + 1) == 0:
                print(f"{LABEL[METHODS[n // (len(plan()) + 1) - 1]]} 完成")
    return out


def save_records(rows):
    """把這次執行的結果存為 CSV，保留原報告使用的欄位與方法名稱。"""
    destination = ROOT / "results" / "cases.csv"
    destination.parent.mkdir(exist_ok=True)
    fields = ["case", "method", "category", "place", "prompt", "changed_pixels",
              "changed_blocks", "id_correct", "failed_blocks", "verdict", "detected",
              "located", "block_f1", "pixel_f1"]
    with destination.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            meta = plan().get(row["case"], {"category": "未竄改", "place": "", "prompt": ""})
            method = "UAW_tags" if row["method"] == "UAW_Tag" else row["method"]
            writer.writerow({**meta, **row, "method": method})

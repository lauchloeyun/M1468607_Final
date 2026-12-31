"""（選用）產生 150 張 AI 改圖：同一張獎狀 × 三種浮水印 × 50 組設定。Notebook 不會用到這支程式。
使用 Stable Diffusion 1.5 Inpainting（huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting，fp16）與 LCM-LoRA（huggingface.co/latent-consistency/lcm-lora-sdv1-5），只重繪指定方框，方框外的像素完全不變。亂數種子為 1000＋編號。
    pip install -r optional/requirements-ai.txt
    python optional/ai_edit.py --sd <模型資料夾> --lcm <LoRA 資料夾> [--only 1,2,3]
結果寫到 optional/output/。實驗時在四核心 CPU 執行，每張約 20 秒。換了電腦或套件版本，畫出來的圖可能略有不同。"""
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.evaluate import plan
from common.io import load, save_png
from UAW import uaw
from UAW_Tag import seam
from UDUP import udup

WORK, DID, ARMS = ROOT / "optional" / "output", 0x82D3F10D96AE3C57, ["UDUP", "UAW", "UAW_Tag"]
CASES = {i: (int(r["left"]), int(r["top"]), int(r["width"]), int(r["height"]), r["prompt"]) for i, r in plan().items()}


def bases():
    src = load(ROOT / "Test_Data/original/certificate.png")
    a = uaw.embed(src, uaw.id_bits(DID))
    return src, dict(UDUP=udup.embed(src), UAW=a, UAW_Tag=seam.embed(a, (ROOT / "UAW_Tag/demo_key.bin").read_bytes(), DID))


def generate(o):
    import torch
    from diffusers import LCMScheduler, StableDiffusionInpaintPipeline
    from PIL import Image
    p = StableDiffusionInpaintPipeline.from_pretrained(o.sd, variant='fp16', torch_dtype=torch.float32, safety_checker=None, requires_safety_checker=False)
    p.scheduler = LCMScheduler.from_config(p.scheduler.config); p.load_lora_weights(o.lcm); p.fuse_lora(); p.set_progress_bar_config(disable=True)
    src, im = bases(); H, W = src.shape[:2]
    for a in ARMS: save_png(WORK / a / '00.png', im[a])
    for i in ([int(x) for x in o.only.split(',')] if o.only else range(1, 51)):
        l, t, w, h, text = CASES[i]; cx, cy = l + w // 2, t + h // 2
        c = max(128, 2 * max(w, h)); x0, y0 = min(max(cx - c // 2, 0), W - c), min(max(cy - c // 2, 0), H - c)
        box = np.s_[t:t + h, l:l + w]
        assert l >= 0 and t >= 0 and l + w <= W and t + h <= H
        m = np.zeros((H, W), np.uint8); m[box] = 255
        for a in ARMS:
            f = WORK / a / f'{i:02d}.png'
            if f.exists(): continue
            s = time.time(); q = np.s_[y0:y0 + c, x0:x0 + c]
            r = p(text, image=Image.fromarray(im[a][q]).resize((o.size, o.size), 3), mask_image=Image.fromarray(m[q]).resize((o.size, o.size), 0), num_inference_steps=o.steps,
                  guidance_scale=o.guidance, height=o.size, width=o.size, generator=torch.Generator().manual_seed(1000 + i)).images[0]
            y = im[a].copy(); z = np.zeros_like(y); z[q] = np.asarray(r.resize((c, c), 3)); y[box] = z[box]
            save_png(f, y); print(i, a, round(time.time() - s, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sd", required=True); ap.add_argument("--lcm", required=True); ap.add_argument("--only")
    ap.add_argument("--guidance", type=float, default=4.0); ap.add_argument("--steps", type=int, default=6); ap.add_argument("--size", type=int, default=384)
    generate(ap.parse_args())

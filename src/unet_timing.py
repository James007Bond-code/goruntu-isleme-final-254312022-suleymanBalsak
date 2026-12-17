"""B yönteminin çıkarım süresi (ms/kare). Model başlangıç defterindeki mimarinin aynısıdır;
best_model.pth yeniden EĞİTİLMEDEN yüklenir ve yalnızca tahmin süresi ölçülür.
torch veya best_model.pth yoksa NA döner (süre raporda 'ölçülemedi' olarak yazılır)."""
import os
import time

import numpy as np

from . import fconfig as C

P, BS = 256, 8


def _build():
    import torch
    from torch import nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                             nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.ModuleList([block(a, b) for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]])
            self.pool = nn.MaxPool2d(2)
            self.bridge = block(128, 256)
            sizes = [128, 64, 32, 16]
            self.up = nn.ModuleList([nn.ConvTranspose2d(2 * b, b, 2, 2) for b in sizes])
            self.decoder = nn.ModuleList([block(2 * b, b) for b in sizes])
            self.out = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            skips = []
            for enc in self.encoder:
                x = enc(x); skips.append(x); x = self.pool(x)
            x = self.bridge(x)
            for up, dec, skip in zip(self.up, self.decoder, reversed(skips)):
                x = dec(torch.cat([up(x), skip], 1))
            return self.out(x)
    return torch, UNet


def time_inference(images, lo, hi, check_masks=None):
    """images: [(s, i, img)] → {(s,i): ms}, cihaz adı, kayıtlı maskelerle piksel uyumu (kontrol)."""
    path = os.path.join(C.UNET_DIR, "best_model.pth")
    try:
        torch, UNet = _build()
    except ImportError:
        return {}, "torch_yok", None
    if not os.path.exists(path):
        return {}, "model_yok", None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(dev)
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    model.eval()

    def predict(x):
        H, W = x.shape
        xp = np.pad(x, ((0, (-H) % P), (0, (-W) % P)), mode="edge")
        t = ((torch.from_numpy(np.ascontiguousarray(xp)).float().unsqueeze(0) - lo) / (hi - lo)).clamp(0, 1)
        patches = t.unfold(1, P, P).unfold(2, P, P).reshape(-1, 1, P, P)
        out = []
        with torch.inference_mode():
            for j in range(0, len(patches), BS):
                out.append((model(patches[j:j + BS].to(dev)).sigmoid() >= 0.5).cpu().numpy())
        nw = (W + P - 1) // P
        m = np.concatenate(out).reshape(-1, nw, P, P).transpose(0, 2, 1, 3).reshape(-1, nw * P)
        return m[:H, :W]

    predict(images[0][2])  # ısınma
    res, agree = {}, []
    for s, i, img in images:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        m = predict(img)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        res[(s, i)] = (time.perf_counter() - t0) * 1000
        if check_masks is not None and (s, i) in check_masks:
            agree.append(float((m == check_masks[(s, i)]).mean()))
    return res, str(dev), (float(np.mean(agree)) if agree else None)

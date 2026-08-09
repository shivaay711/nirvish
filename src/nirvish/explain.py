"""Occlusion saliency, plus a check that the model looks at the snake and not the habitat.

Producing a heatmap is easy; producing one that reflects what the model actually
used is not. Occlusion measures the model's response directly instead of inferring
it from gradients, and the background test asks a harder question: how much of the
score survives when the animal is masked out?
"""
import cv2
import numpy as np

from .config import CFG
from .features import extract

GREY = 128


def score_fn(model, cfg=CFG):
    def f(img):
        v, _, _ = extract(img, cfg)
        return float(model.proba(v.reshape(1, -1))[0])
    return f


def occlusion(image, f, patch=96, stride=48, cfg=CFG):
    """Slide a grey patch and record how far the score moves. Returns (map, baseline)."""
    img = cv2.resize(image, (cfg.image_size,) * 2, interpolation=cv2.INTER_AREA)
    base = f(img)
    n = cfg.image_size
    acc = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for y in range(0, n - patch + 1, stride):
        for x in range(0, n - patch + 1, stride):
            o = img.copy()
            o[y:y + patch, x:x + patch] = GREY
            acc[y:y + patch, x:x + patch] += base - f(o)
            cnt[y:y + patch, x:x + patch] += 1
    return acc / np.maximum(cnt, 1), base


def heatmap(sal):
    s = sal - sal.min()
    s = (s / (s.max() or 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(s, cv2.COLORMAP_INFERNO)


def foreground(image, cfg=CFG):
    """Rough snake mask: spectral saliency -> Otsu -> GrabCut. Not ground truth,
    but unbiased with respect to the classifier being tested."""
    img = cv2.resize(image, (cfg.image_size,) * 2, interpolation=cv2.INTER_AREA)
    try:
        ok, sal = cv2.saliency.StaticSaliencySpectralResidual_create().computeSaliency(img)
        s = (sal * 255).astype(np.uint8) if ok else None
    except Exception:
        s = None
    if s is None:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        s = cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    s = cv2.GaussianBlur(s, (9, 9), 0)
    _, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)

    try:
        gc = np.where(mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        b = cfg.image_size // 16
        gc[:b], gc[-b:], gc[:, :b], gc[:, -b:] = (cv2.GC_BGD,) * 4
        if (gc == cv2.GC_PR_FGD).sum() > 100:
            cv2.grabCut(img, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 3,
                        cv2.GC_INIT_WITH_MASK)
            mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        pass

    frac = (mask > 0).mean()
    if frac < 0.03 or frac > 0.95:      # degenerate mask would invalidate the test
        mask = np.zeros((cfg.image_size,) * 2, np.uint8)
        cv2.ellipse(mask, (cfg.image_size // 2,) * 2,
                    (cfg.image_size // 3, cfg.image_size // 4), 0, 0, 360, 255, -1)
    return mask


def masked(image, mask, keep_fg, cfg=CFG):
    img = cv2.resize(image, (cfg.image_size,) * 2, interpolation=cv2.INTER_AREA)
    out = img.copy()
    m = mask > 0
    out[~m if keep_fg else m] = GREY
    return out


def shortcut_index(auroc_full, auroc_bg):
    """How much skill survives with the snake removed. ~0 = uses the animal, ~1 = uses habitat."""
    d = auroc_full - 0.5
    return float((auroc_bg - 0.5) / d) if abs(d) > 1e-9 else float("nan")

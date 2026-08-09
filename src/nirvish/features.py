"""Image features: colour, texture and shape.

No pretrained CNN was available in the build environment, so these are hand-designed
descriptors. They suit the task reasonably well - Indian snake ID leans on pattern
and texture (krait crossbars, Russell's viper chain blotches, keeled viper scales),
which is what LBP, GLCM, Gabor and HOG were built for.
"""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops

from .config import CFG

# Build the Gabor bank once - rebuilding per image dominated runtime.
# Applied at half resolution: the patterns we care about are coarse, and it is 4x faster.
_GABOR_SIZE = 128
_GABOR = [
    cv2.getGaborKernel((9, 9), 2.0, theta, 1.0 / f, 0.5, 0, ktype=cv2.CV_32F)
    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
    for f in (0.15, 0.35)
]


def _tiles(a, grid):
    h, w = a.shape[:2]
    th, tw = h // grid, w // grid
    for gy in range(grid):
        for gx in range(grid):
            yield gy, gx, a[gy * th:(gy + 1) * th, gx * tw:(gx + 1) * tw]


def _norm_hist(x, bins, rng):
    """cv2.calcHist is several times faster than np.histogram here."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    h = cv2.calcHist([x], [0], None, [bins], [float(rng[0]), float(rng[1])]).ravel()
    s = h.sum()
    return h / s if s else h


def _colour(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    f, n = [], []
    for tag, img, bins in (("hsv", hsv, (18, 8, 8)), ("lab", lab, (8, 8, 8))):
        rng = ((0, 180), (0, 256), (0, 256)) if tag == "hsv" else ((0, 256),) * 3
        for grid in (1, 2):                       # 1x1 and 2x2 pyramid
            for gy, gx, tile in _tiles(img, grid):
                for c in range(3):
                    h = _norm_hist(tile[:, :, c], bins[c], rng[c])
                    f += h.tolist()
                    n += [f"colour.{tag}.c{c}.g{grid}{gy}{gx}.b{i}" for i in range(bins[c])]
        for c in range(3):
            ch = img[:, :, c].astype(float)
            mu, sd = ch.mean(), ch.std()
            f += [mu, sd, ((ch - mu) ** 3).mean() / (sd ** 3 + 1e-8)]
            n += [f"colour.{tag}.c{c}.{k}" for k in ("mean", "std", "skew")]
    return np.array(f, np.float32), n


def _lbp(gray, hsv):
    """LBP on grey (two radii, 2x2 grid) plus hue - snake patterns are colour patterns too."""
    f, n = [], []
    for pname, plane, radii, grid in (("grey", gray, ((8, 1), (16, 2)), 2),
                                      ("hue", hsv[:, :, 0], ((8, 1),), 1)):
        for P, R in radii:
            codes = local_binary_pattern(plane, P, R, method="uniform")
            bins = P + 2
            for gy, gx, tile in _tiles(codes, grid):
                h = _norm_hist(tile, bins, (0, bins))
                f += h.tolist()
                n += [f"texture.lbp.{pname}.P{P}R{R}.g{gy}{gx}.b{i}" for i in range(bins)]
    return np.array(f, np.float32), n


def _glcm(gray):
    q = (gray // 8).astype(np.uint8)              # 32 grey levels
    m = graycomatrix(q, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=True)
    f, n = [], []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        v = graycoprops(m, prop)
        f += v.ravel().tolist() + [v.mean()]
        n += [f"texture.glcm.{prop}.{i}" for i in range(v.size)] + [f"texture.glcm.{prop}.mean"]
    return np.array(f, np.float32), n


def _gabor(gray):
    g = cv2.resize(gray, (_GABOR_SIZE, _GABOR_SIZE),
                   interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    f, n = [], []
    for k, kern in enumerate(_GABOR):
        r = cv2.filter2D(g, cv2.CV_32F, kern)
        f += [np.abs(r).mean(), r.std(), np.percentile(np.abs(r), 90)]
        n += [f"texture.gabor.k{k}.{s}" for s in ("absmean", "std", "p90")]
    return np.array(f, np.float32), n


def _hog(gray):
    v = hog(gray, orientations=9, pixels_per_cell=(64, 64), cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True)
    return v.astype(np.float32), [f"shape.hog.{i}" for i in range(v.size)]


def _edges(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ori = (np.arctan2(gy, gx) + np.pi) % np.pi
    oh, _ = np.histogram(ori, bins=9, range=(0, np.pi), weights=mag)
    oh = oh / oh.sum() if oh.sum() else oh
    f = [(cv2.Canny(gray, 80, 200) > 0).mean(), mag.mean(), mag.std(),
         np.percentile(mag, 95), cv2.Laplacian(gray, cv2.CV_64F).var()] + oh.tolist()
    n = ["edge.canny_density", "edge.mag_mean", "edge.mag_std", "edge.mag_p95",
         "edge.lap_var"] + [f"edge.orient.b{i}" for i in range(9)]
    return np.array(f, np.float32), n


def extract(image, cfg=CFG):
    """Return (feature vector, names, block index)."""
    img = cv2.resize(image, (cfg.image_size, cfg.image_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    parts, names, blocks, cur = [], [], {}, 0
    for key, fn, args in (("colour", _colour, (img,)),
                          ("lbp", _lbp, (gray, hsv)),
                          ("glcm", _glcm, (gray,)),
                          ("gabor", _gabor, (gray,)),
                          ("hog", _hog, (gray,)),
                          ("edges", _edges, (gray,))):
        v, nm = fn(*args)
        parts.append(v)
        names += nm
        blocks[key] = (cur, cur + v.size)
        cur += v.size
    return np.concatenate(parts).astype(np.float32), names, blocks


def extract_path(path, cfg=CFG, flip=False):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if flip:
        img = cv2.flip(img, 1)
    return extract(img, cfg)


def extract_batch(paths, cfg=CFG, flip=False, every=200):
    """Feature matrix for many images. Returns (X, names, blocks, ok_mask)."""
    rows, ok, names, blocks = [], np.zeros(len(paths), bool), None, None
    for i, p in enumerate(paths):
        r = extract_path(p, cfg, flip)
        if r is None:
            continue
        v, names, blocks = r
        rows.append(v)
        ok[i] = True
        if every and (i + 1) % every == 0:
            print(f"  {'flip' if flip else 'orig'} {i + 1}/{len(paths)}", flush=True)
    if not rows:
        raise RuntimeError("no readable images")
    return np.vstack(rows), names, blocks, ok

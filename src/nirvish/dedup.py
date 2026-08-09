"""Near-duplicate detection with perceptual hashes.

The dataset was scraped off Google, so the same photo can appear more than once.
If copies land on both sides of a split the model is scored on pictures it
memorised. We group duplicates and split by group so that can't happen.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _pack(bits):
    out = 0
    for b in bits:
        out = (out << 1) | int(bool(b))
    return out


def dhash(img, size=8):
    """Compare each pixel with its right neighbour."""
    g = cv2.resize(_gray(img), (size + 1, size), interpolation=cv2.INTER_AREA)
    return _pack((g[:, 1:] > g[:, :-1]).flatten())


def phash(img, size=8, factor=4):
    """Sign of low-frequency DCT coefficients vs their median."""
    n = size * factor
    g = cv2.resize(_gray(img), (n, n), interpolation=cv2.INTER_AREA)
    low = cv2.dct(np.float32(g))[:size, :size]
    med = np.median(low.flatten()[1:])  # skip DC (mean brightness)
    return _pack((low > med).flatten())


def hamming(a, b):
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _bands(hashes, bits=16):
    """LSH banding so we don't compare all n^2 pairs."""
    buckets = {}
    for i, h in enumerate(hashes):
        for b in range(64 // bits):
            key = ((h >> (b * bits)) & ((1 << bits) - 1)) | (b << bits)
            buckets.setdefault(key, []).append(i)
    return buckets


def group_duplicates(dhashes, phashes, threshold):
    """Return (group id per image, number of groups)."""
    n = len(dhashes)
    uf = UnionFind(n)
    for hashes in (dhashes, phashes):
        for members in _bands(hashes).values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    if uf.find(a) != uf.find(b) and hamming(hashes[a], hashes[b]) <= threshold:
                        uf.union(a, b)

    roots = sorted({uf.find(i) for i in range(n)})
    remap = {r: g for g, r in enumerate(roots)}
    return np.array([remap[uf.find(i)] for i in range(n)]), len(roots)


@dataclass
class DupReport:
    threshold: int
    n_images: int
    n_groups: int
    n_images_in_multi_groups: int
    largest_group: int
    duplicate_rate: float
    cross_species_groups: int

    def as_dict(self):
        d = self.__dict__.copy()
        d["duplicate_rate"] = round(d["duplicate_rate"], 6)
        return d


def audit(dhashes, phashes, species, thresholds):
    out = []
    n = len(dhashes)
    for t in thresholds:
        groups, n_groups = group_duplicates(dhashes, phashes, t)
        members = {}
        for i, g in enumerate(groups):
            members.setdefault(int(g), []).append(i)
        sizes = [len(v) for v in members.values()]
        cross = sum(1 for v in members.values()
                    if len(v) > 1 and len({species[i] for i in v}) > 1)
        out.append(DupReport(
            threshold=t,
            n_images=n,
            n_groups=n_groups,
            n_images_in_multi_groups=sum(s for s in sizes if s > 1),
            largest_group=max(sizes) if sizes else 0,
            duplicate_rate=(n - n_groups) / n if n else 0.0,
            cross_species_groups=cross,
        ))
    return out


def compute_hashes(paths, size=8):
    """Returns (dhashes, phashes, indices of readable files)."""
    dh, ph, ok = [], [], []
    for i, p in enumerate(paths):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        dh.append(dhash(img, size))
        ph.append(phash(img, size))
        ok.append(i)
    return dh, ph, ok

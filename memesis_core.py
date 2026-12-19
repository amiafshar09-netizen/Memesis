"""Memesis educational image-copy screening experiment.

Uses image fingerprint features + a small supervised ML model trained on
non-sensitive, procedurally generated images. Not suitable for real moderation.
"""
from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CANVAS_SIZE = (480, 320)
TRANSFORMS = ["JPEG compression", "Crop + resize", "Text overlay", "Color/brightness", "Blur", "Rotate"]


def rgb(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def phash(image: Image.Image) -> np.ndarray:
    """Simple 64-bit pHash-like feature; educational baseline, NOT Meta PDQ."""
    im = ImageOps.grayscale(rgb(image)).resize((32, 32), Image.Resampling.LANCZOS)
    freq = dctn(np.asarray(im, dtype=np.float32), norm="ortho")[:8, :8]
    median = np.median(freq[1:, :])
    return (freq > median).reshape(-1)


def dhash(image: Image.Image) -> np.ndarray:
    im = ImageOps.grayscale(rgb(image)).resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    return (a[:, :-1] > a[:, 1:]).reshape(-1)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def color_hist(image: Image.Image) -> np.ndarray:
    a = np.asarray(rgb(image).resize((64, 64)), dtype=np.uint8)
    parts = [np.histogram(a[:, :, ch], bins=12, range=(0, 256))[0] for ch in range(3)]
    h = np.concatenate(parts).astype(np.float64)
    return h / max(h.sum(), 1)


def central_crop(image: Image.Image, ratio: float = 0.72) -> Image.Image:
    im = rgb(image)
    w, h = im.size
    dw, dh = int(w * ratio), int(h * ratio)
    return im.crop(((w - dw)//2, (h - dh)//2, (w + dw)//2, (h + dh)//2)).resize((w, h))


def pair_features(a: Image.Image, b: Image.Image) -> np.ndarray:
    """Distance features: smaller tends to mean closer visual correspondence."""
    a, b = rgb(a), rgb(b)
    pa, pb = phash(a), phash(b)
    da, db = dhash(a), dhash(b)
    ca, cb = phash(central_crop(a)), phash(central_crop(b))
    candidate_crop_dist = min(hamming(pa, cb), hamming(ca, pb), hamming(ca, cb)) / 64
    histogram_dist = np.abs(color_hist(a) - color_hist(b)).sum() / 2
    return np.array([
        hamming(pa, pb) / 64,
        hamming(da, db) / 64,
        candidate_crop_dist,
        histogram_dist,
    ], dtype=np.float64)


def create_demo_image(seed: int) -> Image.Image:
    """Make a harmless synthetic poster with distinctive geometry and colors."""
    rng = np.random.default_rng(seed * 1009 + 17)
    w, h = CANVAS_SIZE
    bg = tuple(int(x) for x in rng.integers(105, 235, size=3))
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)
    for _ in range(10):
        x = int(rng.integers(-40, w-15)); y = int(rng.integers(-30, h-15))
        ww = int(rng.integers(25, 170)); hh = int(rng.integers(20, 125))
        col = tuple(int(x) for x in rng.integers(20, 235, size=3))
        if rng.random() > 0.5:
            draw.ellipse([x, y, x+ww, y+hh], fill=col, outline=(10, 20, 30), width=3)
        else:
            draw.rounded_rectangle([x, y, x+ww, y+hh], radius=14, fill=col, outline=(10,20,30), width=3)
    for _ in range(5):
        p = [int(v) for v in rng.integers(0, w, size=2)]
        q = [int(v) for v in rng.integers(0, h, size=2)]
        draw.line([(p[0], q[0]), (p[1], q[1])], fill=(245,245,245), width=5)
    draw.rectangle((12, 12, 126, 45), fill=(14, 21, 33))
    draw.text((20, 19), f"ART-{seed:02d}", fill=(255,255,255))
    return im


def modify(image: Image.Image, method: str) -> Image.Image:
    im = rgb(image)
    if method == "JPEG compression":
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=22); buf.seek(0)
        with Image.open(buf) as compressed:
            return compressed.convert("RGB")
    if method == "Crop + resize":
        w,h = im.size
        return im.crop((int(w*.18), int(h*.10), int(w*.85), int(h*.86))).resize(im.size)
    if method == "Text overlay":
        im = im.copy(); draw = ImageDraw.Draw(im)
        w,h = im.size
        draw.rectangle((8, h//2-26, w-8, h//2+28), fill=(15,21,37))
        draw.text((20, h//2-8), "CHECK THIS POST", fill=(255,255,255))
        return im
    if method == "Color/brightness":
        return ImageEnhance.Color(ImageEnhance.Brightness(im).enhance(.65)).enhance(1.6)
    if method == "Blur":
        return im.filter(ImageFilter.GaussianBlur(radius=4.5))
    if method == "Rotate":
        return im.rotate(11, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(235,235,235))
    if method == "Unrelated image":
        return create_demo_image(99)
    return im.copy()


def training_pairs(seed_ids: range | list[int], negative_multiplier: int = 3):
    refs = {i: create_demo_image(i) for i in seed_ids}
    ids = list(seed_ids)
    x, y = [], []
    for i in ids:
        im = refs[i]
        for method in TRANSFORMS:
            x.append(pair_features(im, modify(im, method)))
            y.append(1)
        for offset in range(1, negative_multiplier + 1):
            j = ids[(ids.index(i) + offset * 3) % len(ids)]
            if j == i:
                j = ids[(ids.index(i) + 1) % len(ids)]
            x.append(pair_features(im, refs[j]))
            y.append(0)
    return np.stack(x), np.array(y, dtype=int)


@lru_cache(maxsize=1)
def train_demo_model():
    """Lightweight ML component trained on synthetic examples, no API costs."""
    x, y = training_pairs(list(range(1, 25)))
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=600, class_weight="balanced"))
    m.fit(x, y)
    return m


@lru_cache(maxsize=1)
def test_cases():
    """Withheld image IDs; none used in training."""
    cases = []
    for i in range(25, 35):
        ref = create_demo_image(i)
        for method in TRANSFORMS:
            cases.append((f"image {i}", method, 1, pair_features(ref, modify(ref, method))))
        for j in (i+50, i+51, i+52):
            cases.append((f"image {i}", "Unrelated", 0, pair_features(ref, create_demo_image(j))))
    return cases


def compare(a: Image.Image, b: Image.Image, model=None) -> dict:
    if model is None:
        model = train_demo_model()
    feats = pair_features(a, b)
    return {
        "phash_distance": round(feats[0] * 64),
        "dhash_distance": round(feats[1] * 64),
        "ml_match_score": float(model.predict_proba([feats])[0, 1]),
        "features": feats,
    }


def evaluation_rows(phash_max: int = 12, ml_min: float = .9) -> list[dict]:
    model = train_demo_model()
    result = []
    for name, transform, truth, features in test_cases():
        prob = float(model.predict_proba([features])[0,1])
        result.append({
            "reference": name,
            "transformation": transform,
            "actual_copy": bool(truth),
            "baseline_match": bool(features[0]*64 <= phash_max),
            "hybrid_ml_match": bool(prob >= ml_min),
            "ml_score": round(prob,4),
            "phash_distance": round(features[0]*64,1),
        })
    return result


def evaluate(rows: list[dict], pred_key: str) -> dict:
    y = np.array([int(x["actual_copy"]) for x in rows]); p=np.array([int(x[pred_key]) for x in rows])
    tp = int(((y==1)&(p==1)).sum()); fp = int(((y==0)&(p==1)).sum())
    fn = int(((y==1)&(p==0)).sum()); tn = int(((y==0)&(p==0)).sum())
    return {
        "TP": tp,"FP":fp,"FN":fn,"TN":tn,
        "precision":tp/max(tp+fp,1),
        "recall":tp/max(tp+fn,1),
        "false_positive_rate":fp/max(fp+tn,1)
    }

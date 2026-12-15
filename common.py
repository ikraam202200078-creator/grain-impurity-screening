"""Shared utilities for the revision experiments (frozen-backbone grain inspection).

Re-implementation of the protocol in Supplementary Tables S2 and S10 of the manuscript.
"""
import os, re, csv, json, xml.etree.ElementTree as ET
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(ROOT, 'data')
FEAT = os.path.join(ROOT, 'features')
RES = os.path.join(ROOT, 'results')
for d in (FEAT, RES):
    os.makedirs(d, exist_ok=True)

CLASS_ORDER = {
    'wheat': ['NOR', 'F&S', 'SD', 'MY', 'AP', 'BN', 'BP', 'IM'],
    'maize': ['NOR', 'F&S', 'SD', 'MY', 'AP', 'BN', 'HD', 'IM'],
    'sorghum': ['NOR', 'F&S', 'SD', 'MY', 'AP', 'BN', 'HD', 'IM'],
    'rice': ['NOR', 'F&S', 'SD', 'MY', 'AP', 'BN', 'UN', 'IM'],
}
IM_INDEX = 7
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def parse_xml(path):
    """Return dict ID -> metadata from a GrainSet annotation file."""
    meta = {}
    root = ET.parse(path).getroot()
    for obj in root.iter('object'):
        d = {c.tag: (c.text or '').strip() for c in obj}
        meta[d['ID']] = d
    return meta


def pad_square_resize(img, size=224, fill=0):
    w, h = img.size
    s = max(w, h)
    canvas = Image.new('RGB', (s, s), (fill, fill, fill))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


def load_image(path, mode='raw', mask_path=None, size=224):
    """mode: raw | masked (background -> black using GrainSet mask) | greyworld
    (per-image grey-world colour normalisation of kernel pixels, background black) | grey
    (background black, kernel converted to luminance)."""
    img = Image.open(path).convert('RGB')
    if mode == 'raw':
        return pad_square_resize(img, size)
    a = np.asarray(img).astype(np.float32)
    if mask_path is not None and os.path.exists(mask_path):
        mk = Image.open(mask_path).convert('L')
        if mk.size != img.size:  # a few GrainSet masks differ from their image by 1-2 pixels
            mk = mk.resize(img.size, Image.NEAREST)
        m = np.asarray(mk) > 127
    else:  # fallback: same kernel-pixel rule as the colour baselines (Table S10)
        m = a.max(axis=2) > 20
    if mode == 'masked':
        a = a * m[..., None]
    elif mode == 'greyworld':
        a = a * m[..., None]
        if m.sum() > 10:
            px = a[m]
            mean = px.mean(axis=0)
            a = a * (px.mean() / np.maximum(mean, 1e-3))[None, None, :]
            # also equalise brightness to a fixed kernel mean of 128
            a = a * (128.0 / max(a[m].mean(), 1e-3))
        a = np.clip(a, 0, 255) * m[..., None]
    elif mode == 'grey':  # background masked, kernel reduced to luminance (no hue or saturation left)
        lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) * m
        a = np.repeat(lum[..., None], 3, axis=2)
    else:
        raise ValueError(mode)
    return pad_square_resize(Image.fromarray(a.astype(np.uint8)), size)


def to_tensor_array(img):
    a = np.asarray(img).astype(np.float32) / 255.0
    a = (a - MEAN) / STD
    return a.transpose(2, 0, 1)


def read_manifest(name):
    with open(os.path.join(DATA, f'manifest_{name}.csv'), newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

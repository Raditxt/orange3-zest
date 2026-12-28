"""Siapkan APTOS 2019 untuk widget Import Images di Orange.

Masukan : folder hasil ekstrak Kaggle yang berisi train.csv dan train_images/.
Keluaran: satu subfolder per kelas, tepi hitam dipotong, sisi terpanjang dikecilkan ke SIZE piksel, PNG.

Pakai:
  <python Orange> clahe_prepare_aptos.py <folder APTOS> <folder keluaran>
  <python Orange> clahe_prepare_aptos.py <folder APTOS> <folder keluaran> --per-class 20    (uji cepat)
"""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["0_no_dr", "1_mild", "2_moderate", "3_severe", "4_proliferative"]
SIZE = 512
BLACK = 10  # piksel dengan abu-abu <= 10 dianggap latar hitam


def read_bgr(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal membaca gambar: {path}")
    return img


def crop_black(img):
    """Buang baris/kolom tepi yang kurang dari 1% pikselnya terang."""
    bright = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > BLACK
    rows = np.flatnonzero(bright.mean(axis=1) > 0.01)
    cols = np.flatnonzero(bright.mean(axis=0) > 0.01)
    if len(rows) == 0 or len(cols) == 0:
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def shrink(img, size):
    scale = size / max(img.shape[:2])
    if scale >= 1:
        return img
    h, w = img.shape[:2]
    new = (max(round(w * scale), 1), max(round(h * scale), 1))
    return cv2.resize(img, new, interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--per-class", type=int, default=0, help="batas gambar per kelas (0 = semua)")
    args = ap.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Folder keluaran tidak kosong: {args.output}. Pakai folder baru.")

    with open(args.source / "train.csv", newline="") as f:
        rows = [(r["id_code"], int(r["diagnosis"])) for r in csv.DictReader(f)]
    print("train.csv:", len(rows), "gambar,", dict(sorted(Counter(d for _, d in rows).items())))

    done = Counter()
    same = defaultdict(list)  # isi file identik -> daftar (id, kelas)
    for name, label in rows:
        if args.per_class and done[label] >= args.per_class:
            continue
        src = args.source / "train_images" / f"{name}.png"
        same[hashlib.md5(src.read_bytes()).hexdigest()].append((name, label))
        img = shrink(crop_black(read_bgr(src)), SIZE)
        folder = args.output / CLASSES[label]
        folder.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError(f"Gagal menyimpan gambar: {name}")
        buf.tofile(folder / f"{name}.png")
        done[label] += 1
        if sum(done.values()) % 200 == 0:
            print(sum(done.values()), "gambar selesai")

    groups = [g for g in same.values() if len(g) > 1]
    conflict = [g for g in groups if len({label for _, label in g}) > 1]
    print("selesai:", sum(done.values()), "gambar,", {CLASSES[k]: v for k, v in sorted(done.items())})
    print(f"file identik: {len(groups)} kelompok, {len(conflict)} di antaranya beda label")


if __name__ == "__main__":
    main()

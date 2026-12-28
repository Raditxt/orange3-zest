"""Siapkan Messidor-2 untuk widget Import Images di Orange, dengan pengolahan yang sama seperti APTOS dan DDR.

Butuh clahe_prepare_aptos.py di folder yang sama.

Masukan : folder berisi messidor_data.csv dan gambar .png/.jpg di subfolder mana pun.
          Nama kolom yang dikenali: id_code,diagnosis atau image_id,adjudicated_dr_grade.
Keluaran: satu subfolder per kelas, PNG, sisi terpanjang 512 piksel.

Pakai:
  <python Orange> clahe_prepare_messidor.py <folder Messidor> <folder keluaran> --cek    (hanya memeriksa)
  <python Orange> clahe_prepare_messidor.py <folder Messidor> <folder keluaran>
"""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from clahe_prepare_aptos import CLASSES, SIZE, crop_black, read_bgr, shrink

COLUMNS = [("id_code", "diagnosis"), ("image_id", "adjudicated_dr_grade")]


def key(name):
    """Cocokkan nama tanpa ekstensi dan tanpa beda huruf besar/kecil (.JPG di file, .jpg di CSV)."""
    return Path(name.strip()).stem.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cek", action="store_true", help="hanya cocokkan CSV dengan file, tidak menulis apa pun")
    args = ap.parse_args()

    with open(args.source / "messidor_data.csv", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        print("kolom CSV:", reader.fieldnames)
        pair = next((p for p in COLUMNS if set(p) <= set(reader.fieldnames)), None)
        if pair is None:
            raise SystemExit("Berhenti: nama kolom CSV tidak dikenali.")
        raw = [(r[pair[0]], r[pair[1]].strip()) for r in reader]
    rows = [(name, int(float(grade))) for name, grade in raw if grade]
    print(f"messidor_data.csv: {len(raw)} baris, {len(raw) - len(rows)} tanpa label (dilewati)")
    print("per kelas:", dict(sorted(Counter(d for _, d in rows).items())))

    images = [p for p in args.source.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    files = defaultdict(list)
    for path in images:
        files[key(path.name)].append(path)
    print("file gambar:", len(images), dict(Counter(p.suffix for p in images)))
    names = Counter(key(name) for name, _ in raw)
    double = [n for n, c in names.items() if c > 1] + [n for n, p in files.items() if len(p) > 1]
    missing = [name for name, _ in rows if key(name) not in files]
    extra = [n for n in files if n not in names]
    print(f"nama ganda: {len(double)}", double[:10])
    print(f"ada di CSV tapi filenya tidak ada: {len(missing)}", missing[:10])
    print(f"ada filenya tapi tidak ada di CSV: {len(extra)}", extra[:10])
    if args.cek:
        return
    if missing or double:
        raise SystemExit("Berhenti: ada gambar yang hilang atau bernama ganda.")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Folder keluaran tidak kosong: {args.output}. Pakai folder baru.")

    done = Counter()
    same = defaultdict(list)  # isi file identik -> daftar (nama, kelas)
    for name, label in rows:
        src = files[key(name)][0]
        same[hashlib.md5(src.read_bytes()).hexdigest()].append((name, label))
        img = shrink(crop_black(read_bgr(src)), SIZE)
        folder = args.output / CLASSES[label]
        folder.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError(f"Gagal menyimpan gambar: {name}")
        buf.tofile(folder / f"{src.stem}.png")
        done[label] += 1
        if sum(done.values()) % 200 == 0:
            print(sum(done.values()), "gambar selesai")

    groups = [g for g in same.values() if len(g) > 1]
    conflict = [g for g in groups if len({label for _, label in g}) > 1]
    print("selesai:", sum(done.values()), "gambar,", {CLASSES[k]: v for k, v in sorted(done.items())})
    print(f"file identik: {len(groups)} kelompok, {len(conflict)} di antaranya beda label")


if __name__ == "__main__":
    main()

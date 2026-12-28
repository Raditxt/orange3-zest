import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from clahe_prepare_aptos import CLASSES, SIZE, crop_black, read_bgr, shrink


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--per-class", type=int, default=0, help="batas gambar per kelas (0 = semua)")
    ap.add_argument("--cek", action="store_true", help="hanya cocokkan CSV dengan file, tidak menulis apa pun")
    args = ap.parse_args()

    with open(args.source / "DR_grading.csv", newline="") as f:
        rows = [(r["id_code"], int(r["diagnosis"])) for r in csv.DictReader(f)]
    print("DR_grading.csv:", len(rows), "baris,", dict(sorted(Counter(d for _, d in rows).items())))

    files = defaultdict(list)
    for path in args.source.rglob("*.jpg"):
        files[path.name].append(path)
    names = Counter(name for name, _ in rows)
    missing = [n for n in names if n not in files]
    extra = [n for n in files if n not in names]
    print("nama ganda di CSV:", [n for n, c in names.items() if c > 1][:10])
    print("nama file ganda di folder:", [n for n, p in files.items() if len(p) > 1][:10])
    print(f"ada di CSV tapi filenya tidak ada: {len(missing)}", missing[:10])
    print(f"ada filenya tapi tidak ada di CSV: {len(extra)}", extra[:10])
    if args.cek:
        return
    if missing:
        raise SystemExit("Berhenti: ada gambar di CSV yang filenya tidak ada.")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Folder keluaran tidak kosong: {args.output}. Pakai folder baru.")

    done = Counter()
    same = defaultdict(list)  # isi file identik -> daftar (nama, kelas)
    for name, label in rows:
        if args.per_class and done[label] >= args.per_class:
            continue
        src = files[name][0]
        same[hashlib.md5(src.read_bytes()).hexdigest()].append((name, label))
        img = shrink(crop_black(read_bgr(src)), SIZE)
        folder = args.output / CLASSES[label]
        folder.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError(f"Gagal menyimpan gambar: {name}")
        buf.tofile(folder / f"{Path(name).stem}.png")
        done[label] += 1
        if sum(done.values()) % 500 == 0:
            print(sum(done.values()), "gambar selesai")

    groups = [g for g in same.values() if len(g) > 1]
    conflict = [g for g in groups if len({label for _, label in g}) > 1]
    print("selesai:", sum(done.values()), "gambar,", {CLASSES[k]: v for k, v in sorted(done.items())})
    print(f"file identik: {len(groups)} kelompok, {len(conflict)} di antaranya beda label")


if __name__ == "__main__":
    main()

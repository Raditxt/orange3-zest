"""Uji McNemar: apakah selisih CA antara gambar asli, CLAHE, dan HE nyata atau kebetulan?

Mengulang klasifikasi dari GUI dengan pengaturan yang sama (SqueezeNet, Logistic Regression Ridge C=1,
10-fold stratified, random_state 42 seperti widget Test and Score), lalu membandingkan jawaban per gambar.

Pakai (folder induk harus berisi asli, asli_clahe, dan asli_he):
  <python Orange> clahe_significance.py messidor512
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from Orange.classification import LogisticRegressionLearner
from Orange.data import DiscreteVariable, Domain, Table
from Orange.evaluation import CrossValidation
from orangecontrib.imageanalytics.image_embedder import ImageEmbedder
from orangecontrib.imageanalytics.import_images import ImportImages

FOLDERS = {"asli": "asli", "CLAHE": "asli_clahe", "HE": "asli_he"}


def embed(folder):
    data, errors = ImportImages()(str(folder))
    if errors:
        raise SystemExit(f"Ada {errors} gambar yang gagal dibaca di {folder}")
    image = next(v for v in data.domain.metas if v.name == "image")
    result = ImageEmbedder(model="squeezenet")(data, col=image)
    result = result[0] if isinstance(result, tuple) else result
    names = [Path(str(v)).with_suffix("").as_posix() for v in result.get_column(image)]
    return names, result


def two_classes(data):
    """Kelas 0 tetap, kelas 1 sampai 4 digabung menjadi dr (sama dengan Edit Domain)."""
    domain = Domain(data.domain.attributes, DiscreteVariable("category", ("0_no_dr", "dr")))
    return Table.from_numpy(domain, data.X, (data.Y > 0).astype(float))


def predict(data):
    learner = LogisticRegressionLearner(penalty="l2", C=1.0, max_iter=10000, random_state=0)
    res = CrossValidation(k=10, stratified=True, random_state=42)(data, [learner])
    if res.failed[0]:
        raise res.failed[0]
    order = np.argsort(res.row_indices)
    return res.predicted[0][order]


def main():
    warnings.filterwarnings("ignore")
    root = Path(sys.argv[1]).resolve()
    data = {}
    for method, folder in FOLDERS.items():
        print("membaca dan embedding:", folder, flush=True)
        data[method] = embed(root / folder)
    names = data["asli"][0]
    for method, (other, _) in data.items():
        if other != names:
            raise SystemExit(f"Berhenti: urutan gambar {method} berbeda dari asli.")

    columns = {"image": names}
    for title, convert in (("5 kelas", lambda d: d), ("2 kelas", two_classes)):
        right = {}
        for method in FOLDERS:
            print(f"klasifikasi {title}: {method}", flush=True)
            table = convert(data[method][1])
            pred = predict(table)
            right[method] = pred == table.Y
            columns[f"benar_{method}_{title[0]}kelas"] = right[method].astype(int)
        print(f"\n{title}, {len(names)} gambar")
        for method, r in right.items():
            print(f"  CA {method:5s} = {r.mean():.3f}")
        for a, b in (("asli", "CLAHE"), ("asli", "HE"), ("HE", "CLAHE")):
            gain = int((~right[a] & right[b]).sum())  # salah di a, benar di b
            loss = int((right[a] & ~right[b]).sum())  # benar di a, salah di b
            p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
            diff = 100 * (gain - loss) / len(names)
            print(f"  {a} -> {b}: {diff:+.2f} poin, jadi benar {gain}, jadi salah {loss}, p = {p:.2g}")
        print(flush=True)

    out = root / "jawaban_per_gambar.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    print("jawaban per gambar disimpan di:", out)


if __name__ == "__main__":
    main()

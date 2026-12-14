"""Bukti GUI 3c: Results Test and Score yang disimpan dari GUI vs skrip.

Untuk tiap dataset yang .pkl-nya ada di evidence/extra_trees/:
  - cetak CA dan AUC per learner, dihitung ulang dari .pkl (harus sama dengan tabel
    Test and Score di screenshot);
  - ulang cross-validation yang sama dari skrip (tests/ev.py) dan bandingkan
    probabilitas per baris uji (np.allclose rtol=1e-5 atol=1e-8) dan prediksinya.

Jalankan dari root repo dengan Python bawaan Orange:
    python evidence/extra_trees/compare_gui.py
Keluar 0 bila semua dataset ada dan identik, 1 bila ada yang beda/hilang.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
import extra_trees_evidence as ev  # noqa: E402
from datasets import load_table  # noqa: E402


def main():
    ok = True
    for data, dataset in ev.DATASETS.items():
        try:
            gui = ev.load_gui_results(data)
        except FileNotFoundError as err:
            print(f"[{data}] FILE HILANG: {Path(err.filename).name}")
            ok = False
            continue
        print(f"[{data}] {len(gui.actual)} baris, 10-fold stratified")
        for name, (ca, auc) in ev.scores(gui).items():
            print(f"    {name:<17} CA {ca:.3f}  AUC {auc:.3f}")
        rows = ev.compare(gui, ev.rerun(load_table(dataset)))
        for r in rows:
            same = r["allclose"] and r["prediksi_sama"]
            print(f"    skrip vs GUI {r['learner']:<17} "
                  f"{'IDENTIK' if same else 'BEDA'}, selisih maks {r['maks']:.3g}")
            ok = ok and same
    print("SEMUA IDENTIK" if ok else "ADA YANG GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

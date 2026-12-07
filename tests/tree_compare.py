"""Pembanding angka untuk tes zestcore.extra_trees (skor split, value, predict_proba)."""
import numpy as np

# Skor, value, dan predict_proba dihitung langsung dari jumlah bobot per kelas (tanpa
# aljabar matriks), jadi selisih dengan brute force atau hitungan langsung hanya
# pembulatan beberapa operasi. Lebih ketat dari ATOL=1e-8 di tes PCA, yang
# membandingkan hasil dekomposisi.
ATOL = 1e-12


def assert_close(got, expected):
    """np.allclose dengan rtol=0, atol=ATOL; pesan gagal memuat selisih maksimum."""
    got, expected = np.asarray(got, float), np.asarray(expected, float)
    maks = float(np.max(np.abs(got - expected)))
    assert np.allclose(got, expected, rtol=0, atol=ATOL), f"maks {maks:.3g}"

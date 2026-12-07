"""Zest Extra Trees, NumPy murni (ADR 0004). Tahap ini: fungsi skor split.

Dua mode skor (ADR 0004 opsi 1c):
- `score_entropy`: information gain I, yang dimaksimalkan sklearn criterion="entropy".
  Dipakai untuk membandingkan dengan sklearn ExtraTreesClassifier.
- `score_paper`: 2I / (Hs + Hc), Geurts, Ernst, Wehenkel (2006), "Extremely
  randomized trees", Machine Learning 63(1), Appendix A hlm. 29. Normalisasi ini
  diusulkan Wehenkel & Pavella (1991).

Kontrak input (ADR 0004 opsi 2a): y berbentuk (n, 1) berisi kode kelas, w bobot baris
(n,), left mask boolean (n,) untuk sisi kiri. Entropi dalam bit (log2); paper tidak
menyebut basis, dan basis tidak mengubah skor paper maupun urutan split."""
import numpy as np


def _validate(y, w, left):
    y, w, left = np.asarray(y), np.asarray(w, dtype=float), np.asarray(left)
    if y.ndim != 2 or y.shape[1] < 1:
        raise ValueError(f"y harus berbentuk (n, 1), bukan {y.shape}")
    if y.shape[1] > 1:
        raise ValueError(f"y dengan {y.shape[1]} kolom: multi-label belum didukung")
    n = len(y)
    if w.shape != (n,) or np.any(w < 0):
        raise ValueError(f"w harus berbentuk ({n},) dan tidak negatif")
    if left.dtype != bool or left.shape != (n,):
        raise ValueError(f"left harus mask boolean berbentuk ({n},)")
    # Paper tidak membahas sisi kosong (Hs = 0). Sisi tanpa bobot ditolak; pemilih
    # threshold yang menjamin kedua sisi terisi (ADR 0004).
    if not (w[left].sum() > 0 and w[~left].sum() > 0):
        raise ValueError("split dengan sisi kosong (total bobot 0) tidak bisa diberi skor")
    return y[:, 0], w, left


def _entropy(y, w):
    """Entropi kelas berbobot (bit) dari kode kelas y dan bobot w."""
    _, codes = np.unique(y, return_inverse=True)
    p = np.bincount(codes, weights=w)
    p = p[p > 0] / w.sum()
    return float(-(p * np.log2(p)).sum())


def _gain_parts(y, w, left):
    """(I, Hs, Hc) untuk split `left` di node (y, w)."""
    y, w, left = _validate(y, w, left)
    total, w_left = w.sum(), w[left].sum()
    p_left = w_left / total
    hc = _entropy(y, w)
    h_children = (p_left * _entropy(y[left], w[left])
                  + (1 - p_left) * _entropy(y[~left], w[~left]))
    hs = _entropy(left, w)
    return hc - h_children, hs, hc


def score_entropy(y, w, left):
    """Information gain I (bit) dari split `left`."""
    i, _, _ = _gain_parts(y, w, left)
    return i


def score_paper(y, w, left):
    """Skor Geurts 2006: 2I / (Hs + Hc), selalu di [0, 1]. Hs > 0 karena kedua sisi
    berbobot (dicek di _validate), jadi penyebut tidak pernah nol."""
    i, hs, hc = _gain_parts(y, w, left)
    return 2 * i / (hs + hc)

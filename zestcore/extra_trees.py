"""Zest Extra Trees, NumPy murni (ADR 0004): fungsi skor split, satu pohon, dan
ensemble M pohon dengan voting mayoritas.

Dua mode skor (ADR 0004 opsi 1c):
- `score_entropy`: information gain I, yang dimaksimalkan sklearn criterion="entropy".
  Dipakai untuk membandingkan dengan sklearn ExtraTreesClassifier.
- `score_paper`: 2I / (Hs + Hc), Geurts, Ernst, Wehenkel (2006), "Extremely
  randomized trees", Machine Learning 63(1), Appendix A hlm. 29. Normalisasi ini
  diusulkan Wehenkel & Pavella (1991).

Kontrak input (ADR 0004 opsi 2a): y berbentuk (n, 1) berisi kode kelas bilangan bulat
>= 0 (boleh bertipe float, NaN ditolak), w bobot baris (n,) yang semuanya > 0, left mask boolean (n,) untuk sisi kiri. Entropi dalam bit (log2); paper tidak
menyebut basis, dan basis tidak mengubah skor paper maupun urutan split."""
from typing import NamedTuple

import numpy as np


def _validate_yw(y, w):
    y, w = np.asarray(y), np.asarray(w, dtype=float)
    if y.ndim != 2 or y.shape[1] < 1:
        raise ValueError(f"y harus berbentuk (n, 1), bukan {y.shape}")
    if y.shape[1] > 1:
        raise ValueError(f"y dengan {y.shape[1]} kolom: multi-label belum didukung")
    # Kode kelas dicek dari nilainya, bukan dtype: Table.Y Orange bertipe float64,
    # jadi kode datang sebagai 0., 1., 2. NaN (kelas hilang di Orange) dicek dulu
    # supaya pesannya tepat.
    if np.isnan(y).any():
        raise ValueError("y berisi NaN: baris dengan kelas hilang harus dibuang dulu")
    if np.any(y != np.floor(y)) or np.any(y < 0):
        raise ValueError("kode kelas di y harus bilangan bulat >= 0")
    # w > 0 (ADR 0004): baris berbobot 0 tidak menyumbang apa pun, jadi pemanggil
    # membuangnya dulu. Dengan begitu sisi yang punya baris pasti punya bobot.
    if w.shape != (len(y),) or not np.all(w > 0):
        raise ValueError(f"w harus berbentuk ({len(y)},) dan positif (> 0)")
    return y, w


def _validate_split(y, w, left):
    y, w = _validate_yw(y, w)
    left = np.asarray(left)
    n = len(y)
    if left.dtype != bool or left.shape != (n,):
        raise ValueError(f"left harus mask boolean berbentuk ({n},)")
    # Paper tidak membahas sisi kosong (Hs = 0). Sisi tanpa baris ditolak; pemilih
    # threshold yang menjamin kedua sisi terisi (ADR 0004). Karena w > 0, sisi yang
    # punya baris juga punya bobot.
    if left.all() or not left.any():
        raise ValueError("split dengan sisi kosong tidak bisa diberi skor")
    return y[:, 0], w, left


def _entropy(y, w):
    """Entropi kelas berbobot (bit) dari kode kelas y dan bobot w."""
    _, codes = np.unique(y, return_inverse=True)
    p = np.bincount(codes, weights=w)
    p = p[p > 0] / w.sum()
    return float(-(p * np.log2(p)).sum())


def _gain_parts(y, w, left):
    """(I, Hs, Hc) untuk split `left` di node (y, w)."""
    y, w, left = _validate_split(y, w, left)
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
    berisi baris berbobot positif (dicek di _validate_split), jadi penyebut tidak
    pernah nol."""
    i, hs, hc = _gain_parts(y, w, left)
    return 2 * i / (hs + hc)


class Tree(NamedTuple):
    """Pohon sebagai array datar, satu baris per node, seperti tree_ sklearn.

    Node 0 adalah akar, dan induk selalu berindeks lebih kecil dari anaknya
    (pre-order). Daun: feature = left = right = -1, threshold = NaN."""
    feature: np.ndarray    # (m,) int, atribut yang di-split
    threshold: np.ndarray  # (m,) float, x <= threshold ke kiri
    left: np.ndarray       # (m,) int, indeks anak kiri
    right: np.ndarray      # (m,) int, indeks anak kanan
    value: np.ndarray      # (m, n_kelas) jumlah bobot per kelas di node


def build_tree(X, y, w, *, score, propose_splits, should_stop, rng, is_discrete=None):
    """Bangun satu pohon, node demi node dalam urutan pre-order (ADR 0004 opsi 2a).

    score(y, w, left) -> float; propose_splits(X, y, w, rng) -> [(atribut, t), ...];
    should_stop(X, y, w) -> bool. Ketiganya dipanggil dengan data satu node. Node
    di-split dengan kandidat berskor tertinggi (kandidat pertama bila seri). Node
    jadi daun bila should_stop benar atau tidak ada kandidat.

    y berisi kode kelas 0..C-1 berbentuk (n, 1); C = kode terbesar + 1. w > 0, jadi
    setiap node yang punya baris juga punya bobot.
    is_discrete (p,) disiapkan untuk anggota ExtDT berikutnya (ADR 0004 opsi 4c);
    pilot hanya menerima atribut kontinu."""
    y, w = _validate_yw(y, w)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"X harus berbentuk (n, p) dengan n = {len(y)}")
    if np.isnan(X).any():
        raise ValueError("X berisi NaN; pilot Extra Trees belum menangani nilai hilang")
    if is_discrete is not None:
        is_discrete = np.asarray(is_discrete)
        if is_discrete.shape != (X.shape[1],):
            raise ValueError(f"is_discrete harus berbentuk ({X.shape[1]},), "
                             f"bukan {is_discrete.shape}")
        if np.any(is_discrete):
            raise ValueError("atribut diskret belum didukung")
    codes = y[:, 0].astype(int)
    n_classes = int(codes.max()) + 1

    feature, threshold, left, right, value = [], [], [], [], []

    # Loop dengan stack eksplisit, bukan rekursi: pohon Extra Trees bisa lebih dalam
    # dari batas rekursi Python (1000). Item stack = (baris node, indeks induk, list
    # anak induk yang diisi: left atau right). Anak kanan didorong dulu, jadi kiri
    # diproses dulu: urutan node pre-order, sama dengan versi rekursif.
    stack = [(np.arange(len(X)), -1, None)]
    while stack:
        rows, parent, side = stack.pop()
        node = len(feature)
        if side is not None:
            side[parent] = node
        feature.append(-1)
        threshold.append(np.nan)
        left.append(-1)
        right.append(-1)
        value.append(np.bincount(codes[rows], weights=w[rows], minlength=n_classes))
        Xn, yn, wn = X[rows], y[rows], w[rows]
        if should_stop(Xn, yn, wn):
            continue
        candidates = propose_splits(Xn, yn, wn, rng)
        if not candidates:
            continue
        scores = [score(yn, wn, Xn[:, f] <= t) for f, t in candidates]
        f, t = candidates[int(np.argmax(scores))]
        go_left = Xn[:, f] <= t
        feature[node], threshold[node] = f, t
        stack.append((rows[~go_left], node, right))
        stack.append((rows[go_left], node, left))

    return Tree(np.array(feature), np.array(threshold), np.array(left),
                np.array(right), np.array(value))


def _constant_features(X):
    """Mask (p,) atribut yang konstan di node: max == min persis. Satu definisi untuk
    pemilih kandidat dan aturan berhenti."""
    return X.max(axis=0) == X.min(axis=0)


def propose_extra_trees(K):
    """Kandidat split Extra Trees: K atribut yang tidak konstan di node, diundi tanpa
    pengembalian (Geurts 2006, Table 6), konstan = max == min persis. Bila atribut
    tidak konstan kurang dari K, semuanya dipakai.

    Threshold diundi seragam di [min, max) dan diganti min bila tepat max, dengan
    x <= t ke kiri (aturan sklearn 1.5.2, _splitter.pyx:785-792 dan :1006), jadi
    kedua sisi tidak pernah kosong. Paper menulis [min, max] tanpa membahas sisi
    kosong (ADR 0004)."""
    def propose(X, y, w, rng):
        lo, hi = X.min(axis=0), X.max(axis=0)
        non_constant = np.flatnonzero(~_constant_features(X))
        chosen = rng.choice(non_constant, size=min(K, len(non_constant)), replace=False)
        candidates = []
        for f in chosen:
            t = rng.uniform(lo[f], hi[f])
            if t == hi[f]:
                t = lo[f]
            candidates.append((int(f), float(t)))
        return candidates
    return propose


def stop_extra_trees(n_min):
    """Aturan berhenti Geurts 2006, Table 6: daun bila |S| < n_min, kelas di node
    sama semua, atau semua atribut konstan. |S| = jumlah baris, bukan jumlah bobot."""
    def should_stop(X, y, w):
        return (len(y) < n_min or np.all(y == y[0])
                or np.all(_constant_features(X)))
    return should_stop


def build_forest(X, y, w, *, n_trees, K, n_min, score, seed):
    """Ensemble n_trees pohon Extra Trees pada seluruh (X, y, w), tanpa bootstrap
    (Geurts 2006). Pohon i memakai default_rng(SeedSequence(seed).spawn(n_trees)[i]),
    jadi tiap pohon punya aliran acak sendiri yang hanya bergantung pada seed dan i."""
    children = np.random.SeedSequence(seed).spawn(n_trees)
    return [build_tree(X, y, w, score=score, propose_splits=propose_extra_trees(K),
                       should_stop=stop_extra_trees(n_min),
                       rng=np.random.default_rng(child))
            for child in children]


def forest_predict_proba(trees, X, n_classes):
    """Pangsa pohon yang memilih tiap kelas, (n, n_classes). Tiap pohon memberi satu
    suara: kelas berproporsi terbesar di daunnya, seri ke indeks kelas terkecil
    (argmax). Ini voting mayoritas Geurts 2006 (§2.1); dengan daun murni hasilnya
    sama dengan rata-rata probabilitas pohon ala sklearn (ADR 0004, 3b)."""
    X = np.asarray(X, dtype=float)
    votes = np.zeros((len(X), n_classes))
    rows = np.arange(len(X))
    for tree in trees:
        votes[rows, np.argmax(predict_proba(tree, X), axis=1)] += 1
    return votes / len(trees)


def predict_proba(tree, X):
    """Proporsi bobot kelas di daun tempat tiap baris X jatuh, (n, n_kelas)."""
    X = np.asarray(X, dtype=float)
    node = np.zeros(len(X), dtype=int)
    while True:
        rows = np.flatnonzero(tree.left[node] >= 0)
        if len(rows) == 0:
            break
        node_idx = node[rows]
        go_left = X[rows, tree.feature[node_idx]] <= tree.threshold[node_idx]
        node[rows] = np.where(go_left, tree.left[node_idx], tree.right[node_idx])
    value = tree.value[node]
    return value / value.sum(axis=1, keepdims=True)

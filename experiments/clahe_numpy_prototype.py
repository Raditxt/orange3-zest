import numpy as np

def clahe(img, clip_limit=2.0, tile_grid=(8, 8)):
    """img: 2D uint8. tile_grid: (kolom, baris) seperti OpenCV."""
    tx, ty = tile_grid
    h, w = img.shape
    if w % tx == 0 and h % ty == 0:
        ext = img
    else:  # quirk OpenCV: padding tx - w%tx (bisa satu ubin penuh) dengan BORDER_REFLECT_101
        ext = np.pad(img, ((0, ty - h % ty), (0, tx - w % tx)), mode="reflect")
    th, tw = ext.shape[0] // ty, ext.shape[1] // tx
    area = th * tw
    limit = max(int(clip_limit * area / 256), 1) if clip_limit > 0 else 0
    lut_scale = np.float32(255.0 / area)
    luts = np.empty((ty, tx, 256), np.uint8)
    for j in range(ty):
        for i in range(tx):
            tile = ext[j*th:(j+1)*th, i*tw:(i+1)*tw]
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.int64)
            if limit > 0:
                clipped = int(np.maximum(hist - limit, 0).sum())
                hist = np.minimum(hist, limit)
                batch, residual = divmod(clipped, 256)
                hist += batch
                if residual:
                    step = max(256 // residual, 1)
                    hist[::step][:residual] += 1
            cdf = np.cumsum(hist).astype(np.float32) * lut_scale
            luts[j, i] = np.clip(np.rint(cdf), 0, 255).astype(np.uint8)
    # interpolasi bilinear antar-ubin (float32 seperti OpenCV)
    def coords(n, size, ntiles):
        f = np.arange(n, dtype=np.float32) * np.float32(1.0 / size) - np.float32(0.5)
        t1 = np.floor(f).astype(int)
        a = (f - t1).astype(np.float32)
        return np.maximum(t1, 0), np.minimum(t1 + 1, ntiles - 1), a
    x1, x2, xa = coords(w, tw, tx)
    y1, y2, ya = coords(h, th, ty)
    v = img.astype(np.intp)
    L = luts.astype(np.float32)
    top = L[y1[:, None], x1[None, :], v] * (1 - xa) + L[y1[:, None], x2[None, :], v] * xa
    bot = L[y2[:, None], x1[None, :], v] * (1 - xa) + L[y2[:, None], x2[None, :], v] * xa
    res = top * (1 - ya)[:, None] + bot * ya[:, None]
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    # Bandingkan dengan OpenCV. Jalankan: <python Orange> clahe_numpy_prototype.py
    import cv2
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:480, 0:640]
    gradien = ((xx + yy) % 256).astype(np.uint8)
    gelap = (gradien // 4 + rng.integers(0, 20, gradien.shape)).astype(np.uint8)
    imgs = {"gradien": gradien, "gelap": gelap,
            "acak_577x723": rng.integers(0, 256, (577, 723), dtype=np.uint8)}
    worst = 0
    for name, im in imgs.items():
        for clip in (0.0, 1.0, 2.0, 4.0):
            for grid in ((8, 8), (16, 32), (3, 5)):
                ref = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(im)
                out = clahe(im, clip, grid)
                d = int(np.abs(ref.astype(int) - out.astype(int)).max())
                worst = max(worst, d)
                print(f"{name:13s} clip={clip:<4} grid={grid}  selisih maks={d}")
    print("selisih maksimum keseluruhan:", worst)

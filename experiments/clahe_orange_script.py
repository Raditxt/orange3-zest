import os
import numpy as np
from scipy.ndimage import gaussian_filter
from Orange.data import Domain, Table, ContinuousVariable, StringVariable

try:
    import cv2
except ImportError:
    raise ImportError("opencv belum terpasang di Python Orange. "
                      "Pasang opencv-python-headless dulu, lalu restart Orange.")

# ---------- Pengaturan ----------
METHOD = "clahe"          # "clahe" atau "he" (histogram equalization biasa, sebagai pembanding)
CLIP_LIMIT = 2.0          # sama dengan repo sumber
TILE_GRID = (8, 8)        # (kolom, baris) ubin. Repo sumber memakai (16, 32)
CHANNEL = "lab"           # "lab": CLAHE di kanal L (seperti kode repo); "gray": gambar jadi abu-abu
OUTPUT_DIR = None         # None = folder "<origin>_<METHOD>" di sebelah folder asal
# ---------------------------------


def read_bgr(path):
    # np.fromfile + imdecode supaya path Windows dengan karakter non-ASCII tetap terbaca
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gagal membaca gambar: " + path)
    return img


def write_image(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("Gagal menyimpan gambar: " + path)
    buf.tofile(path)


def enhance(bgr):
    if METHOD == "clahe":
        op = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID).apply
    elif METHOD == "he":
        op = cv2.equalizeHist
    else:
        raise ValueError("METHOD harus 'clahe' atau 'he'")

    if CHANNEL == "gray":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(op(gray), cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge([op(l), a, b]), cv2.COLOR_LAB2BGR)


# ---------- Metrik ----------
# Catatan: semua hitungan pakai float64. Selisih langsung dua array uint8
# akan "membungkus" (contoh: 3 - 5 = 254), dan PSNR jadi terlalu tinggi.

def psnr(ref, img):
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)


def ssim(ref_gray, img_gray):
    # SSIM Wang dkk. (2004): jendela Gaussian sigma 1.5, K1=0.01, K2=0.03, L=255.
    # Dicocokkan dengan skimage.metrics.structural_similarity(gaussian_weights=True,
    # sigma=1.5, use_sample_covariance=False, data_range=255).
    x = ref_gray.astype(np.float64)
    y = img_gray.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    f = lambda z: gaussian_filter(z, sigma=1.5, truncate=3.5)
    mx, my = f(x), f(y)
    vx = f(x * x) - mx * mx
    vy = f(y * y) - my * my
    cxy = f(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    pad = 5  # buang tepi seperti skimage: win_size = 2*int(3.5*1.5 + 0.5) + 1 = 11, pad = (11-1)//2
    return float(s[pad:-pad, pad:-pad].mean())


def entropy(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def contrast(gray):
    # kontras RMS = simpangan baku intensitas
    return float(gray.astype(np.float64).std())


def ambe(ref_gray, img_gray):
    # Absolute Mean Brightness Error: seberapa jauh kecerahan rata-rata bergeser
    return float(abs(ref_gray.astype(np.float64).mean() - img_gray.astype(np.float64).mean()))


# ---------- Proses tabel dari Import Images ----------
img_var = next(v for v in in_data.domain.metas
               if isinstance(v, StringVariable) and v.attributes.get("type") == "image")
origin = img_var.attributes.get("origin", "")
out_dir = OUTPUT_DIR or (origin.rstrip("/\\") + "_" + METHOD)

names = ["psnr", "ssim", "entropy_before", "entropy_after",
         "contrast_before", "contrast_after", "ambe"]
rows = []
for value in in_data.get_column(img_var):
    src = os.path.join(origin, value)
    bgr = read_bgr(src)
    res = enhance(bgr)
    # simpan sebagai PNG supaya hasil tidak berubah lagi karena kompresi JPEG
    rel_png = os.path.splitext(value)[0] + ".png"
    write_image(os.path.join(out_dir, rel_png), res)

    g0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
    rows.append([psnr(bgr, res), ssim(g0, g1), entropy(g0), entropy(g1),
                 contrast(g0), contrast(g1), ambe(g0, g1)])

new_img_var = StringVariable(img_var.name)
new_img_var.attributes = dict(img_var.attributes)
new_img_var.attributes["origin"] = out_dir

metas = [new_img_var if v is img_var else v for v in in_data.domain.metas]
domain = Domain([ContinuousVariable(n) for n in names],
                in_data.domain.class_vars, metas)

meta_values = in_data.metas.copy()
col = list(in_data.domain.metas).index(img_var)
meta_values[:, col] = [os.path.splitext(v)[0].replace("\\", "/") + ".png"
                       for v in in_data.get_column(img_var)]

out_data = Table.from_numpy(domain, np.array(rows, dtype=float),
                            in_data.Y.reshape(len(in_data), -1) if in_data.domain.class_vars else None,
                            meta_values)
print(f"{len(rows)} gambar diproses ({METHOD}, clip={CLIP_LIMIT}, tile={TILE_GRID}, kanal={CHANNEL})")
print("hasil disimpan di:", out_dir)

"""Pure NumPy CLAHE and grayscale conversion, identical to OpenCV 5.1.0 (ADR 0005).

CLAHE: Zuiderveld 1994, "Contrast limited adaptive histogram equalization", Graphics Gems
IV. Where the paper leaves room, the code follows cv2.createCLAHE."""
import numpy as np

BINS = 256


def to_gray(rgb):
    """Grayscale of an (h, w, 3) uint8 image in RGB order, with OpenCV's integer weights.

    int32, because the products overflow uint8; the largest sum is 8,372,224."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected an (h, w, 3) uint8 image, got {rgb.shape} {rgb.dtype}")
    red, green, blue = np.moveaxis(rgb.astype(np.int32), 2, 0)
    return ((9798 * red + 19235 * green + 3735 * blue + 16384) >> 15).astype(np.uint8)


def clahe(gray, clip_limit=2.0, grid=(8, 8)):
    """CLAHE of an (h, w) uint8 image, as cv2.createCLAHE(clip_limit, grid).apply(gray).

    grid = (columns, rows) of tiles, the order OpenCV uses. clip_limit = 0: no clipping.

    1. Pad the image so the tiles have equal size (_pad).
    2. Per tile: clip the histogram and turn its cumulative sum into a lookup table.
    3. Per pixel: look the value up in the four nearest tiles and interpolate bilinearly.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError(f"Expected a non-empty (h, w) uint8 image, got {gray.shape} {gray.dtype}")
    columns, rows = grid
    if columns < 1 or rows < 1:
        raise ValueError(f"The grid needs at least 1 x 1 tiles, got {columns} x {rows}")
    if not clip_limit >= 0:  # also rejects NaN
        raise ValueError(f"The clip limit must be 0 or larger, got {clip_limit}")

    padded = _pad(gray, columns, rows)
    tile_h, tile_w = padded.shape[0] // rows, padded.shape[1] // columns
    tables = np.empty((rows, columns, BINS), np.float32)
    for r in range(rows):
        for c in range(columns):
            tile = padded[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w]
            tables[r, c] = _lookup_table(tile, clip_limit)

    # The padding only shapes the tiles: interpolation covers the original pixels
    top, bottom, wy = _neighbours(gray.shape[0], tile_h, rows)
    left, right, wx = _neighbours(gray.shape[1], tile_w, columns)
    top, bottom, wy = top[:, None], bottom[:, None], wy[:, None]
    upper = tables[top, left, gray] * (1 - wx) + tables[top, right, gray] * wx
    lower = tables[bottom, left, gray] * (1 - wx) + tables[bottom, right, gray] * wx
    return _to_uint8(upper * (1 - wy) + lower * wy)


def _pad(gray, columns, rows):
    """Pad right and bottom so both sides are divisible by the grid.

    Deliberately OpenCV's rule: if only one side is not divisible, the other one still gets
    a full `tiles - size % tiles` = `tiles` extra pixels. Padding only the side that needs
    it changes the tile size and the result (ADR 0005, section 2)."""
    height, width = gray.shape
    if height % rows == 0 and width % columns == 0:
        return gray
    return np.pad(gray, ((0, rows - height % rows), (0, columns - width % columns)),
                  mode="reflect")  # = BORDER_REFLECT_101, the edge pixel is not repeated


def _lookup_table(tile, clip_limit):
    """New gray level for each of the 256 levels, from the tile's clipped histogram."""
    hist = np.bincount(tile.ravel(), minlength=BINS)
    if clip_limit > 0:
        limit = max(int(clip_limit * tile.size / BINS), 1)
        excess = int(np.maximum(hist - limit, 0).sum())
        # Spread the excess once over all bins; the remainder goes to evenly spaced bins
        share, remainder = divmod(excess, BINS)
        hist = np.minimum(hist, limit) + share
        if remainder:
            step = max(BINS // remainder, 1)
            hist[::step][:remainder] += 1
    scale = np.float32((BINS - 1) / tile.size)
    return _to_uint8(np.cumsum(hist).astype(np.float32) * scale)


def _neighbours(size, tile_size, tiles):
    """For each pixel along one axis: the tiles before and after it, and the weight of the
    second one. Weights are measured between tile centres; float32 as in OpenCV."""
    position = np.arange(size, dtype=np.float32) * np.float32(1 / tile_size) - np.float32(0.5)
    before = np.floor(position).astype(int)
    weight = position - before.astype(np.float32)
    return np.maximum(before, 0), np.minimum(before + 1, tiles - 1), weight


def _to_uint8(values):
    """Round to the nearest integer (ties to even) and limit to 0..255."""
    return np.clip(np.rint(values), 0, BINS - 1).astype(np.uint8)

---
status: accepted
---

# Zest CLAHE widget: grayscale CLAHE on image tables

## Context

CLAHE (contrast limited adaptive histogram equalization, Zuiderveld 1994, *Graphics Gems
IV*) is the first model of the image processing family, which `docs/adding-an-algorithm.md`
lists as open. A NumPy prototype exists (`experiments/clahe_numpy_prototype.py`), and an
experiment on retinal images used OpenCV's CLAHE (`experiments/README.md`).

Agreed before this ADR:

- Input and output are image tables as produced by Import Images (Orange3-ImageAnalytics).
- Results are written as PNG files to a new folder.
- Version 1 (v1) is grayscale only. CLAHE on the L channel of LAB is out of scope.
- Defaults: clip limit 2.0 and an 8 × 8 tile grid, the same as in the experiment.

### The experiment is not evidence for this widget

The experiment applied CLAHE to the **L channel of LAB** and kept the colours. The v1
widget converts the image to **grayscale**. These are different inputs for the classifier,
so the accuracy figures in `experiments/results/clahe_summary.md` say nothing about v1 and
must not be quoted as its result. The experiment also used `cv2.createCLAHE`, not the
NumPy code.

### Measured facts

Measured on 28 Dec 2026 with Orange's bundled Python (NumPy 2.1.3, Pillow 12.0.0, OpenCV
5.1.0):

- The prototype equals OpenCV (maximum pixel difference 0) on 20 randomly chosen images
  from each of Kvasir, APTOS 2019, DDR and Messidor-2 at the default settings, and on
  random images as small as 1 × 1. This was a preliminary check, not the acceptance test.
- Pillow and `cv2.imread` decoded those 80 images to the same RGB values. Pillow's own
  `convert("L")` differs from OpenCV's grayscale by up to 1 level.
- `cv2.imread` applies the EXIF orientation. Pillow only does so through
  `ImageOps.exif_transpose`.
- Pillow opens a 16-bit RGB PNG with `mode == "RGB"` and silently reduces it to 8 bits.
  The bit depth is visible only in the raw mode in `im.tile` (`RGB;16B`), and only before
  the image is loaded.
- `im.tile` does not show it for every format: a planar 16-bit RGB TIFF has the raw modes
  `R`, `G` and `B`, and a 16-bit SGI and an ICO that contains a 16-bit PNG show no 16-bit raw
  mode either. Section 4 therefore does not use it.

## Decision

### 1. Layers and libraries

| Layer | Location | Responsibility |
|---|---|---|
| Core | `zestcore/clahe.py` | Grayscale conversion and CLAHE on arrays, pure NumPy |
| Adapter | `orangecontrib/zest/clahe.py` | Reading and writing images with Pillow, the output folder, the output table |
| Widget | `orangecontrib/zest/widgets/owzestclahe.py` | Settings, messages, progress, cancel |

- Pillow is used only in the adapter. `pyproject.toml` gets `pillow>=12.0` in
  `dependencies`; CI pins `pillow==12.0.0`, the version in Orange's bundled Python.
- OpenCV was rejected for reading and writing: users would need an extra package for a
  widget whose CLAHE does not use it. Qt's `QImage` was rejected because the conversion to
  NumPy is more involved.
- The widget does not import Orange3-ImageAnalytics. It only relies on the table format:
  a string meta with `attributes["type"] == "image"` and an `origin` folder.

### 2. CLAHE follows OpenCV, including its padding

The reference is `cv2.createCLAHE`. Where the paper leaves room, the core does what OpenCV
does:

- **Padding.** If the width and height are both divisible by the grid, the image is not
  padded. Otherwise **both** axes are padded at the right and bottom, by
  `tiles - size % tiles` pixels, with reflection that does not repeat the edge pixel
  (`BORDER_REFLECT_101`). An axis that is already divisible therefore gets a full `tiles`
  extra pixels when the other axis is not. This looks like a bug but is deliberate: it
  changes the tile size and thus the output, and removing it would break the identity with
  OpenCV. The output is cropped to the original size.
- **Clip limit.** The limit per bin is `max(int(clip_limit * tile_area / 256), 1)`; the
  clipped excess is redistributed once, as in OpenCV. A clip limit of 0 means no clipping.
- **Precision.** Lookup tables and bilinear interpolation use float32, with rounding to
  the nearest even value.

### 3. Grayscale conversion

The core uses OpenCV's integer formula, with channels in **RGB** order (Pillow's order, not
OpenCV's BGR):

    gray = (9798 * R + 19235 * G + 3735 * B + 16384) >> 15

The channels are converted to int32 first; in uint8 the products would overflow. The
largest intermediate value is 255 × 32768 + 16384 = 8,372,224, which fits in int32. The
formula was compared with OpenCV on all 16,777,216 RGB colours: maximum difference 0.
Images that are already gray are unchanged by it.

### 4. Reading images

In this order:

1. Accept only PNG, JPEG, BMP and TIFF, by the format Pillow finds in the file
   (`im.format`), not by the extension. Every other format is rejected, naming the format in
   the reason. A list of accepted formats is safer than a list of rejected ones: Pillow
   reduces 16-bit images to 8 bits in many formats, and each needs its own check. MPO counts
   as JPEG: it is a JPEG file with more pictures after the first, written by some cameras.
   Only the first picture is used, as `cv2.imread` does.
2. Reject more than 8 bits per channel, naming the bit depth. For PNG it is read from the
   IHDR chunk, for TIFF from the tag BitsPerSample (258), where the highest value counts.
   JPEG and BMP need no check, because Pillow reads at most 8 bits per channel from them.
3. Accept the modes `1`, `L`, `LA`, `P`, `RGB` and `RGBA`. Reject every other mode (for
   example CMYK), naming the mode in the reason.
4. Apply `ImageOps.exif_transpose`.
5. Convert to RGB. Alpha is dropped.

An image that is missing, damaged, rejected, or given as a URL becomes a **failed row**.
URLs are not supported in v1. A failed row does not stop the other images.

Too little memory (`MemoryError`) is not a failed row, because the image is not damaged. The
run stops as in section 5, with an error that names memory as the cause.

### 5. Output folder

- The folder is `<source folder>_zest_clahe`, next to the source folder. It is not placed
  inside it, because Import Images would then read the results as input. If the name is
  taken, `_2`, `_3` and so on are used.
- Existing folders and files are never overwritten or deleted. The user removes old result
  folders.
- Subfolders (the classes) are kept. Each image is saved as `<name>.png`.
- Each PNG is written to a temporary file in the result folder and renamed when it is
  complete. The temporary file is deleted after any error, so only complete PNGs remain. Its
  name is short and random (`<8 hex digits>.tmp`): `<name>.png.tmp` could be too long, or be
  the name of a folder.
- Names in one folder can collide, for example `a.jpg` and `a.png`. Collisions are detected
  **case-insensitively**, because Windows file names are. Colliding images are named
  `a_jpg.png` and `a_png.png`; the replacement name must itself be unused, otherwise a
  number is added. Folders count too: with `scan.jpg` next to a folder `scan.png/`, the
  result is `scan_jpg.png`.
- If the parent folder is not writable, the run does not start and an error names the folder.
- The run stops only if the next image would fail too: the disk is full (`ENOSPC`,
  `EDQUOT`), or a small test file cannot be written to the output folder either. It is treated
  like Cancel (section 8): finished PNGs stay and the output is cleared. The error gives the
  reason and names the incomplete folder.
- Any other error while saving is a failed row, for example a result name of more than 255
  characters.
- A run without a single result leaves no folder. At the end of every run, also after an error
  or a cancel, the output folder and the subfolders are removed if the run made them itself
  **and** they are empty. Nothing else is removed: not an empty folder that someone else put
  there, and not a folder with any file in it.
- If the output folder is deleted during the run, the run stops. It is not made again, because
  the earlier results would be missing without a message.

### 6. Output table

- One row per PNG that was written. Failed rows are removed.
- The image column keeps its name, with new paths and `origin` set to the new folder, so
  Image Viewer and Image Embedding read the results. The input table is not changed.
- If the Import Images metas `size`, `width` and `height` are present, they are updated
  from the written file. Width and height can change through the EXIF rotation.
- Other columns are passed on unchanged.

### 7. Messages

- **Warning** when some images failed: the count, the first few file names, and the reason.
  A full list in the widget is deferred.
- **Error** with no output when every image failed, when there is no image column or no
  `origin` folder, when the output folder cannot be created, or when the run stops because of
  the disk, the output folder or too little memory.
- After a cancel or an error, the message names the output folder only if it has finished
  images. Otherwise the folder has been removed, and the message says that no image was
  finished. If Cancel is pressed during the first image, that is not known yet: the message
  first says that this image is completed, and is updated when the worker has ended.

### 8. Settings, running, progress and cancel

- Settings and their limits: clip limit 0-40 (0 = no clipping), and grid columns and rows
  1-64 each.
- Processing starts only when the user presses **Apply**, not on every settings change;
  otherwise each change would create a folder.
- The widget uses Orange's `ConcurrentWidgetMixin` with one worker thread, as Save Images
  does, and reports progress per image.
- While running, Apply becomes **Cancel**. The task checks for cancellation between
  images. Finished PNGs stay, the output is cleared, and the widget names the incomplete
  folder (section 7). There is no resume in v1; the next Apply starts a new folder.
- New input data cancels a running task.
- `onDeleteWidget` calls `shutdown()`, which requests cancellation and waits for the current
  image. This covers removing the widget and closing Orange.

**Time for one full-resolution image** (largest of 300 sampled APTOS images, 4288 × 2848,
PNG; median of 5 runs on Raditya's laptop, using the prototype):

| Read | Grayscale | CLAHE | Write | Total |
|---|---|---|---|---|
| 0.19 s | 0.15 s | 0.44 s | 0.35 s | 1.13 s |

The runs took 1.11-1.38 s in total. Peak memory allocated during CLAHE was about 326 MB.
For images reduced to 512 pixels the median total was 0.025 s. A few hundred
full-resolution images therefore take minutes, which is why progress and cancel are in v1.
Cancelling or closing Orange can wait about a second at this size.

## Correctness claim and pass criterion

**Claim:** the grayscale conversion and CLAHE in `zestcore` are identical to OpenCV 5.1.0.

**Pass criterion, fixed before the implementation:** maximum pixel difference **0**, with
no tolerance, on both:

1. **Synthetic images, in CI.** Several clip limits and grids, sizes that are and are not
   divisible by the grid, and very small images.
2. **Real images, local only.** At least 20 images per dataset (Kvasir, APTOS 2019, DDR,
   Messidor-2), sampled with a fixed seed, at the default settings. The folder comes from
   the environment variable `ZEST_CLAHE_DATA` (one or more folders); without it the test is skipped with a
   reason. The results are recorded in `evidence/clahe/`. The images are not put in the repo.
   Added after the review: 5 images per dataset that were not resized, with the same criterion.

The comparison is made on **arrays**: both implementations get the same decoded pixels, so
the result does not depend on the JPEG decoder version. Reading is tested separately,
including one image with an EXIF orientation.

OpenCV is a test dependency only: `opencv-python-headless==5.1.0.95` in the `dev` group,
which CI already installs. It is imported directly, so a missing package fails the tests
instead of skipping them. Orange's bundled Python has this package and version installed,
and not `opencv-python`. The two must not be installed together, since both provide the
`cv2` module.

The claim covers pixel identity only. It does not say that CLAHE improves classification.

## Implementation notes

Decided while implementing (28 Dec 2026):

- **Section 4 was changed after the review.** The first version accepted every format and
  looked for 16-bit raw modes in `im.tile`, which missed the three cases in "Measured facts".
- **MPO matters in practice.** In the original DDR images 119 of 12,524 `.jpg` files are MPO.
  Ten of them were compared with OpenCV, including reading (`cv2.imread`): maximum
  difference 0.
- **A run that is cancelled before its worker starts** never reaches the adapter, because
  Orange drops the task. The widget removes the empty output folder in that case.
- **A PNG whose first chunk is not IHDR** is a failed row; the PNG standard does not allow it.
- **Paths outside the source folder** (absolute, or through `..`) are failed rows. Their
  result would be written outside the output folder.
- **A file listed in several rows** is processed once, and all its rows point to that PNG.
- **An unexpected error in the worker** is logged and shown as a widget error. This departs
  from "do not catch `Exception`" in `docs/adding-an-algorithm.md`: raising it from the
  worker's callback would leave the widget in its busy state.

## Consequences

- The image processing family gets its first pattern: files in, files out, with a table that
  points to them. `docs/adding-an-algorithm.md` is updated once the widget is done.
- Result folders accumulate until the user deletes them.
- Pillow becomes a dependency of the add-on. It is already present wherever
  Orange3-ImageAnalytics is installed.
- Later, outside v1: CLAHE on the L channel of LAB, a full list of failed images, resuming a
  cancelled run, images from URLs, and 16-bit images.

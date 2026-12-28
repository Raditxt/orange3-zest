"""Adapter between image tables (Import Images) and zestcore.clahe: reads the images with
Pillow, writes the results as PNG to a new folder and builds the output table (ADR 0005).

The widget calls image_column() when data arrives, create_output_folder() when Apply is
pressed, and process_images() in a worker thread."""
import os
import posixpath
from collections import Counter
from pathlib import Path
from typing import NamedTuple, Optional
from urllib.parse import urlparse

import numpy as np
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from PIL import Image, ImageOps

from zestcore.clahe import clahe, to_gray

FOLDER_SUFFIX = "_zest_clahe"
ACCEPTED_MODES = ("1", "L", "LA", "P", "RGB", "RGBA")
# Pillow reduces these to 8 bits without leaving a trace of the original bit depth
UNCHECKABLE_FORMATS = ("JPEG2000", "AVIF")


class NoImageColumnError(ValueError):
    """No string meta with attributes["type"] == "image"."""


class NoSourceFolderError(ValueError):
    """The image column has no origin folder, or that folder does not exist."""


class OutputFolderError(ValueError):
    """The output folder cannot be created."""


class WriteError(ValueError):
    """Writing a result failed, so the run stopped. str(error) is the reason."""


class UnreadableImageError(ValueError):
    """One image cannot be used. str(error) is the reason; the other images continue."""


class Failure(NamedTuple):
    name: str    # value in the image column
    reason: str


class ClaheResult(NamedTuple):
    table: Optional[Table]  # None if every image failed or the run was cancelled
    failures: list          # one Failure per removed row


def image_column(data):
    """The image column and its source folder: (StringVariable, Path)."""
    column = next((v for v in data.domain.metas
                   if isinstance(v, StringVariable) and v.attributes.get("type") == "image"),
                  None)
    if column is None:
        raise NoImageColumnError("no image column")
    origin = column.attributes.get("origin")
    if not origin or not os.path.isdir(origin):
        raise NoSourceFolderError(origin or "")
    return column, Path(os.path.abspath(origin))


def create_output_folder(source):
    """Create and return <source>_zest_clahe next to source, or _2, _3, ... if taken.
    mkdir itself reports a taken name, so an existing folder is never reused."""
    if not source.name:  # a drive root has no name and no place next to it
        raise OutputFolderError(f"{source} has no parent folder")
    number = 1
    while True:
        suffix = FOLDER_SUFFIX if number == 1 else f"{FOLDER_SUFFIX}_{number}"
        folder = source.with_name(source.name + suffix)
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1
        except OSError as err:
            raise OutputFolderError(f"{folder}: {err.strerror or err}") from err


def process_images(data, folder, clip_limit, grid,
                   progress=lambda fraction: None, is_cancelled=lambda: False):
    """Apply CLAHE to every image of data and write the results to folder.

    An unusable image is recorded in failures and skipped. Raises WriteError if a result
    cannot be written. Finished PNGs stay in both that case and after a cancel; the folder
    is only removed when every image failed, as it is then empty."""
    column, source = image_column(data)
    names = ["" if value is None else str(value) for value in data.get_column(column)]
    unique = list(dict.fromkeys(names))  # a file listed twice is processed once
    targets = output_names(unique)
    written, reasons = {}, {}
    for i, name in enumerate(unique):
        if is_cancelled():
            return ClaheResult(None, [])
        try:
            rgb = read_rgb(_source_path(source, name))
        except UnreadableImageError as err:
            reasons[name] = str(err)
        else:
            result = clahe(to_gray(rgb), clip_limit, grid)
            write_png(folder / targets[name], result)
            height, width = result.shape
            size = (folder / targets[name]).stat().st_size
            written[name] = (targets[name], size, width, height)
        progress((i + 1) / len(unique))

    failures = [Failure(name, reasons[name]) for name in names if name in reasons]
    if not written:
        _remove_empty(folder)
        return ClaheResult(None, failures)
    return ClaheResult(_output_table(data, column, folder, names, written), failures)


def _source_path(source, name):
    """Full path of an image, or UnreadableImageError if name is not a file inside source.
    A path outside source would also be written outside the output folder."""
    if not name or name == "?":
        raise UnreadableImageError("no file name")
    if urlparse(name).scheme in ("http", "https", "ftp", "file", "data"):
        raise UnreadableImageError("URLs are not supported")
    relative = _normalize(name)
    if os.path.isabs(name) or os.path.splitdrive(name)[0] or relative.split("/")[0] == "..":
        raise UnreadableImageError("the path is outside the source folder")
    path = source / relative
    if not path.is_file():
        raise UnreadableImageError("file not found")
    return path


def _normalize(name):
    return posixpath.normpath(name.replace(os.path.sep, "/"))


def output_names(names):
    """Map each name in the image column to its PNG path relative to the output folder.

    a.jpg -> a.png. If several names give the same PNG, each gets its old extension in the
    name: a.jpg, a.png -> a_jpg.png, a_png.png, plus a number if that is taken too. Names
    are compared in lower case, because Windows file names are case-insensitive."""
    stems = {name: posixpath.splitext(_normalize(name)) for name in names}
    count = Counter(stem.lower() for stem, _ in stems.values())
    used = {stem for stem, n in count.items() if n == 1}
    result = {}
    for name, (stem, extension) in stems.items():
        if count[stem.lower()] > 1:
            base = stem = f"{stem}_{extension[1:]}" if extension else stem
            number = 2
            while stem.lower() in used:
                stem = f"{base}_{number}"
                number += 1
            used.add(stem.lower())
        result[name] = stem + ".png"
    return result


def read_rgb(path):
    """Read an image as an (h, w, 3) uint8 RGB array, turned upright by its EXIF tag.
    Raises UnreadableImageError for a damaged file or an unsupported kind of image."""
    try:
        with Image.open(path) as image:
            _check_kind(image)
            # Transposing loads the image, which clears the information _check_kind needs
            return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except UnreadableImageError:
        raise
    except Image.UnidentifiedImageError as err:
        raise UnreadableImageError("not a readable image") from err
    except Exception as err:  # Pillow has no common base class for damaged files
        raise UnreadableImageError(f"damaged or unreadable ({err})") from err


def _check_kind(image):
    """Reject images that Pillow would convert to 8-bit RGB with a wrong or reduced result.

    image.mode is not enough: a 16-bit RGB PNG also has mode RGB. The bit depth is only in
    the raw mode in image.tile, before loading."""
    if image.format in UNCHECKABLE_FORMATS:
        raise UnreadableImageError(f"{image.format} images are not supported")
    for tile in image.tile:
        args = tile.args if isinstance(tile.args, tuple) else (tile.args,)
        # BGR;16 is a BMP with 16 bits per pixel, so at most 6 bits per channel
        if any(isinstance(a, str) and ";16" in a and a != "BGR;16" for a in args):
            raise UnreadableImageError("16-bit images are not supported")
        if tile.codec_name.startswith("ppm") and args[-1] > 255:  # (raw mode, max. value)
            raise UnreadableImageError("16-bit images are not supported")
    if image.mode not in ACCEPTED_MODES:
        raise UnreadableImageError(f"image mode {image.mode} is not supported")


def write_png(path, gray):
    """Write through a temporary file, so path is either a complete PNG or absent."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(gray).save(temporary, format="PNG")
        os.replace(temporary, path)
    except OSError as err:
        _remove_file(temporary)
        raise WriteError(f"{path.name}: {err.strerror or err}") from err


def _remove_file(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # the write error is the one to report


def _remove_empty(folder):
    try:
        folder.rmdir()  # refuses a folder that is not empty
    except OSError:
        pass


def _output_table(data, column, folder, names, written):
    """The rows with a result; the image column points to the new files, and the size,
    width and height metas of Import Images describe them."""
    new_column = StringVariable(column.name)
    new_column.attributes = {**column.attributes, "origin": str(folder)}
    metas = [new_column if v is column else v for v in data.domain.metas]
    domain = Domain(data.domain.attributes, data.domain.class_vars, metas)
    rows = [i for i, name in enumerate(names) if name in written]
    table = data[rows].transform(domain)
    paths, sizes, widths, heights = zip(*(written[names[i]] for i in rows))
    with table.unlocked(table.metas):
        table.metas[:, metas.index(new_column)] = paths
        for i, variable in enumerate(metas):
            values = {"size": sizes, "width": widths, "height": heights}.get(variable.name)
            if values and isinstance(variable, ContinuousVariable):
                table.metas[:, i] = values
    return table

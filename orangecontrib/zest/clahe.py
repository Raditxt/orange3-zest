"""Adapter between image tables (Import Images) and zestcore.clahe: reads the images with
Pillow, writes the results as PNG to a new folder and builds the output table (ADR 0005).

The widget calls image_column() when data arrives, create_output_folder() when Apply is
pressed, and process_images() in a worker thread."""
import errno
import os
import posixpath
import re
import uuid
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NamedTuple, Optional

import numpy as np
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from PIL import Image, ImageOps

from zestcore.clahe import clahe, to_gray

FOLDER_SUFFIX = "_zest_clahe"
ACCEPTED_MODES = ("1", "L", "LA", "P", "RGB", "RGBA")
# Only formats whose bit depth is known: Pillow silently reduces many 16-bit images to 8 bits.
# JPEG and BMP have at most 8 bits per channel in Pillow; _check_kind checks PNG and TIFF.
ACCEPTED_FORMATS = ("PNG", "JPEG", "BMP", "TIFF")
TIFF_BITS_PER_SAMPLE = 258
URL = re.compile(r"\s*(https?|ftp|file|data):", re.IGNORECASE)
MAX_NAME = 255  # file name length on Windows and Linux


class NoImageColumnError(ValueError):
    """No string meta with attributes["type"] == "image"."""


class NoSourceFolderError(ValueError):
    """The image column has no origin folder, or that folder does not exist."""


class OutputFolderError(ValueError):
    """The output folder cannot be created."""


class WriteError(ValueError):
    """The disk is full or the output folder is not writable, so the run stopped.
    str(error) is the reason."""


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

    An unusable image is recorded in failures and skipped. Raises WriteError if no result
    can be written any more, and MemoryError. Finished PNGs stay after an error or a cancel.
    folder comes from create_output_folder(); it and the subfolders made here are removed if
    they are empty at the end."""
    created = [folder]
    try:
        return _process(data, folder, clip_limit, grid, progress, is_cancelled, created)
    finally:
        remove_empty(created)


def _process(data, folder, clip_limit, grid, progress, is_cancelled, created):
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
            result = clahe(to_gray(rgb), clip_limit, grid)
            size = write_png(folder, targets[name], result, created)
        except UnreadableImageError as err:
            reasons[name] = str(err)
        else:
            height, width = result.shape
            written[name] = (targets[name], size, width, height)
        progress((i + 1) / len(unique))

    failures = [Failure(name, reasons[name]) for name in names if name in reasons]
    if not written:
        return ClaheResult(None, failures)
    return ClaheResult(_output_table(data, column, folder, names, written), failures)


def has_finished_images(folder):
    """Whether folder has results; also False if it does not exist (any more)."""
    return any(path.is_file() for path in folder.rglob("*.png"))


def _source_path(source, name):
    """Full path of an image, or UnreadableImageError if name is not a file inside source.
    A path outside source would also be written outside the output folder."""
    if not name or name == "?":
        raise UnreadableImageError("no file name")
    if URL.match(name):
        raise UnreadableImageError("URLs are not supported")
    relative = _normalize(name)
    if os.path.isabs(name) or os.path.splitdrive(name)[0] or relative.split("/")[0] == "..":
        raise UnreadableImageError("the path is outside the source folder")
    path = source / relative
    if not os.path.isfile(path):  # unlike path.is_file(), never raises
        raise UnreadableImageError("file not found")
    return path


def _normalize(name):
    return posixpath.normpath(name.replace(os.path.sep, "/"))


def output_names(names):
    """Map each name in the image column to its PNG path relative to the output folder.

    a.jpg -> a.png. If several names give the same PNG, each gets its old extension in the
    name: a.jpg, a.png -> a_jpg.png, a_png.png, plus a number if that is taken too. The same
    is done if a folder has the name of the PNG: a.jpg, a.png/b.jpg -> a_jpg.png, a.png/b.png.
    Names are compared in lower case, because Windows file names are case-insensitive."""
    stems = {name: posixpath.splitext(_normalize(name)) for name in names}
    count = Counter(stem.lower() for stem, _ in stems.values())
    folders = {str(parent).lower() for stem, _ in stems.values()
               for parent in PurePosixPath(stem).parents}
    used = folders | {f"{stem}.png" for stem, n in count.items() if n == 1}
    result = {}
    for name, (stem, extension) in stems.items():
        target = f"{stem}.png"
        if count[stem.lower()] > 1 or target.lower() in folders:
            base = f"{stem}_{extension[1:]}" if extension else stem
            target = f"{base}.png"
            number = 2
            while target.lower() in used:
                target = f"{base}_{number}.png"
                number += 1
            used.add(target.lower())
        result[name] = target
    return result


def read_rgb(path):
    """Read an image as an (h, w, 3) uint8 RGB array, turned upright by its EXIF tag.
    Raises UnreadableImageError for a damaged file or an unsupported kind of image."""
    try:
        with Image.open(path) as image:
            _check_kind(image, path)
            return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnreadableImageError, MemoryError):  # too little memory is not a damaged file
        raise
    except Image.UnidentifiedImageError as err:
        raise UnreadableImageError("not a readable image") from err
    except Exception as err:  # Pillow has no common base class for damaged files
        raise UnreadableImageError(f"damaged or unreadable ({err})") from err


def _check_kind(image, path):
    """Reject images that Pillow would convert to 8-bit RGB with a wrong or reduced result.

    image.mode is not enough: 16-bit RGB images also have mode RGB. So the bit depth is read
    from the file's own header."""
    # MPO is a JPEG file with more pictures after the first, which is the one Pillow opens
    kind = "JPEG" if image.format == "MPO" else image.format
    if kind not in ACCEPTED_FORMATS:
        raise UnreadableImageError(
            f"{kind} images are not supported, only {', '.join(ACCEPTED_FORMATS)}")
    bits = 8
    if kind == "PNG":
        bits = _png_bit_depth(path)
    elif kind == "TIFF":
        bits = max(image.tag_v2.get(TIFF_BITS_PER_SAMPLE, (1,)))  # one value per channel
    if bits > 8:
        raise UnreadableImageError(f"{bits}-bit images are not supported")
    if image.mode not in ACCEPTED_MODES:
        raise UnreadableImageError(f"image mode {image.mode} is not supported")


def _png_bit_depth(path):
    """Bits per channel from the IHDR chunk, which the PNG standard requires to be first:
    signature (8 bytes), length (4), "IHDR" (4), width (4), height (4), bit depth (1)."""
    with open(path, "rb") as file:
        header = file.read(25)
    if header[12:16] != b"IHDR":
        raise UnreadableImageError("damaged or unreadable (no IHDR chunk at the start)")
    return header[24]


def write_png(folder, name, gray, created):
    """Write gray to folder/name and return the file size. It is written through a temporary
    file, so the PNG is either complete or absent. New subfolders are added to created.

    Raises WriteError if the next image would fail too (full disk, folder not writable), and
    UnreadableImageError if only this one cannot be saved."""
    path = folder / name
    # A short name of its own: name + ".tmp" can be too long, or be an existing folder
    temporary = path.with_name(f"{uuid.uuid4().hex[:8]}.tmp")
    try:
        _make_subfolders(folder, name, created)
        Image.fromarray(gray).save(temporary, format="PNG")
        os.replace(temporary, path)
        return path.stat().st_size
    except OSError as err:
        reason = err.strerror or err
        if err.errno in (errno.ENOSPC, errno.EDQUOT) or not _is_writable(folder):
            raise WriteError(f"{path.name}: {reason}") from err
        if len(path.name) > MAX_NAME:  # Windows only says "syntax is incorrect"
            raise UnreadableImageError("the name of the result is too long") from err
        raise UnreadableImageError(f"could not be saved ({reason})") from err
    finally:
        _remove_file(temporary)


def _make_subfolders(folder, name, created):
    """Make the folders of name inside folder, and add the new ones to created. folder itself
    is not made again if it is gone: the earlier results went with it."""
    for parent in reversed(PurePosixPath(name).parents[:-1]):  # the last one is "."
        try:
            (folder / parent).mkdir()
        except FileExistsError:
            continue
        created.append(folder / parent)


def _is_writable(folder):
    """Tried with a real file; os.access is not reliable for folders on Windows."""
    test_file = folder / f"{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(test_file, "wb") as file:
            file.write(b"0")
        return True
    except OSError:
        return False
    finally:
        _remove_file(test_file)


def _remove_file(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # an earlier error is the one to report


def remove_empty(folders):
    """Remove those of the folders that are empty, the last one first. Only pass folders that
    the run made itself."""
    for folder in reversed(folders):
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

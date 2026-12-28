"""Adapter orangecontrib.zest.clahe: reading, writing, names and the output table (ADR 0005)."""
import errno
import os
import pickle
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from PIL import Image

from clahe_images import image_table, save_image
from orangecontrib.zest import clahe as adapter
from orangecontrib.zest.clahe import (
    Failure, NoImageColumnError, NoSourceFolderError, OutputFolderError, UnreadableImageError,
    WriteError, create_output_folder, image_column, output_names, process_images, read_rgb)
from zestcore.clahe import clahe, to_gray

RNG = np.random.default_rng(0)
RGB = RNG.integers(0, 256, (40, 60, 3), dtype=np.uint8)


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    return folder


def run(data, clip=2.0, grid=(8, 8), **kwargs):
    folder = create_output_folder(image_column(data)[1])
    return folder, process_images(data, folder, clip, grid, **kwargs)


def png(path):
    return np.asarray(Image.open(path))


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


# --- Reading ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["a.png", "a.jpg"])
def test_exif_orientation_is_applied_as_in_opencv(source, name):
    exif = Image.Exif()
    exif[274] = 6  # rotate by 90 degrees
    Image.fromarray(RGB).save(source / name, exif=exif)
    got = read_rgb(source / name)
    assert got.shape == (60, 40, 3)
    np.testing.assert_array_equal(got[..., ::-1], cv2.imread(str(source / name)))


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGB", "RGBA"])
def test_accepted_modes_are_read_as_opencv_reads_them(source, mode):
    image = Image.fromarray(RGB).convert(mode)
    if mode in ("LA", "RGBA"):
        image.putalpha(Image.fromarray(RGB[..., 0]))  # alpha must be dropped, not blended
    image.save(source / "a.png")
    assert Image.open(source / "a.png").mode == mode
    np.testing.assert_array_equal(read_rgb(source / "a.png")[..., ::-1],
                                  cv2.imread(str(source / "a.png")))


@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("extension", ["png", "tif"])
def test_16_bit_is_rejected(source, channels, extension):
    shape = (20, 30) if channels == 1 else (20, 30, channels)
    path = source / f"a.{extension}"
    assert cv2.imwrite(str(path), RNG.integers(0, 65536, shape, dtype=np.uint16))
    with pytest.raises(UnreadableImageError, match="16-bit"):
        read_rgb(path)


def planar_tiff(pixels):
    """An uncompressed RGB TIFF with one plane per channel (PlanarConfiguration 2), which
    neither Pillow nor OpenCV can write."""
    height, width, _ = pixels.shape
    bits = 8 * pixels.itemsize
    planes = [pixels[..., c].astype(pixels.dtype.newbyteorder("<")).tobytes() for c in range(3)]
    lists = 8 + 2 + 10 * 12 + 4  # position after the header and the 10 tags
    first = lists + 6 + 12 + 12
    size = len(planes[0])
    short, long = 3, 4
    tags = [(256, short, 1, width), (257, short, 1, height), (258, short, 3, lists),
            (259, short, 1, 1), (262, short, 1, 2), (273, long, 3, lists + 6),
            (277, short, 1, 3), (278, short, 1, height), (279, long, 3, lists + 18),
            (284, short, 1, 2)]
    return b"".join([
        b"II*\0", struct.pack("<IH", 8, len(tags)),
        *(struct.pack("<HHII", *tag) for tag in tags), struct.pack("<I", 0),
        struct.pack("<3H", bits, bits, bits),
        struct.pack("<3I", *(first + i * size for i in range(3))),
        struct.pack("<3I", size, size, size), *planes])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_planar_tiff_is_read_only_if_8_bit(source, dtype):
    pixels = RNG.integers(0, np.iinfo(dtype).max + 1, (20, 30, 3), dtype=dtype)
    (source / "a.tif").write_bytes(planar_tiff(pixels))
    assert Image.open(source / "a.tif").mode == "RGB"  # the mode does not show the depth
    if dtype == np.uint8:
        np.testing.assert_array_equal(read_rgb(source / "a.tif"), pixels)
    else:
        with pytest.raises(UnreadableImageError, match="16-bit"):
            read_rgb(source / "a.tif")


def test_other_formats_are_rejected_by_name(source):
    """By the format Pillow finds, not by the extension. Pillow opens each of these."""
    image = Image.fromarray(RGB)
    image.save(source / "sgi.png", format="SGI", bpc=2)  # 16-bit
    image.save(source / "ppm.png", format="PPM")
    image.save(source / "gif.png", format="GIF")
    image.save(source / "webp.png", format="WEBP")
    assert cv2.imwrite(str(source / "16.png"), RGB.astype(np.uint16) * 257)
    content = (source / "16.png").read_bytes()
    (source / "ico.png").write_bytes(
        struct.pack("<3H4B2H2I", 0, 1, 1, 60, 40, 0, 0, 1, 48, len(content), 22) + content)
    for name in ("SGI", "PPM", "GIF", "WEBP", "ICO"):
        path = source / f"{name.lower()}.png"
        with Image.open(path) as opened:
            assert opened.format == name
        with pytest.raises(UnreadableImageError, match=f"^{name} images are not supported"):
            read_rgb(path)


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_mpo_is_read_as_the_jpeg_of_its_first_picture(source, orientation):
    exif = Image.Exif()
    exif[274] = orientation
    second = Image.fromarray(255 - RGB[:20, :30])
    Image.fromarray(RGB).save(source / "a.jpg", format="MPO", save_all=True,
                              append_images=[second], exif=exif)
    with Image.open(source / "a.jpg") as image:
        assert (image.format, image.n_frames) == ("MPO", 2)
    got = read_rgb(source / "a.jpg")
    assert got.dtype == np.uint8
    assert got.shape == ((60, 40, 3) if orientation in (6, 8) else (40, 60, 3))
    np.testing.assert_array_equal(got[..., ::-1], cv2.imread(str(source / "a.jpg")))


@pytest.mark.parametrize("extension", ["png", "bmp", "tif"])
def test_the_extension_does_not_matter(source, extension):
    Image.fromarray(RGB).save(source / f"a.{extension}")
    (source / f"a.{extension}").rename(source / "a.jpg")
    np.testing.assert_array_equal(read_rgb(source / "a.jpg"), RGB)


def test_32_bit_tiff_is_rejected(source):
    Image.fromarray(RGB).convert("F").save(source / "a.tif")
    with pytest.raises(UnreadableImageError, match="32-bit"):
        read_rgb(source / "a.tif")


@pytest.mark.parametrize("mode, extension", [("CMYK", "jpg"), ("CMYK", "tif")])
def test_other_modes_are_rejected_by_name(source, mode, extension):
    Image.fromarray(RGB).convert(mode).save(source / f"a.{extension}")
    with pytest.raises(UnreadableImageError, match=f"mode {mode} "):
        read_rgb(source / f"a.{extension}")


def test_out_of_memory_is_not_a_damaged_image(source, monkeypatch):
    save_image(source / "a.png", RGB)

    def fail(image):
        raise MemoryError

    monkeypatch.setattr(adapter.ImageOps, "exif_transpose", fail)
    with pytest.raises(MemoryError):
        run(image_table(source))
    assert not (source.parent / "images_zest_clahe").exists()  # empty, so removed


# --- Names and folders -----------------------------------------------------------------

@pytest.mark.parametrize("names, expected", [
    (["x/a.jpg", "y/a.jpg"], ["x/a.png", "y/a.png"]),
    (["a.jpg", "a.png"], ["a_jpg.png", "a_png.png"]),
    (["a.jpg", "A.PNG"], ["a_jpg.png", "A_PNG.png"]),
    (["a.jpg", "a.png", "a_jpg.bmp"], ["a_jpg_2.png", "a_png.png", "a_jpg.png"]),
    (["a.jpg", "a.JPG"], ["a_jpg.png", "a_JPG_2.png"]),
    (["a", "a.jpg"], ["a.png", "a_jpg.png"]),
    (["a.b.jpg"], ["a.b.png"]),
    # A folder can have the name of a result too
    (["scan.jpg", "scan.png/x.jpg"], ["scan_jpg.png", "scan.png/x.png"]),
    (["Scan.jpg", "scan.PNG/y/x.jpg"], ["Scan_jpg.png", "scan.PNG/y/x.png"]),
    (["a.jpg", "a.png/x.jpg", "a_jpg.png/x.jpg"],
     ["a_jpg_2.png", "a.png/x.png", "a_jpg.png/x.png"]),
    (["a", "a.png/x.jpg"], ["a_2.png", "a.png/x.png"]),
])
def test_output_names(names, expected):
    got = list(output_names(names).values())
    assert got == expected
    assert len({name.lower() for name in got}) == len(names)


def test_output_folder_is_new_and_next_to_the_source(source):
    folders = [create_output_folder(source) for _ in range(3)]
    assert [f.name for f in folders] == [
        "images_zest_clahe", "images_zest_clahe_2", "images_zest_clahe_3"]
    assert {f.parent for f in folders} == {source.parent}


def test_output_folder_error(source, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")
    monkeypatch.setattr(Path, "mkdir", refuse)
    with pytest.raises(OutputFolderError, match="images_zest_clahe.*Permission denied"):
        create_output_folder(source)


def test_drive_root_has_no_place_for_the_output():
    with pytest.raises(OutputFolderError):
        create_output_folder(Path(os.path.abspath(os.sep)))


# --- The image column ------------------------------------------------------------------

def test_no_image_column():
    with pytest.raises(NoImageColumnError):
        image_column(Table("iris"))


@pytest.mark.parametrize("origin", [None, "", "does/not/exist"])
def test_no_source_folder(origin):
    column = StringVariable("image")
    column.attributes["type"] = "image"
    if origin is not None:
        column.attributes["origin"] = origin
    data = Table.from_list(Domain([], metas=[column]), [["a.png"]])
    with pytest.raises(NoSourceFolderError):
        image_column(data)


# --- The whole run ---------------------------------------------------------------------

def test_files_and_table(source):
    for name in ("cat/a.jpg", "cat/b.png", "dog/a.png"):
        save_image(source / name, RNG.integers(0, 256, (45, 61, 3), dtype=np.uint8))
    before = {name: (source / name).read_bytes() for name in files(source)}
    data = image_table(source)
    metas = data.metas.copy()
    folder, result = run(data, clip=3.0, grid=(4, 5))

    assert files(folder) == ["cat/a.png", "cat/b.png", "dog/a.png"]
    for name in before:
        saved = png(folder / name.replace(".jpg", ".png"))
        np.testing.assert_array_equal(saved, clahe(to_gray(read_rgb(source / name)), 3.0, (4, 5)))

    table = result.table
    assert result.failures == []
    assert list(table.get_column("image")) == ["cat/a.png", "cat/b.png", "dog/a.png"]
    assert table.domain["image"].attributes == {"type": "image", "origin": str(folder)}
    assert [v.name for v in table.domain.metas] == [v.name for v in data.domain.metas]
    assert list(table.get_column("size")) == [
        (folder / name).stat().st_size for name in table.get_column("image")]
    assert set(table.get_column("width")) == {61} and set(table.get_column("height")) == {45}
    np.testing.assert_array_equal(table.Y, data.Y)
    assert list(table.get_column("image name")) == ["a", "b", "a"]

    # The input table and the source files are unchanged
    assert {name: (source / name).read_bytes() for name in files(source)} == before
    np.testing.assert_array_equal(data.metas, metas)
    assert data.domain["image"].attributes["origin"] == str(source)


def test_width_and_height_follow_the_exif_rotation(source):
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(RGB).save(source / "a.jpg", exif=exif)
    data = image_table(source)
    assert (data.get_column("width")[0], data.get_column("height")[0]) == (60, 40)
    table = run(data)[1].table
    assert (table.get_column("width")[0], table.get_column("height")[0]) == (40, 60)


def test_failed_images_do_not_stop_the_others(source):
    for name in ("a.png", "missing.png", "z.png"):
        save_image(source / name, RGB)
    content = (source / "a.png").read_bytes()
    (source / "half.png").write_bytes(content[:len(content) // 2])
    (source / "text.png").write_text("not an image")
    names = ["a.png", "half.png", "text.png", "missing.png", "http://example.com/a.png",
             "http://[x/a.png", "HTTPS://example.com/a.png", "",
             "../images/a.png", str(source / "a.png"), "z.png"]
    data = image_table(source, names)
    (source / "missing.png").unlink()
    folder, result = run(data)

    assert files(folder) == ["a.png", "z.png"]
    assert list(result.table.get_column("image")) == ["a.png", "z.png"]
    assert [f.name for f in result.failures] == names[1:-1]
    reasons = [f.reason for f in result.failures]
    assert reasons[0].startswith("damaged or unreadable")
    assert reasons[1:] == [
        "not a readable image", "file not found", *["URLs are not supported"] * 3,
        "no file name",
        "the path is outside the source folder", "the path is outside the source folder"]


def test_all_failed_leaves_no_folder(source):
    data = image_table(source, ["a.png", "b.png"])
    folder, result = run(data)
    assert result.table is None
    assert result.failures == [Failure("a.png", "file not found"),
                               Failure("b.png", "file not found")]
    assert not folder.exists()


def test_same_file_in_two_rows(source):
    save_image(source / "a.png", RGB)
    folder, result = run(image_table(source, ["a.png", "a.png"]))
    assert files(folder) == ["a.png"]
    assert list(result.table.get_column("image")) == ["a.png", "a.png"]


def test_other_columns_are_kept(source):
    save_image(source / "a.png", RGB)
    column = StringVariable("image")
    column.attributes.update(type="image", origin=str(source))
    domain = Domain([ContinuousVariable("x")], DiscreteVariable("y", ("p", "q")),
                    [column, StringVariable("note")])
    data = Table.from_list(domain, [[1.5, "q", "a.png", "n1"], [2.5, "p", "none.png", "n2"]])
    data.name = "pictures"
    table = run(data)[1].table
    assert table.X.tolist() == [[1.5]] and table.Y.tolist() == [1.0]
    assert table.get_column("note").tolist() == ["n1"]
    assert table.name == "pictures"
    assert table.ids.tolist() == data.ids[:1].tolist()


def test_progress_and_cancel(source):
    for name in ("a.png", "b.png", "c.png"):
        save_image(source / name, RGB)
    seen = []
    folder, result = run(image_table(source), progress=seen.append)
    assert seen == pytest.approx([1 / 3, 2 / 3, 1])

    seen.clear()
    folder, result = run(image_table(source), progress=seen.append,
                         is_cancelled=lambda: len(seen) == 2)
    assert result.table is None
    assert files(folder) == ["a.png", "b.png"]  # finished PNGs stay


@pytest.mark.parametrize("step", ["save", "replace"])
def test_write_error_stops_and_leaves_only_complete_files(source, monkeypatch, step):
    for name in ("a.png", "b.png", "c.png"):
        save_image(source / name, RGB)
    data = image_table(source)
    calls = []
    save, replace = Image.Image.save, os.replace

    def full_disk(path):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")

    def fake_save(self, path, **kwargs):
        save(self, path, **kwargs)
        if step == "save":  # the temporary file exists when the error comes
            full_disk(path)

    def fake_replace(old, new):
        if step == "replace":
            full_disk(new)
        replace(old, new)

    monkeypatch.setattr(Image.Image, "save", fake_save)
    monkeypatch.setattr(adapter.os, "replace", fake_replace)
    folder = create_output_folder(source)
    with pytest.raises(WriteError, match="b.png: No space left on device"):
        process_images(data, folder, 2.0, (8, 8))
    assert files(folder) == ["a.png"]


def test_folder_with_the_name_of_a_result(source):
    save_image(source / "scan.jpg", RGB)
    save_image(source / "scan.png" / "x.png", RGB)
    save_image(source / "x.png.tmp" / "y.png", RGB)  # nor may a temporary file collide
    save_image(source / "x.png", RGB)
    folder, result = run(image_table(source))
    assert result.failures == []
    assert files(folder) == ["scan.png/x.png", "scan_jpg.png", "x.png", "x.png.tmp/y.png"]


def test_long_file_names(source):
    """254 characters fit, also while writing. A result name over 255 is a failed row."""
    fits, too_long = "a" * 250 + ".png", "b" * 253 + ".x"
    save_image(source / fits, RGB)
    (source / fits).with_name(too_long).write_bytes((source / fits).read_bytes())
    save_image(source / "c.png", RGB)
    folder, result = run(image_table(source))
    assert files(folder) == [fits, "c.png"]
    assert result.failures == [Failure(too_long, "the name of the result is too long")]


def test_one_unwritable_result_is_a_failed_row(source, monkeypatch):
    """Not a full disk, and the folder accepts other files: the run continues."""
    for name in ("cat/a.png", "dog/b.png"):
        save_image(source / name, RGB)
    replace = os.replace

    def refuse_a(old, new):
        if Path(new).name == "a.png":
            raise PermissionError(errno.EACCES, "Permission denied")
        replace(old, new)

    monkeypatch.setattr(adapter.os, "replace", refuse_a)
    folder, result = run(image_table(source))
    assert files(folder) == ["dog/b.png"]
    assert not (folder / "cat").exists()  # no empty class folders
    assert result.failures == [Failure("cat/a.png", "could not be saved (Permission denied)")]


def test_unwritable_output_folder_stops(source, monkeypatch):
    for name in ("a.png", "b.png"):
        save_image(source / name, RGB)
    data = image_table(source)
    folder = create_output_folder(source)
    real_open, tried = open, []

    def refuse(path, mode="r", *args, **kwargs):
        if "w" in mode and folder in Path(path).parents:
            tried.append(path)
            raise PermissionError(errno.EACCES, "Permission denied")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", refuse)
    with pytest.raises(WriteError, match="a.png: Permission denied"):
        process_images(data, folder, 2.0, (8, 8))
    assert tried
    assert not folder.exists()  # empty, so removed


@pytest.mark.parametrize("error", [MemoryError, ValueError, KeyboardInterrupt])
def test_no_temporary_file_is_left_after_any_error(source, monkeypatch, error):
    for name in ("a.png", "b.png"):
        save_image(source / name, RGB)
    data = image_table(source)
    replace = os.replace

    def fail_on_b(old, new):  # the temporary file is complete at this point
        if Path(new).name == "b.png":
            assert Path(old).is_file()
            raise error
        replace(old, new)

    monkeypatch.setattr(adapter.os, "replace", fail_on_b)
    folder = create_output_folder(source)
    with pytest.raises(error):
        process_images(data, folder, 2.0, (8, 8))
    assert files(folder) == ["a.png"]


def test_cancel_before_the_first_image_leaves_no_folder(source):
    save_image(source / "a.png", RGB)
    folder, result = run(image_table(source), is_cancelled=lambda: True)
    assert result.table is None
    assert not folder.exists()


def test_only_empty_folders_of_this_run_are_removed(source, monkeypatch):
    """cat/ and dog/ are made by the run and stay empty. The other folders are not its own,
    even if they are empty, and note.txt is a file of someone else."""
    for name in ("cat/a.png", "dog/deep/b.png", "theirs/c.png"):
        save_image(source / name, RGB)
    data = image_table(source)
    folder = create_output_folder(source)
    (folder / "theirs").mkdir()
    (folder / "empty").mkdir()

    def refuse(old, new):
        if Path(new).name == "a.png":
            (folder / "cat" / "note.txt").write_text("keep")
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(adapter.os, "replace", refuse)
    assert process_images(data, folder, 2.0, (8, 8)).table is None
    left = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))
    assert left == ["cat", "cat/note.txt", "empty", "theirs"]


def test_output_folder_deleted_during_the_run_stops(source):
    """It is not made again: the finished images would be missing without a message."""
    for name in ("a.png", "cat/b.png"):
        save_image(source / name, RGB)
    data = image_table(source)
    folder = create_output_folder(source)
    with pytest.raises(WriteError):
        process_images(data, folder, 2.0, (8, 8), progress=lambda _: shutil.rmtree(folder))
    assert not folder.exists()


def test_pickle_output_table(source):
    """Save Data and other processes pickle tables; the image column must survive it."""
    for name in ("cat/a.jpg", "dog/b.png"):
        save_image(source / name, RGB)
    folder, result = run(image_table(source))
    table = result.table
    loaded = pickle.loads(pickle.dumps(table))
    np.testing.assert_array_equal(loaded.metas, table.metas)
    np.testing.assert_array_equal(loaded.Y, table.Y)
    assert loaded.domain == table.domain
    assert loaded.domain["image"].attributes == {"type": "image", "origin": str(folder)}
    assert image_column(loaded)[1] == folder  # usable as input again
    assert all((folder / name).is_file() for name in loaded.get_column("image"))


def test_table_from_the_real_import_images(source):
    """The format this adapter relies on. Orange3-ImageAnalytics is not installed in CI."""
    module = pytest.importorskip("orangecontrib.imageanalytics.import_images")
    for name in ("cat/a.jpg", "dog/b.png"):
        save_image(source / name, RGB)
    data, _ = module.ImportImages()(str(source))
    folder, result = run(data)
    again, skipped = module.ImportImages()(str(folder))
    assert skipped == 0
    for name in ("category", "image", "size", "width", "height"):
        assert list(result.table.get_column(name)) == list(again.get_column(name))

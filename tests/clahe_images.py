"""Image files and Import Images style tables for the Zest CLAHE tests. CI does not have
Orange3-ImageAnalytics, so the table is built here in the same format
(orangecontrib/imageanalytics/import_images.py, create_table)."""
import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from PIL import Image


def save_image(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def image_table(folder, names=None):
    """Table of the images in folder, or of the given names, which need not exist."""
    if names is None:
        names = sorted(p.relative_to(folder).as_posix()
                       for p in folder.rglob("*") if p.is_file())
    column = StringVariable("image")
    column.attributes.update(type="image", origin=str(folder))
    classes = [name.rpartition("/")[0] or "." for name in names]
    category = DiscreteVariable("category", sorted(set(classes)))
    domain = Domain([], category, [StringVariable("image name"), column,
                                   *map(ContinuousVariable, ("size", "width", "height"))])
    metas = []
    for name in names:
        size = width = height = np.nan
        if name and (folder / name).is_file():
            size = (folder / name).stat().st_size
            try:
                with Image.open(folder / name) as image:
                    width, height = image.size  # before any EXIF rotation, as in Import Images
            except OSError:
                pass
        stem = name.rpartition("/")[2].rpartition(".")[0]
        metas.append([stem, name, size, width, height])
    return Table.from_numpy(domain, np.empty((len(names), 0)),
                            np.array([category.to_val(c) for c in classes], dtype=float),
                            np.array(metas, dtype=object))

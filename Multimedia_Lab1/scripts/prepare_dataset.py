"""Extract and verify COIL-100, then write the Lab 1 query and gallery lists.

Run python -m scripts.prepare_dataset to download and extract the official ZIP.
An existing archive or extraction can be reused. The script uses only
the Python standard library.

Dataset source
https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php
https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip
S. A. Nene, S. K. Nayar, and H. Murase, Columbia Object Image Library
(COIL-100), Columbia University Technical Report CUCS-006-96, February 1996.
"""

import csv
import struct
import zlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile

from .download_resources import DATASET, PROJECT_DIR, ensure_resource


ARCHIVE_PATH = DATASET.path
DATA_DIR = ARCHIVE_PATH.parent
ARCHIVE_DIRECTORY_PATH = DATA_DIR / "coil-100.zip.directory"
IMAGE_DIR = DATA_DIR / "coil-100"
OBJECT_IDS = range(1, 101)
VIEWING_ANGLES = range(0, 360, 5)
QUERY_ANGLES = (0, 90, 180, 270)
IMAGE_SIZE = (128, 128)
PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"


class ImageRecord(NamedTuple):
    image_id: str
    relative_path: str
    object_id: int
    angle_degrees: int


def check_image_names(actual, expected, location):
    missing = expected - actual
    unexpected = actual - expected
    if missing or unexpected:
        raise ValueError(
            f"{location} has {len(missing)} missing images "
            f"({sorted(missing)[:3]}) and {len(unexpected)} unexpected images "
            f"({sorted(unexpected)[:3]})."
        )


def check_archive_members(archive, expected):
    members = {}
    for member in archive.infolist():
        folder, separator, name = member.filename.partition("/")
        if member.filename == f"{IMAGE_DIR.name}/" and member.is_dir():
            continue
        if (
            folder != IMAGE_DIR.name
            or not separator
            or name in ("", ".", "..")
            or any(char in name for char in ("/", "\\", ":"))
        ):
            raise ValueError(f"Unexpected COIL-100 ZIP path {member.filename!r}.")
        if name in members:
            raise ValueError(f"Duplicate COIL-100 ZIP member {name}.")
        members[name] = member

    archive_images = {name for name in members if name.lower().endswith(".png")}
    check_image_names(archive_images, expected.keys(), ARCHIVE_PATH.name)
    return members


def load_images():
    expected = {
        f"obj{object_id}__{angle}.png": (object_id, angle)
        for object_id in OBJECT_IDS
        for angle in VIEWING_ANGLES
    }
    source = ARCHIVE_PATH
    if not source.exists() and IMAGE_DIR.is_dir():
        # The saved end of the official ZIP can verify an existing extraction.
        if not ARCHIVE_DIRECTORY_PATH.is_file():
            return read_images(IMAGE_DIR, expected, {})
        source = ARCHIVE_DIRECTORY_PATH
    else:
        source = ensure_resource(DATASET)

    with ZipFile(source) as archive:
        members = check_archive_members(archive, expected)
        if IMAGE_DIR.exists():
            return read_images(IMAGE_DIR, expected, members)

        # Publish the extracted folder after all images have passed validation.
        with TemporaryDirectory(prefix="extraction-", dir=DATA_DIR) as temporary:
            archive.extractall(temporary)
            extracted = Path(temporary) / IMAGE_DIR.name
            images = read_images(extracted, expected, members)
            extracted.rename(IMAGE_DIR)
    return images


def read_images(folder, expected, members):
    paths = {
        path.name: path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".png"
    }
    check_image_names(paths.keys(), expected.keys(), folder.name)

    images = []
    for name, (object_id, angle) in expected.items():
        path = paths[name]
        image_bytes = path.read_bytes()
        member = members.get(name)
        if member and (
            len(image_bytes) != member.file_size or zlib.crc32(image_bytes) != member.CRC
        ):
            raise ValueError(f"{path.name} differs from the ZIP member.")
        if len(image_bytes) < 33 or not image_bytes.startswith(PNG_HEADER):
            raise ValueError(f"{path.name} has no valid PNG image header.")
        width, height = struct.unpack_from(">II", image_bytes, 16)
        if (width, height) != IMAGE_SIZE:
            raise ValueError(f"{path.name} is {width} × {height}, expected 128 × 128.")
        relative_path = (IMAGE_DIR / name).relative_to(PROJECT_DIR).as_posix()
        images.append(ImageRecord(path.stem, relative_path, object_id, angle))
    return images


def split_images(images):
    queries = []
    gallery = []
    for image in images:
        query_angle = QUERY_ANGLES[(image.object_id - 1) % len(QUERY_ANGLES)]
        if image.angle_degrees == query_angle:
            queries.append(image)
        else:
            gallery.append(image)

    query_ids = {image.image_id for image in queries}
    gallery_ids = {image.image_id for image in gallery}
    overlap = query_ids & gallery_ids
    if overlap or (query_ids | gallery_ids) != {image.image_id for image in images}:
        raise ValueError("Query and gallery IDs must be disjoint and cover all images.")
    if Counter(image.object_id for image in queries) != dict.fromkeys(OBJECT_IDS, 1):
        raise ValueError("Expected one query per object.")
    if Counter(image.angle_degrees for image in queries) != dict.fromkeys(QUERY_ANGLES, 25):
        raise ValueError("Expected 25 queries for each of 0, 90, 180, and 270 degrees.")
    if Counter(image.object_id for image in gallery) != dict.fromkeys(OBJECT_IDS, 71):
        raise ValueError("Expected 71 same-object gallery images per query.")
    return queries, gallery


def write_metadata(queries, gallery):
    with TemporaryDirectory(prefix="metadata-", dir=DATA_DIR) as temporary:
        for name, rows in (("queries.csv", queries), ("gallery.csv", gallery)):
            with (Path(temporary) / name).open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(ImageRecord._fields)
                writer.writerows(rows)
        for name in ("queries.csv", "gallery.csv"):
            (Path(temporary) / name).replace(DATA_DIR / name)


def main():
    try:
        images = load_images()
        queries, gallery = split_images(images)
        write_metadata(queries, gallery)
    except (OSError, ValueError, BadZipFile) as error:
        raise SystemExit(f"Dataset preparation failed: {error}") from error

    print(f"Verified {len(images):,} PNG images at 128 x 128 pixels.")
    print(f"Verified {len({image.object_id for image in images})} objects, IDs 1 through 100.")
    print("Verified one obj<object_id>__<angle>.png per object and angle.")
    print("Verified 72 viewing angles per object from 0 to 355 degrees in steps of 5.")
    print(f"Queries: {len(queries):,} | Gallery: {len(gallery):,} | Shared image IDs: 0")
    queries_per_angle = Counter(image.angle_degrees for image in queries)
    print(f"Queries per angle {dict(sorted(queries_per_angle.items()))}")
    print("Relevance: same object ID at any viewing angle (71 gallery matches per query).")
    print("Wrote data/queries.csv and data/gallery.csv.")


if __name__ == "__main__":
    main()

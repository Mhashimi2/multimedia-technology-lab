"""Extract and verify the COIL-100 VGG16-GeM descriptor cache.

The query and gallery descriptor rows follow their CSV order. Each
descriptor at index i belongs to the image described by metadata row i
in the same split.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from .gem_model import DESCRIPTOR_DIM, VGG16GeM, load_model
from .prepare_dataset import DATA_DIR, IMAGE_DIR, PROJECT_DIR, ImageRecord


CACHE_PATH = PROJECT_DIR / "features" / "coil100_vgg16_gem.npz"
DEFAULT_BATCH_SIZE = 32
NORM_TOLERANCE = 1e-5


def read_split(path: Path, count: int) -> list[ImageRecord]:
    records = []
    image_folder = IMAGE_DIR.relative_to(PROJECT_DIR).as_posix()

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(ImageRecord._fields):
            raise ValueError(f"Unexpected CSV columns in {path.name}.")
        for line, row in enumerate(reader, start=2):
            record = ImageRecord(
                row["image_id"],
                row["relative_path"],
                int(row["object_id"]),
                int(row["angle_degrees"]),
            )
            expected_id = f"obj{record.object_id}__{record.angle_degrees}"
            expected_path = f"{image_folder}/{expected_id}.png"
            if record.image_id != expected_id or record.relative_path != expected_path:
                raise ValueError(f"Image ID, path, and labels disagree in {path.name} at row {line}.")
            records.append(record)

    if len(records) != count or len({row.image_id for row in records}) != count:
        raise ValueError(f"Expected {count:,} unique image records in {path.name}.")
    return records


def read_splits() -> dict[str, list[ImageRecord]]:
    queries = read_split(DATA_DIR / "queries.csv", 100)
    gallery = read_split(DATA_DIR / "gallery.csv", 7100)
    if {row.image_id for row in queries} & {row.image_id for row in gallery}:
        raise ValueError("Query and gallery image IDs must be disjoint.")
    return {"query": queries, "gallery": gallery}


def metadata_array(records: list[ImageRecord]) -> np.ndarray:
    image_id_length = max(len(record.image_id) for record in records)
    path_length = max(len(record.relative_path) for record in records)
    dtype = [
        ("image_id", f"U{image_id_length}"),
        ("relative_path", f"U{path_length}"),
        ("object_id", np.int32),
        ("angle_degrees", np.int32),
    ]
    return np.array(records, dtype=dtype)


@torch.inference_mode()
def extract_descriptors(
    model: VGG16GeM, records: list[ImageRecord], batch_size: int, split: str
) -> np.ndarray:
    descriptors = np.empty((len(records), DESCRIPTOR_DIM), dtype=np.float32)
    started = perf_counter()

    for start in range(0, len(records), batch_size):
        stop = min(start + batch_size, len(records))
        images = [model.preprocess_image(PROJECT_DIR / row.relative_path) for row in records[start:stop]]
        batch = torch.stack(images).contiguous(memory_format=torch.channels_last)
        output = model(batch)
        if output.shape != (stop - start, DESCRIPTOR_DIM) or output.dtype != torch.float32:
            raise ValueError(f"Invalid descriptor shape or dtype for {split} batch at row {start}.")
        descriptors[start:stop] = output.numpy()

        if stop == len(records) or stop // 1000 > start // 1000:
            print(
                f"{split} extracted {stop:,}/{len(records):,} descriptors "
                f"in {perf_counter() - started:.2f} s",
                flush=True,
            )
    return descriptors


def verify_cache(
    path: Path, splits: dict[str, list[ImageRecord]]
) -> dict[str, tuple[float, float]]:
    norm_ranges = {}
    expected_keys = {f"{split}_{suffix}" for split in splits for suffix in ("descriptors", "metadata")}
    with np.load(path, allow_pickle=False) as cache:
        if set(cache.files) != expected_keys:
            raise ValueError("Unexpected arrays in the feature cache.")

        for split, records in splits.items():
            descriptors = cache[f"{split}_descriptors"]
            metadata = cache[f"{split}_metadata"]
            expected = metadata_array(records)
            if metadata.dtype != expected.dtype or not np.array_equal(metadata, expected):
                raise ValueError(f"Saved {split} metadata differs from the CSV row order.")
            if descriptors.shape != (len(records), DESCRIPTOR_DIM) or descriptors.dtype != np.float32:
                raise ValueError(f"Saved {split} descriptors have an invalid shape or dtype.")
            if not np.isfinite(descriptors).all():
                raise ValueError(f"Saved {split} descriptors contain non-finite values.")
            norms = np.linalg.norm(descriptors.astype(np.float64), axis=1)
            if np.max(np.abs(norms - 1.0)) > NORM_TOLERANCE:
                raise ValueError(f"Saved {split} descriptors are outside the L2 norm tolerance.")
            norm_ranges[split] = (float(norms.min()), float(norms.max()))
    return norm_ranges


def extract_and_save(
    splits: dict[str, list[ImageRecord]], batch_size: int
) -> dict[str, tuple[float, float]]:
    model = load_model().to(memory_format=torch.channels_last)
    print(f"Extracting with FP32 on CPU, batch size {batch_size}, {torch.get_num_threads()} threads", flush=True)
    arrays = {}
    for split, records in splits.items():
        arrays[f"{split}_descriptors"] = extract_descriptors(model, records, batch_size, split)
        arrays[f"{split}_metadata"] = metadata_array(records)

    CACHE_PATH.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CACHE_PATH.parent) as temporary:
        staged_cache = Path(temporary) / CACHE_PATH.name
        np.savez(staged_cache, **arrays)
        norm_ranges = verify_cache(staged_cache, splits)
        staged_cache.replace(CACHE_PATH)
    print(f"Saved {CACHE_PATH.relative_to(PROJECT_DIR).as_posix()}")
    return norm_ranges


def main():
    parser = argparse.ArgumentParser(description="Extract or verify the COIL-100 descriptor cache.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--verify-only", action="store_true", help="Check the saved cache against the CSVs.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    started = perf_counter()
    splits = read_splits()
    if args.verify_only:
        norm_ranges = verify_cache(CACHE_PATH, splits)
    else:
        norm_ranges = extract_and_save(splits, args.batch_size)

    for split, (minimum, maximum) in norm_ranges.items():
        print(
            f"Verified {split} ({len(splits[split]):,}, {DESCRIPTOR_DIM}) float32 descriptors, "
            f"all finite and aligned with the CSV, L2 norms {minimum:.9f} to {maximum:.9f}"
        )
    print(f"Total elapsed {perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()

"""Download and verify the official COIL-100 archive and VGG16-GeM checkpoint."""

import argparse
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from time import sleep
from typing import NamedTuple
from urllib.request import Request, urlopen


PROJECT_DIR = Path(__file__).resolve().parents[1]
RANGE_SIZE = 8 * 1024 * 1024
READ_SIZE = 256 * 1024
ATTEMPTS = 3
TIMEOUT = 30


class Resource(NamedTuple):
    path: Path
    url: str
    size: int
    sha256: str


# Columbia CAVE release. The archive digest is published by TensorFlow Datasets.
# https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/coil100/checksums.tsv
DATASET = Resource(
    PROJECT_DIR / "data" / "coil-100.zip",
    "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip",
    130_688_843,
    "fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7",
)

# Radenović, Tolias, and Chum's original retrievalSfM120k-vgg16-gem release.
# https://github.com/filipradenovic/cnnimageretrieval-pytorch/blob/master/cirtorch/examples/test.py
CHECKPOINT = Resource(
    PROJECT_DIR / "checkpoints" / "retrievalSfM120k-vgg16-gem-b4dcdc6.pth",
    "https://cmp.felk.cvut.cz/cnnimageretrieval/data/networks/retrieval-SfM-120k/"
    "retrievalSfM120k-vgg16-gem-b4dcdc6.pth",
    65_121_467,
    "b4dcdc6b1dc22d9291a27417034a9fa608f697556d26116fafbfa99b5ce0ab95",
)


def matches_release(path: Path, resource: Resource) -> bool:
    if path.stat().st_size != resource.size:
        return False
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == resource.sha256


def transfer(resource: Resource, partial: Path):
    offset = partial.stat().st_size if partial.exists() else 0
    print(f"Downloading {resource.path.name} from byte {offset:,}.", flush=True)
    while offset < resource.size:
        end = min(offset + RANGE_SIZE, resource.size) - 1
        request = Request(
            resource.url,
            headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
        )
        with urlopen(request, timeout=TIMEOUT) as response:
            if response.status == 206:
                expected_range = f"bytes {offset}-{end}/{resource.size}"
                if response.headers.get("Content-Range") != expected_range:
                    raise OSError(f"Unexpected HTTP range for {resource.path.name}.")
                mode, limit = "ab", end + 1
            elif response.status == 200:
                # The server sent the whole file. Start the partial file again.
                offset, mode, limit = 0, "wb", resource.size
            else:
                raise OSError(f"Unexpected HTTP status {response.status}.")

            with partial.open(mode) as file:
                while block := response.read(READ_SIZE):
                    if offset + len(block) > limit:
                        raise OSError(f"Server sent extra bytes for {resource.path.name}.")
                    file.write(block)
                    offset += len(block)

            if offset != limit:
                raise OSError(f"Transfer stopped at byte {offset:,} of {limit:,}.")


def ensure_resource(resource: Resource) -> Path:
    path = resource.path
    if path.exists():
        if not matches_release(path, resource):
            raise ValueError(f"Size or SHA-256 mismatch for {path}. Replace it with the original release file.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        if partial.exists() and partial.stat().st_size > resource.size:
            partial.unlink()

        for attempt in range(1, ATTEMPTS + 1):
            try:
                transfer(resource, partial)
                if not matches_release(partial, resource):
                    partial.unlink()
                    raise OSError("Download failed the size or SHA-256 check.")
                partial.replace(path)
                break
            except (OSError, HTTPException) as error:
                if attempt == ATTEMPTS:
                    raise OSError(f"Download failed after {ATTEMPTS} attempts. {error}") from error
                print(f"Attempt {attempt} failed. {error} Retrying.", flush=True)
                sleep(attempt)

    print(f"Verified {path.name} ({resource.size:,} bytes, SHA-256 {resource.sha256}).", flush=True)
    return path


def main():
    resources = {"dataset": DATASET, "checkpoint": CHECKPOINT}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resource", choices=resources)
    args = parser.parse_args()
    try:
        ensure_resource(resources[args.resource])
    except (OSError, ValueError) as error:
        raise SystemExit(f"Resource preparation failed. {error}") from error


if __name__ == "__main__":
    main()

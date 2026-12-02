"""Prepare TVSum (Song et al., CVPR 2015) and the authors' DSNet resources.

The feature and checkpoint archives come from https://github.com/li-plus/DSNet.
The TVSum release comes from https://people.csail.mit.edu/yalesong/tvsum/.
"""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep
from urllib.request import Request, urlopen
import zipfile


ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "resources"
VIDEO_ID = "AwmHb44_ouw"
BLOCK = 1024 * 1024
RANGE_SIZE = 8 * BLOCK
RETRIES = 3


@dataclass(frozen=True)
class FileSpec:
    name: str
    size: int
    sha256: str | None = None

    def verify(self, path):
        size = path.stat().st_size
        if size != self.size:
            raise ValueError(f"{path} has {size:,} bytes. Expected {self.size:,}.")
        if self.sha256 is not None:
            with path.open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
            if actual != self.sha256:
                raise ValueError(f"SHA-256 mismatch for {path}: {actual}. Expected {self.sha256}.")


VIDEO = FileSpec(
    f"tvsum/{VIDEO_ID}.mp4", 19_246_027,
    "82ecca1de0363253060bb3c19e2f5dbd4080bfc0cd790db23c3e73ffd76a602f",
)
INDEX = FileSpec(
    "tvsum/ydata-tvsum50-info.tsv", 5_484,
    "162e37e5d027d293d5e7877aa0b7fdac417a2e7c077b95a159334717202ea59d",
)
FEATURES = FileSpec(
    "features/eccv16_dataset_tvsum_google_pool5.h5", 125_126_256,
    "ec9cbcc715887d30ba2ad46764cb810f07eb6d6241e96c0eac5fca51d398228b",
)
CHECKPOINT = FileSpec(
    "checkpoints/tvsum.yml.0.pt", 17_315_948,
    "78fdfe7e43809dc2f39a927f6797461854ca6f56669c02bfe99789d7d1ca89fc",
)
ASSETS = (VIDEO, INDEX, FEATURES, CHECKPOINT)

TVSUM_TAR = FileSpec(
    "tvsum50_ver_1_1.tgz", 671_779_858,
    "407d340bcd06fdc6d17374ebe6760b4a96816bcace228559c8283d9fb2520dea",
)
FEATURES_ZIP = FileSpec(
    "dsnet_datasets.zip", 185_891_012,
    "d7f42e604bde05bad4aa14c2cb4bed32f15db55965ef78f8278a874091586532",
)
CHECKPOINT_ZIP = FileSpec(
    "pretrain_af_basic.zip", 160_092_350,
    "8941bf7973f8f896117947df7f506f1612a7e2da2bceb491f7b53bf959f67866",
)
ARCHIVES = {
    TVSUM_TAR: (
        "https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz",
    ),
    FEATURES_ZIP: (
        "https://dl.dropboxusercontent.com/s/tdknvkpz1jp6iuz/dsnet_datasets.zip",
        "https://www.dropbox.com/s/tdknvkpz1jp6iuz/dsnet_datasets.zip?dl=1",
    ),
    CHECKPOINT_ZIP: (
        "https://dl.dropboxusercontent.com/s/2hjngmb0f97nxj0/pretrain_af_basic.zip",
        "https://www.dropbox.com/s/2hjngmb0f97nxj0/pretrain_af_basic.zip?dl=1",
    ),
}

TVSUM_PREFIX = "ydata-tvsum50-v1_1/"
TVSUM_MEMBERS = {
    VIDEO: ("ydata-tvsum50-video.zip", f"video/{VIDEO_ID}.mp4"),
    INDEX: ("ydata-tvsum50-data.zip", "data/ydata-tvsum50-info.tsv"),
}
CLASS_PREFIX = "Data/tvsum50_ver_1_1/" + TVSUM_PREFIX
CLASS_ARCHIVE = "Data-20261111T165339Z-1-001.zip"
CLASS_MEMBERS = {
    VIDEO: CLASS_PREFIX + f"ydata-tvsum50-video/video/{VIDEO_ID}.mp4",
    INDEX: CLASS_PREFIX + "ydata-tvsum50-data/data/ydata-tvsum50-info.tsv",
    FEATURES: "Data/dsnet_datasets/" + Path(FEATURES.name).name,
}
FEATURES_MEMBER = Path(FEATURES.name).name
CHECKPOINT_MEMBER = "pretrain_af_basic/checkpoint/" + Path(CHECKPOINT.name).name


def install_member(bundle, name, asset):
    """Verify an extracted file before publishing it at its final path."""
    target = RESOURCES / asset.name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with bundle.open(name) as source, NamedTemporaryFile(
            dir=target.parent, prefix=".incoming-", delete=False
        ) as output:
            temporary = Path(output.name)
            shutil.copyfileobj(source, output, BLOCK)
        asset.verify(temporary)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Verified {asset.name} ({asset.size:,} bytes)", flush=True)


def download_range(spec, url, partial):
    offset = partial.stat().st_size if partial.exists() else 0
    end = min(offset + RANGE_SIZE, spec.size) - 1
    request = Request(url, headers={"Range": f"bytes={offset}-{end}",
                                    "Accept-Encoding": "identity", "User-Agent": "TVSum-DSNet-Lab3/1.0"})
    with urlopen(request, timeout=45) as response:
        if response.headers.get_content_type() in {"text/html", "application/json"}:
            raise OSError("The server returned a web page instead of the archive")
        if response.status == 206:
            header = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header)
            if match is None:
                raise OSError(f"Invalid Content-Range: {header!r}")
            first, last, total = map(int, match.groups())
            if first != offset or total != spec.size or not first <= last <= end:
                raise OSError(f"Unexpected Content-Range: {header!r}")
            mode, remaining = "ab", last - first + 1
        elif response.status == 200:
            # A server that ignores Range starts the archive from byte zero.
            mode, remaining = "wb", spec.size
        else:
            raise OSError(f"Unexpected HTTP status: {response.status}")
        length = response.headers.get("Content-Length")
        if length is not None and length != str(remaining):
            raise OSError(f"Unexpected transfer length: {length}. Expected {remaining}.")
        with partial.open(mode) as output:
            while remaining:
                chunk = response.read(min(BLOCK, remaining))
                if not chunk:
                    raise OSError(f"Transfer ended {remaining:,} bytes early")
                output.write(chunk)
                remaining -= len(chunk)


def download(spec, partial):
    if partial.exists() and partial.stat().st_size > spec.size:
        partial.unlink()
    last_error = None
    for url in ARCHIVES[spec]:
        offset = partial.stat().st_size if partial.exists() else 0
        print(f"Downloading {spec.name} from byte {offset:,} at {url}", flush=True)
        failures = 0
        while failures < RETRIES:
            try:
                if not partial.exists() or partial.stat().st_size < spec.size:
                    download_range(spec, url, partial)
                if partial.stat().st_size < spec.size:
                    failures = 0
                    continue
                try:
                    spec.verify(partial)
                except ValueError:
                    partial.unlink()
                    raise
                print(f"Verified archive {spec.name} ({spec.size:,} bytes)", flush=True)
                return
            except (HTTPException, OSError, ValueError) as error:
                last_error = error
                failures += 1
                offset = partial.stat().st_size if partial.exists() else 0
                print(f"Attempt {failures}/{RETRIES} failed at byte {offset:,}: {error}",
                      file=sys.stderr, flush=True)
                if failures < RETRIES:
                    sleep(2 ** (failures - 1))
    raise OSError(f"Could not download {spec.name}. See README.md. {last_error}") from last_error


@contextmanager
def downloaded_archive(spec, path):
    """Keep interrupted data for resume, then discard it after verified extraction."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    lock = path.with_suffix(path.suffix + ".lock")
    with lock.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise OSError(f"Another process is preparing {spec.name}. Try again when it finishes.") from error
        download(spec, partial)
        yield partial
        partial.unlink()


def import_tvsum(path, assets, scratch):
    """Extract only the requested members of TVSum's nested ZIP archives."""
    wanted = {TVSUM_PREFIX + TVSUM_MEMBERS[a][0]: a for a in assets}
    with tarfile.open(path, "r|gz") as package:
        for item in package:
            asset = wanted.pop(item.name.removeprefix("./"), None)
            if asset is None:
                continue
            zip_name, member_name = TVSUM_MEMBERS[asset]
            nested = scratch / zip_name
            with package.extractfile(item) as source, nested.open("wb") as output:
                shutil.copyfileobj(source, output, BLOCK)
            with zipfile.ZipFile(nested) as bundle:
                install_member(bundle, member_name, asset)
            nested.unlink()
            if not wanted:
                return
    raise ValueError(f"Missing expected members of {path}: {', '.join(wanted)}")


def prepare(target, class_zip, supplied, offline):
    requested = {"all": ASSETS, "dataset": (VIDEO, INDEX, FEATURES), "checkpoint": (CHECKPOINT,)}[target]
    missing = set()
    for asset in requested:
        path = RESOURCES / asset.name
        if path.exists():
            asset.verify(path)
            print(f"Verified existing {asset.name}", flush=True)
        else:
            missing.add(asset)

    local_class_zip = RESOURCES / "downloads" / CLASS_ARCHIVE
    if class_zip is None and local_class_zip.is_file():
        class_zip = local_class_zip
    class_assets = [asset for asset in CLASS_MEMBERS if asset in missing]
    if class_zip is not None and class_assets:
        print(f"Importing from class data: {class_zip}", flush=True)
        with zipfile.ZipFile(class_zip) as bundle:
            for asset in class_assets:
                install_member(bundle, CLASS_MEMBERS[asset], asset)
                missing.remove(asset)

    jobs = (
        (TVSUM_TAR, (VIDEO, INDEX)),
        (FEATURES_ZIP, (FEATURES,)),
        (CHECKPOINT_ZIP, (CHECKPOINT,)),
    )
    for archive, assets in jobs:
        needed = [asset for asset in assets if asset in missing]
        if not needed:
            continue
        path = supplied.get(archive.name, RESOURCES / "downloads" / archive.name)
        local = path.exists() or archive.name in supplied
        if local:
            archive.verify(path)
            print(f"Importing from local archive: {path}", flush=True)
        elif offline:
            raise FileNotFoundError(f"Missing {path}. See the manual download steps in README.md.")

        RESOURCES.mkdir(parents=True, exist_ok=True)
        archive_source = nullcontext(path) if local else downloaded_archive(archive, path)
        with archive_source as verified_path, TemporaryDirectory(dir=RESOURCES, prefix=".import-") as directory:
            scratch = Path(directory)
            if archive == TVSUM_TAR:
                import_tvsum(verified_path, needed, scratch)
            else:
                member = FEATURES_MEMBER if archive == FEATURES_ZIP else CHECKPOINT_MEMBER
                with zipfile.ZipFile(verified_path) as bundle:
                    install_member(bundle, member, needed[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("all", "dataset", "checkpoint"), nargs="?", default="all")
    parser.add_argument("--offline", action="store_true", help="use local files only")
    parser.add_argument("--class-zip", type=Path, help="teacher's class data ZIP, if available")
    parser.add_argument("--archive", type=Path, action="append", default=[],
                        help="path to an official archive under its release name (repeatable)")
    args = parser.parse_args()
    allowed = {archive.name for archive in ARCHIVES}
    supplied = {path.name: path for path in args.archive}
    if len(supplied) != len(args.archive) or not supplied.keys() <= allowed:
        parser.error(f"--archive accepts one copy of each of: {', '.join(sorted(allowed))}")
    try:
        prepare(args.target, args.class_zip, supplied, args.offline)
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Resource preparation failed: {error}\n")


if __name__ == "__main__":
    main()

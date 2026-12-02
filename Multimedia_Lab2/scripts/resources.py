"""Fetch and verify the two upstream archives used in Lab 2."""

import argparse
import csv
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


ROOT = Path(__file__).resolve().parents[1]
BUFFER = 1024 * 1024
RANGE_SIZE = 32 * BUFFER
RETRIES = 4
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
TVSUM_INFO = "ydata-tvsum50-info.tsv"
CHECKPOINT_FILES = ("model.index", "model.data-00000-of-00001", "pca.npz")


@dataclass(frozen=True)
class Archive:
    filename: str
    size: int
    sha256: str
    urls: Tuple[str, ...]


# Song et al.'s official TVSum v1.1 release.
TVSUM = Archive(
    "tvsum50_ver_1_1.tgz",
    671779858,
    "407d340bcd06fdc6d17374ebe6760b4a96816bcace228559c8283d9fb2520dea",
    ("https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz",),
)
# Authors' original TensorFlow checkpoint archive for local import: https://github.com/MKLab-ITI/visil/issues/24
VISIL = Archive(
    "visil-tensorflow-ckpt.zip",
    358889272,
    "d235e1ce56d39782a7faf81a0713262672aeb7564b831572acc0c7a9ee8da764",
    (),
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(BUFFER), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches_archive(path, archive):
    return (
        path.is_file()
        and path.stat().st_size == archive.size
        and sha256_file(path) == archive.sha256
    )


def download_range(url, partial, total):
    offset = partial.stat().st_size if partial.exists() else 0
    end = min(offset + RANGE_SIZE, total) - 1
    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={offset}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "TVSum-ViSiL-Lab2/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        if response.headers.get_content_type() in {"text/html", "application/json"}:
            raise OSError("Server returned a web page instead of the archive")
        if response.status == 206:
            range_header = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", range_header)
            if not match:
                raise OSError(f"Invalid Content-Range: {range_header!r}")
            start, last, size = map(int, match.groups())
            if start != offset or size != total or not start <= last <= end:
                raise OSError(f"Unexpected Content-Range: {range_header!r}")
            mode, remaining = "ab", last - start + 1
        elif response.status == 200:
            length = response.headers.get("Content-Length")
            if length is not None and length != str(total):
                raise OSError(f"Unexpected archive length: {length} bytes")
            mode, remaining = "wb", total
        else:
            raise OSError(f"Unexpected HTTP status: {response.status}")

        with partial.open(mode) as output:
            while remaining:
                chunk = response.read(min(BUFFER, remaining))
                if not chunk:
                    raise OSError(f"Transfer ended {remaining} bytes early")
                output.write(chunk)
                remaining -= len(chunk)


def download(archive, partial):
    if partial.exists() and partial.stat().st_size > archive.size:
        partial.unlink()
    last_error = None
    for url in archive.urls:
        consecutive_failures = 0
        while consecutive_failures < RETRIES:
            try:
                if not partial.exists() or partial.stat().st_size < archive.size:
                    download_range(url, partial, archive.size)
                received = partial.stat().st_size
                print(f"{archive.filename}: {received:,} / {archive.size:,} bytes", flush=True)
                if received == archive.size:
                    if matches_archive(partial, archive):
                        return
                    partial.unlink()
                    raise OSError("SHA-256 does not match the verified release")
                consecutive_failures = 0
            except (OSError, http.client.HTTPException) as error:
                consecutive_failures += 1
                last_error = error
                print(f"Attempt {consecutive_failures}/{RETRIES}: {url}: {error}", file=sys.stderr)
                if consecutive_failures < RETRIES:
                    time.sleep(2 ** (consecutive_failures - 1))
    raise OSError(f"Could not download {archive.filename}. Last error: {last_error}") from last_error


def fetch_archive(path, archive):
    partial = path.with_name(path.name + ".part")
    # The OS releases this lock when the handle closes, including on interruption.
    with path.with_name(path.name + ".lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise OSError(f"Another process is downloading {archive.filename}. Try again when it finishes.") from error
        if matches_archive(path, archive):
            return
        offset = partial.stat().st_size if partial.exists() else 0
        print(f"Downloading {archive.filename} from byte {offset:,}.", flush=True)
        download(archive, partial)
        partial.replace(path)


def ensure_archive(root, archive, supplied=None, offline=False):
    path = root / "resources" / "downloads" / archive.filename
    if supplied is None and matches_archive(path, archive):
        print(f"SHA-256 verified: {path.relative_to(root)}", flush=True)
        return path
    if supplied is not None and supplied.resolve() == path.resolve():
        if not matches_archive(path, archive):
            raise ValueError(f"Invalid size or SHA-256 for {path}")
        return path
    if supplied is None and (offline or not archive.urls):
        raise FileNotFoundError(f"Verified archive required at {path}. See README.md for manual setup.")

    path.parent.mkdir(parents=True, exist_ok=True)
    if supplied is None:
        try:
            fetch_archive(path, archive)
        except OSError as error:
            raise OSError(f"{error}. See the manual download steps in README.md.") from error
    else:
        with tempfile.TemporaryDirectory(prefix=".import-", dir=path.parent) as temporary:
            partial = Path(temporary) / archive.filename
            shutil.copyfile(supplied, partial)
            if not matches_archive(partial, archive):
                raise ValueError(
                    f"Invalid size or SHA-256 for {supplied}. Expected {archive.size:,} "
                    f"bytes and SHA-256 {archive.sha256}"
                )
            partial.replace(path)
    print(f"SHA-256 verified: {path.relative_to(root)}", flush=True)
    return path


def copy_member(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source, destination.open("wb") as output:
        shutil.copyfileobj(source, output, BUFFER)


def read_tvsum_info(directory):
    with (directory / TVSUM_INFO).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    identifiers = {row["video_id"] for row in rows}
    if len(rows) != 50 or len(identifiers) != 50 or not all(VIDEO_ID.fullmatch(i) for i in identifiers):
        raise ValueError("Expected 50 unique TVSum source IDs in the official metadata")
    return rows


def unpack_tvsum(archive, staging):
    video_zip = "ydata-tvsum50-video.zip"
    data_zip = "ydata-tvsum50-data.zip"
    prefix = "ydata-tvsum50-v1_1/"
    wanted = {
        prefix + video_zip: video_zip,
        prefix + data_zip: data_zip,
        prefix + "README": "SOURCE_README",
        "WebscopeReadMe.txt": "WebscopeReadMe.txt",
    }
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            name = member.name[2:] if member.name.startswith("./") else member.name
            if name in wanted and member.isfile():
                copy_member(bundle.extractfile(member), staging / wanted[name])

    with zipfile.ZipFile(staging / data_zip) as bundle:
        copy_member(bundle.open("data/" + TVSUM_INFO), staging / TVSUM_INFO)

    video_ids = {row["video_id"] for row in read_tvsum_info(staging)}
    with zipfile.ZipFile(staging / video_zip) as bundle:
        video_members = [member for member in bundle.namelist() if not member.endswith("/")]
        expected = {f"video/{video_id}.mp4" for video_id in video_ids}
        if set(video_members) != expected or len(video_members) != len(expected):
            raise ValueError("The TVSum video archive does not agree with the official source list")
        for name in sorted(expected):
            copy_member(bundle.open(name), staging / name)
    return sorted(expected) + [TVSUM_INFO, "SOURCE_README", "WebscopeReadMe.txt"]


def unpack_visil(archive, staging):
    names = [f"ckpt/resnet/{name}" for name in CHECKPOINT_FILES]
    with zipfile.ZipFile(archive) as bundle:
        for name in names:
            copy_member(bundle.open(name), staging / name)
    return names


def ensure_extracted(archive, expected, destination, unpack, required_files):
    inventory = destination / "checksums.json"
    try:
        cached = json.loads(inventory.read_text(encoding="utf-8"))
        names = set(required_files(destination))
        if (
            isinstance(cached, dict)
            and cached["archive_sha256"] == expected.sha256
            and isinstance(cached["files"], dict)
            and names == cached["files"].keys()
            and all(sha256_file(destination / name) == cached["files"][name] for name in names)
        ):
            print(f"Verified {len(names)} extracted files in {destination.name}", flush=True)
            return cached["files"]
    except (OSError, ValueError, KeyError, TypeError):
        pass

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        names = unpack(archive, staging)
        hashes = {name: sha256_file(staging / name) for name in names}
        for name in names:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging / name, target)
        (staging / "checksums.json").write_text(
            json.dumps({"archive_sha256": expected.sha256, "files": hashes}, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(staging / "checksums.json", inventory)
    print(f"Extracted and verified {len(names)} files in {destination.name}", flush=True)
    return hashes


def ensure_tvsum(root, supplied=None, offline=False):
    archive = ensure_archive(root, TVSUM, supplied, offline)
    destination = root / "resources" / "tvsum"

    def required_files(directory):
        return [
            f'video/{row["video_id"]}.mp4' for row in read_tvsum_info(directory)
        ] + [TVSUM_INFO, "SOURCE_README", "WebscopeReadMe.txt"]

    hashes = ensure_extracted(archive, TVSUM, destination, unpack_tvsum, required_files)
    return destination, hashes


def ensure_visil(root, supplied=None, offline=False):
    archive = ensure_archive(root, VISIL, supplied, offline)
    destination = root / "resources" / "visil"
    ensure_extracted(
        archive, VISIL, destination, unpack_visil,
        lambda directory: [f"ckpt/resnet/{name}" for name in CHECKPOINT_FILES],
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resource", choices=["tvsum", "visil", "all"], nargs="?", default="all")
    parser.add_argument("--tvsum-archive", type=Path)
    parser.add_argument("--visil-archive", type=Path)
    parser.add_argument("--offline", action="store_true", help="Use verified local archives")
    args = parser.parse_args()
    try:
        if args.resource in {"tvsum", "all"}:
            ensure_tvsum(ROOT, args.tvsum_archive, args.offline)
        if args.resource in {"visil", "all"}:
            ensure_visil(ROOT, args.visil_archive, args.offline)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

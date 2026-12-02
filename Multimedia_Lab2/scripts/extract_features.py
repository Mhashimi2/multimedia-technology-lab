"""Cache the verified ViSiL regional descriptors for the 40 prepared TVSum clips."""

import argparse
import csv
import hashlib
import json
import platform
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .resources import ROOT, VISIL, ensure_visil, sha256_file
from .verify_visil import COMMIT, check_pca, cpu_tensorflow, load_visil
from .video_io import MIN_SAMPLED_FRAMES, find_ffmpeg, sample_frames


FEATURE_DIR = ROOT / "data" / "features"
REPORT_PATH = ROOT / "results" / "step2" / "feature_verification.json"
STEP1_REPORT = ROOT / "results" / "step1" / "model_verification.json"
BATCH_SIZE = 4
REGION_SHAPE = (9, 3840)
TIMESTAMP_TOLERANCE = 1e-6
SCORE_TOLERANCE = 1e-6


def read_csv(filename):
    with (ROOT / "data" / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_metadata():
    clips = {}
    for filename, prefix, count in (("queries.csv", "Q", 10), ("candidates.csv", "C", 30)):
        rows = read_csv(filename)
        expected_ids = {f"{prefix}{i:02d}" for i in range(1, count + 1)}
        if len(rows) != count or {row["video_id"] for row in rows} != expected_ids:
            raise ValueError(f"{filename} does not contain the expected {count} unique clip IDs")
        clips.update((row["video_id"], row) for row in rows)

    frame_rows = defaultdict(list)
    for row in read_csv("sampled_frames.csv"):
        frame_rows[row["video_id"]].append(row)
    if frame_rows.keys() != clips.keys():
        raise ValueError("Clip IDs in sampled_frames.csv do not match the query and candidate lists")

    metadata = {}
    for video_id, clip in clips.items():
        rows = frame_rows[video_id]
        n = int(clip["sampled_frames_1fps"])
        indices = np.array([int(row["frame_index"]) for row in rows], dtype=np.int64)
        times = np.array([float(row["clip_time_s"]) for row in rows], dtype=np.float64)
        source_times = np.array([float(row["estimated_source_time_s"]) for row in rows])
        start, end = float(clip["start_s"]), float(clip["end_s"])
        fps = float(clip["native_fps"])
        if n < MIN_SAMPLED_FRAMES or not np.array_equal(indices, np.arange(n)):
            raise ValueError(f"{video_id}: incorrect sample count or frame index order")
        if (
            not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or fps <= 0
            or np.any(np.abs(times - indices) > 1.1 / fps)
            or not np.allclose(source_times, start + times, rtol=0, atol=TIMESTAMP_TOLERANCE)
            or np.any(source_times >= end)
        ):
            raise ValueError(f"{video_id}: invalid 1 FPS timestamps or source segment alignment")
        metadata[video_id] = {
            "video_id": video_id,
            "relative_path": clip["relative_path"],
            "source_video_id": clip["source_video_id"],
            "clip_sha256": clip["sha256"],
            "source_start_s": start,
            "source_end_s": end,
            "width": int(clip["width"]),
            "height": int(clip["height"]),
            "frame_indices": indices,
            "clip_times_s": times,
            "estimated_source_times_s": source_times,
            "rgb_sha256": np.array([row["rgb_sha256"] for row in rows]),
            "upstream_commit": COMMIT,
            "checkpoint_archive_sha256": VISIL.sha256,
        }
    return metadata


def load_saved_features(path, metadata):
    """Read a feature file and check its clip identity and frame order."""
    with np.load(path, allow_pickle=False) as saved:
        for name, expected in metadata.items():
            if not np.array_equal(saved[name], expected):
                raise ValueError(f"{path.name}: metadata mismatch for {name}")
        features = saved["features"]
    shape = (len(metadata["frame_indices"]),) + REGION_SHAPE
    if features.dtype != np.float32 or features.shape != shape or not np.isfinite(features).all():
        raise ValueError(f"{path.name}: expected finite float32 features of shape {shape}")
    return features


def extract_clip(model, ffmpeg, clip_path, metadata):
    sampled = sample_frames(ffmpeg, clip_path)
    expected_times = metadata["clip_times_s"]
    if (
        len(sampled.times) != len(expected_times)
        or not np.allclose(sampled.times, expected_times, rtol=0, atol=TIMESTAMP_TOLERANCE)
        or (sampled.width, sampled.height) != (metadata["width"], metadata["height"])
    ):
        raise ValueError(f"{metadata['video_id']}: decoded frames differ from the prepared metadata")
    hashes = [hashlib.sha256(sampled.frame_bytes(i)).hexdigest() for i in range(len(sampled.times))]
    if not np.array_equal(hashes, metadata["rgb_sha256"]):
        raise ValueError(f"{metadata['video_id']}: decoded RGB hashes differ from sampled_frames.csv")
    frames = np.frombuffer(sampled.rgb, dtype=np.uint8).reshape(
        len(sampled.times), sampled.height, sampled.width, 3
    )
    return model.extract_features(frames, batch_sz=BATCH_SIZE)


def prepare_feature_file(model, ffmpeg, metadata, verify_only):
    video_id = metadata["video_id"]
    clip_path = (ROOT / metadata["relative_path"]).resolve()
    clip_path.relative_to(ROOT)
    if sha256_file(clip_path) != metadata["clip_sha256"]:
        raise ValueError(f"{video_id}: MP4 does not match the prepared clip SHA-256")

    path = FEATURE_DIR / f"{video_id}.npz"
    if path.is_file() or verify_only:
        try:
            return path, load_saved_features(path, metadata), "reused"
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
            if verify_only:
                raise ValueError(f"{video_id}: cannot verify the feature file: {error}") from error
            print(f"{video_id}: rebuilding invalid cache: {error}", flush=True)

    features = extract_clip(model, ffmpeg, clip_path, metadata)
    with tempfile.TemporaryDirectory(prefix=f".{video_id}-", dir=FEATURE_DIR) as temporary:
        staged = Path(temporary) / path.name
        np.savez(staged, features=features, **metadata)
        if not np.array_equal(load_saved_features(staged, metadata), features):
            raise ValueError(f"{video_id}: saved features differ from the extracted array")
        staged.replace(path)
    return path, features, "extracted"


def verify_saved_pair(model, clips, baseline):
    query_id, candidate_id = "Q01", "C01"
    query, candidate = [
        load_saved_features(FEATURE_DIR / f"{video_id}.npz", clips[video_id])
        for video_id in (query_id, candidate_id)
    ]
    for video_id, array in ((query_id, query), (candidate_id, candidate)):
        expected = baseline["inputs"][video_id]
        if list(array.shape) != expected["region_shape"] or not np.array_equal(
            clips[video_id]["clip_times_s"], expected["sample_times_s"]
        ):
            raise ValueError(f"{video_id}: saved features describe different frames from the Step 1 pair")

    frame_map = model.calculate_f2f_matrix(query, candidate)
    temporal_map = model.calculate_visil_output(query, candidate)
    score = float(model.calculate_video_similarity(query, candidate))
    reference = baseline["query_to_candidate_similarity"]
    difference = abs(score - reference)
    if (
        list(frame_map.shape) != baseline["frame_chamfer_shape"]
        or list(temporal_map.shape) != baseline["temporal_cnn_shape"]
        or not np.isfinite(frame_map).all()
        or not np.isfinite(temporal_map).all()
        or not np.isclose(score, temporal_map.max(axis=1).mean(), rtol=0, atol=SCORE_TOLERANCE)
        or not np.isclose(score, reference, rtol=0, atol=SCORE_TOLERANCE)
    ):
        raise ValueError(f"{query_id} -> {candidate_id}: saved-feature score {score} disagrees with Step 1 {reference}")
    return {
        "query_id": query_id,
        "candidate_id": candidate_id,
        "frame_chamfer_shape": list(frame_map.shape),
        "temporal_cnn_shape": list(temporal_map.shape),
        "query_to_candidate_similarity": score,
        "step1_similarity": reference,
        "absolute_difference": difference,
        "absolute_tolerance": SCORE_TOLERANCE,
    }


def run(ffmpeg_path, verify_only):
    started = time.perf_counter()
    tf = cpu_tensorflow()
    clips = load_metadata()
    baseline = json.loads(STEP1_REPORT.read_text(encoding="utf-8"))
    checkpoint_root = ensure_visil(ROOT, offline=True)
    pca = check_pca(checkpoint_root / "ckpt" / "resnet" / "pca.npz", np)
    if (
        baseline["upstream_commit"] != COMMIT
        or baseline["checkpoint_archive_sha256"] != VISIL.sha256
        or baseline["pca"]["sha256"] != pca["sha256"]
    ):
        raise ValueError("The original model resources differ from the Step 1 verification")

    ffmpeg = None if verify_only else find_ffmpeg(ffmpeg_path)
    if not verify_only:
        FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    files = []
    with tf.Graph().as_default():
        model = load_visil(checkpoint_root, tf)
        try:
            feature_started = time.perf_counter()
            for i, (video_id, metadata) in enumerate(clips.items(), 1):
                path, features, action = prepare_feature_file(model, ffmpeg, metadata, verify_only)
                files.append({
                    "video_id": video_id,
                    "cache_path": path.relative_to(ROOT).as_posix(),
                    "source_video_id": metadata["source_video_id"],
                    "shape": list(features.shape),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "action": action,
                })
                print(f"[{i}/{len(clips)}] {video_id} {action} and verified {features.shape}", flush=True)
            feature_seconds = time.perf_counter() - feature_started
            pair = verify_saved_pair(model, clips, baseline)
        finally:
            model.sess.close()

    intervals = np.concatenate([np.diff(clip["clip_times_s"]) for clip in clips.values()])
    extracted = sum(row["action"] == "extracted" for row in files)
    frame_count = sum(row["shape"][0] for row in files)
    elapsed = round(time.perf_counter() - started, 3)
    print(f"Verified {len(files)} feature files and {frame_count} frames ({extracted} extracted)", flush=True)
    print(f"Q01 -> C01: {pair['query_to_candidate_similarity']:.9f}, "
          f"Step 1 difference {pair['absolute_difference']:.3g}", flush=True)
    print(f"Wall time {elapsed:.3f} s; clip processing and verification {feature_seconds:.3f} s", flush=True)
    if not verify_only:
        report = {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "device": "CPU",
            "dtype": "float32",
            "batch_size": BATCH_SIZE,
            "files_verified": len(files),
            "clips_extracted": extracted,
            "frames_verified": frame_count,
            "sample_interval_s": [round(float(intervals.min()), 6), round(float(intervals.max()), 6)],
            "cache_bytes": sum(row["bytes"] for row in files),
            "wall_seconds": elapsed,
            "clip_processing_and_verification_seconds": round(feature_seconds, 3),
            "pair_check": pair,
            "files": files,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=REPORT_PATH.parent) as temporary:
            staged = Path(temporary) / REPORT_PATH.name
            staged.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            staged.replace(REPORT_PATH)
        print(REPORT_PATH.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", help="Path to the FFmpeg executable used in Step 1")
    parser.add_argument("--verify-only", action="store_true",
                        help="Validate the existing feature files and Q01/C01 score")
    args = parser.parse_args()
    try:
        run(args.ffmpeg, args.verify_only)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

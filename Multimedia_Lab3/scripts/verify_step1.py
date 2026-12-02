"""Verify the TVSum source, its frame mapping and the DSNet Anchor-Free weights."""

import csv
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch
import yaml

from .prepare_resources import ASSETS, CHECKPOINT, FEATURES, INDEX, RESOURCES, VIDEO, VIDEO_ID


DSNET = Path(__file__).resolve().parent / "vendor" / "dsnet"
DSNET_COMMIT = "1804176e2e8b57846beb063667448982273fca89"
FOLD = 0
FEATURE_DIM = 1024
SAMPLE_STRIDE = 15
MODEL_CONFIG = dict(base_model="attention", num_feature=FEATURE_DIM, num_hidden=128, num_head=8)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_video(path):
    start = perf_counter()
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        require(cap.isOpened(), f"Cannot open {path} with OpenCV's FFmpeg backend")
        fps = cap.get(cv2.CAP_PROP_FPS)
        require(np.isfinite(fps) and fps > 0, "Invalid FPS in video metadata")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count_in_metadata = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        times = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            require(frame.shape[:2] == (height, width), f"Unexpected dimensions at frame {len(times)}")
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        require(len(times) == count_in_metadata > 0, "Decoded count and MP4 frame count differ")
    finally:
        cap.release()

    times = np.asarray(times)
    error = float(np.max(np.abs(times - np.arange(len(times)) / fps)))
    require(np.all(np.diff(times) > 0) and error <= 1e-4,
            "Decoded timestamps do not match the constant-rate frame grid")
    return {
        "path": VIDEO.name,
        "width": width,
        "height": height,
        "fps_ratio": str(Fraction(fps).limit_denominator(100_000)),
        "fps": fps,
        "metadata_frames": count_in_metadata,
        "decoded_frames": len(times),
        "duration_seconds": len(times) / fps,
        "first_frame_pts_seconds": float(times[0]),
        "last_frame_pts_seconds": float(times[-1]),
        "max_time_grid_error_seconds": error,
        "decode_seconds": round(perf_counter() - start, 3),
    }, times


def verify_features(times):
    with (RESOURCES / INDEX.name).open(encoding="utf-8-sig", newline="") as source:
        index = list(csv.DictReader(source, delimiter="\t"))
    source_ids = [row["video_id"] for row in index]
    require(len(source_ids) == len(set(source_ids)) == 50, "Expected 50 unique TVSum IDs")
    row_index = source_ids.index(VIDEO_ID)
    entry = index[row_index]
    group = f"video_{row_index + 1}"
    require(entry["url"] == f"https://www.youtube.com/watch?v={VIDEO_ID}", "TVSum video ID differs")

    with h5py.File(RESOURCES / FEATURES.name, "r") as dataset:
        require(set(dataset) == {f"video_{i}" for i in range(1, 51)}, "Unexpected TVSum HDF5 groups")
        count_matches = [key for key in dataset if int(dataset[key]["n_frames"][()]) == len(times)]
        require(count_matches == [group], "TVSum index and unique matching HDF5 frame count disagree")
        target = dataset[group]
        features = target["features"][:]
        steps = int(target["n_steps"][()])
        picks = target["picks"][:]
        segments = target["change_points"][:]
        lengths = target["n_frame_per_seg"][:]
        user_summary_shape = target["user_summary"].shape

    require(features.shape == (steps, FEATURE_DIM) and features.dtype == np.float32,
            "Features must be float32 with n_steps rows and 1,024 columns")
    require(np.isfinite(features).all(), "GoogLeNet features contain nonfinite values")
    require(picks.dtype.kind in "iu" and picks.shape == (steps,)
            and np.array_equal(picks, np.arange(0, len(times), SAMPLE_STRIDE)),
            "Feature rows do not map to every 15th decoded frame")
    require(segments.dtype.kind in "iu" and segments.shape == (len(lengths), 2) and len(lengths) > 0,
            "Invalid segment boundaries")
    require(lengths.dtype.kind in "iu" and lengths.ndim == 1 and (lengths > 0).all(),
            "Invalid frame counts per segment")
    require(segments[0, 0] == 0 and segments[-1, 1] == len(times) - 1
            and np.array_equal(segments[1:, 0], segments[:-1, 1] + 1),
            "Segments must cover all original frames in order, without gaps or overlaps")
    require(np.array_equal(lengths, segments[:, 1] - segments[:, 0] + 1)
            and lengths.sum() == len(times), "Segment lengths do not match inclusive boundaries")
    require(user_summary_shape == (20, len(times)), "Unexpected TVSum user-summary timeline")

    return {
        "hdf5_path": FEATURES.name,
        "tvsum_index_row": row_index + 1,
        "title": entry["title"],
        "source_url": entry["url"],
        "hdf5_group": group,
        "unique_hdf5_frame_count_match": True,
        "features_shape": list(features.shape),
        "features_dtype": str(features.dtype),
        "features_all_finite": True,
        "sample_stride_frames": SAMPLE_STRIDE,
        "first_picks": picks[:6].tolist(),
        "last_picks": picks[-6:].tolist(),
        "first_pick_pts_seconds": float(times[picks[0]]),
        "last_pick_pts_seconds": float(times[picks[-1]]),
        "last_pick_span_frames": len(times) - int(picks[-1]),
        "hdf5_frames": len(times),
        "segments": len(segments),
        "first_segment_inclusive": segments[0].tolist(),
        "last_segment_inclusive": segments[-1].tolist(),
        "segment_lengths_sum": int(lengths.sum()),
        "segment_length_range": [int(lengths.min()), int(lengths.max())],
        "user_summary_shape": list(user_summary_shape),
    }, features


def verify_split(group):
    with (DSNET / "splits" / "tvsum.yml").open(encoding="utf-8") as source:
        splits = yaml.safe_load(source)
    key = f"../datasets/{Path(FEATURES.name).name}/{group}"
    fold = splits[FOLD]
    require(key in fold["test_keys"] and key not in fold["train_keys"],
            f"{key} is not held out for evaluation in fold {FOLD}")
    return {
        "fold": FOLD,
        "key": key,
        "train_videos": len(fold["train_keys"]),
        "test_videos": len(fold["test_keys"]),
        "in_test_keys": True,
        "in_train_keys": False,
    }


def load_model():
    # The authors' unchanged modules use imports relative to their src directory.
    sys.path.insert(0, str(DSNET / "src"))
    from anchor_free.dsnet_af import DSNetAF

    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = torch.load(RESOURCES / CHECKPOINT.name, map_location="cpu", weights_only=True)
    require(all(torch.is_tensor(value) and torch.isfinite(value).all() for value in weights.values()),
            "Checkpoint contains invalid parameter tensors")
    model = DSNetAF(**MODEL_CONFIG).eval()
    model.load_state_dict(weights, strict=True)
    return model, len(weights)


def predict_model(model, sequence):
    with torch.inference_mode():
        return model(sequence), model.predict(sequence)


def verify_model(features):
    model, tensor_count = load_model()
    sequence = torch.from_numpy(features).unsqueeze(0)
    start = perf_counter()
    (importance, offsets, centerness), (official_scores, official_bounds) = predict_model(model, sequence)
    seconds = round(perf_counter() - start, 3)
    steps = len(features)
    require(importance.shape == centerness.shape == (steps,) and offsets.shape == (steps, 2),
            "Unexpected Anchor-Free output shapes")
    for name, values in (("importance", importance), ("centerness", centerness)):
        require(torch.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(),
                f"Invalid {name} probabilities")
    require(torch.isfinite(offsets).all() and (offsets > 0).all(), "Invalid left/right offsets")

    products = importance * centerness
    np.testing.assert_allclose(official_scores, (products / (products.max() + 1e-8)).numpy(), rtol=1e-6)
    centers = np.arange(steps)
    left, right = offsets.numpy().T
    np.testing.assert_allclose(official_bounds, np.column_stack((centers - left, centers + right + 1)))
    return {
        "source_commit": DSNET_COMMIT,
        "checkpoint": CHECKPOINT.name,
        "device": "cpu",
        "cpu_threads": torch.get_num_threads(),
        "configuration": MODEL_CONFIG,
        "load": "weights_only=True, strict=True",
        "state_dict_tensors": tensor_count,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape": list(sequence.shape),
        "importance_shape": list(importance.shape),
        "importance_range": [float(importance.min()), float(importance.max())],
        "centerness_shape": list(centerness.shape),
        "centerness_range": [float(centerness.min()), float(centerness.max())],
        "offsets_shape": list(offsets.shape),
        "offsets_range_sample_steps": [float(offsets.min()), float(offsets.max())],
        "score_shape": list(official_scores.shape),
        "score_range": [float(official_scores.min()), float(official_scores.max())],
        "proposal_bounds_shape": list(official_bounds.shape),
        "score_and_offset_formulas_match": True,
        "forward_and_predict_seconds": seconds,
    }


def main():
    start = perf_counter()
    require(sys.version_info[:2] == (3, 12), "Run this lab with Python 3.12")
    for asset in ASSETS:
        asset.verify(RESOURCES / asset.name)
    video, times = verify_video(RESOURCES / VIDEO.name)
    metadata, features = verify_features(times)
    split = verify_split(metadata["hdf5_group"])
    model = verify_model(features)
    max_frames = video["decoded_frames"] * 15 // 100
    print(json.dumps({
        "status": "passed",
        "video_id": VIDEO_ID,
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in
                     ("numpy", "h5py", "opencv-python-headless", "PyYAML", "torch")},
        "verified_resources": {asset.name: {"bytes": asset.size, "sha256": asset.sha256} for asset in ASSETS},
        "video": video,
        "features_and_mapping": metadata,
        "evaluation_split": split,
        "frame_budget": {"proportion": 0.15, "maximum_frames": max_frames,
                         "duration_at_source_fps_seconds": max_frames / video["fps"]},
        "forward_pass": model,
        "elapsed_seconds": round(perf_counter() - start, 3),
    }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Step 1 verification failed: {error}")

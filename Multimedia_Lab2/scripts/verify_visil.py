"""Verify the original TensorFlow ViSiL checkpoint with one real TVSum pair."""

import argparse
import csv
import json
import os
import platform
from collections import Counter
from pathlib import Path

from .resources import ROOT, VISIL, ensure_visil, sha256_file
from .video_io import find_ffmpeg, sample_frames


COMMIT = "0971e54fb8325fceb1bc9748ecbfe4c66e5dabd2"
PCA_SHAPES = {"mean": (3840,), "d": (3840,), "V": (3840, 3840)}


def cpu_tensorflow():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    if tf.__version__ != "1.15.0":
        raise ValueError("Use the pinned TensorFlow 1.15.0 environment in requirements.txt.")
    return tf


def load_visil(checkpoint_root, tf):
    from .visil_tf.model.visil import ViSiL

    class AuditedViSiL(ViSiL):
        def load_model(self, model_path):
            stored = dict(tf.train.list_variables(model_path))
            required = {
                variable.op.name: variable.shape.as_list()
                for variable in tf.global_variables()
                if not variable.op.name.startswith("PCA/")
            }
            missing = sorted(required.keys() - stored.keys())
            mismatch = sorted(
                name for name, shape in required.items() if name in stored and shape != stored[name]
            )
            if missing or mismatch:
                raise RuntimeError(f"Incomplete checkpoint. Missing {missing}. Shape mismatch {mismatch}.")
            self.restored_scopes = dict(Counter(name.split("/")[0] for name in required))
            if not {"resnet_v1_50", "attention_layer", "video_comparator"} <= self.restored_scopes.keys():
                raise RuntimeError("ResNet50, attention and the temporal comparator must all be restored.")
            return super().load_model(model_path)

    # The authors' PCA loader resolves ckpt/resnet/pca.npz from the working directory.
    previous_cwd = Path.cwd()
    try:
        os.chdir(checkpoint_root)
        return AuditedViSiL(
            str(checkpoint_root / "ckpt" / "resnet" / "model"),
            net="resnet", whitening=True, attention=True, video_comparator=True,
            similarity_function="chamfer",
        )
    finally:
        os.chdir(previous_cwd)


def check_pca(path, np):
    with np.load(path, allow_pickle=False) as parameters:
        for name, shape in PCA_SHAPES.items():
            value = parameters[name]
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid PCA tensor {name} in {path}")
        eigenvalues = parameters["d"]
        if not (eigenvalues > 0).all():
            raise ValueError(f"PCA whitening requires positive eigenvalues in {path}")
    return {
        "sha256": sha256_file(path),
        "dtype": "float32",
        "shapes": {key: list(shape) for key, shape in PCA_SHAPES.items()},
        "positive_eigenvalues": True,
    }


def smoke_input(list_name, video_id, ffmpeg, np):
    with (ROOT / "data" / list_name).open(encoding="utf-8", newline="") as file:
        row = next((row for row in csv.DictReader(file) if row["video_id"] == video_id), None)
    if row is None:
        raise ValueError(f"{video_id} is missing from data/{list_name}. Run prepare_dataset.py first.")
    path = ROOT / row["relative_path"]
    if sha256_file(path) != row["sha256"]:
        raise ValueError(f"{video_id} differs from data/{list_name}. Rebuild the clips.")
    sampled = sample_frames(ffmpeg, path)
    if len(sampled.times) != int(row["sampled_frames_1fps"]):
        raise ValueError(f"Sample count changed for {video_id}. Rebuild the clips.")
    frames = np.frombuffer(sampled.rgb, dtype=np.uint8).reshape(
        len(sampled.times), sampled.height, sampled.width, 3
    )
    return frames, sampled.times


def verify(checkpoint_root, ffmpeg):
    tf = cpu_tensorflow()
    import numpy as np

    pca = check_pca(checkpoint_root / "ckpt" / "resnet" / "pca.npz", np)
    inputs = {
        "Q01": smoke_input("queries.csv", "Q01", ffmpeg, np),
        "C01": smoke_input("candidates.csv", "C01", ffmpeg, np),
    }
    with tf.Graph().as_default():
        model = load_visil(checkpoint_root, tf)
        try:
            features = {}
            for video_id, (frames, times) in inputs.items():
                values = model.extract_features(frames, batch_sz=4)
                if values.shape != (len(times), 9, 3840) or not np.isfinite(values).all():
                    raise ValueError(f"Unexpected regional descriptors for {video_id}: {values.shape}")
                features[video_id] = values

            query, candidate = features["Q01"], features["C01"]
            frame_map = model.calculate_f2f_matrix(query, candidate)
            temporal_map = model.calculate_visil_output(query, candidate)
            score = float(model.calculate_video_similarity(query, candidate))
            if frame_map.shape != (len(query), len(candidate)) or not np.isfinite(frame_map).all():
                raise ValueError("Regional Chamfer produced an invalid frame similarity matrix")
            if temporal_map.shape != (len(query) // 4, len(candidate) // 4):
                raise ValueError("The temporal comparator produced an unexpected matrix size")
            if not np.isfinite(temporal_map).all() or not np.isclose(
                score, temporal_map.max(axis=1).mean(), atol=1e-6
            ):
                raise ValueError("The returned score disagrees with query-to-candidate Chamfer")
        finally:
            model.sess.close()

    report = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "device": "CPU",
        "upstream_commit": COMMIT,
        "checkpoint_archive_sha256": VISIL.sha256,
        "pca": pca,
        "restored_variables_by_scope": model.restored_scopes,
        "restored_variables_total": sum(model.restored_scopes.values()),
        "inputs": {
            video_id: {"sample_times_s": times, "region_shape": list(features[video_id].shape)}
            for video_id, (_, times) in inputs.items()
        },
        "frame_chamfer_shape": list(frame_map.shape),
        "temporal_cnn_shape": list(temporal_map.shape),
        "query_to_candidate_similarity": score,
    }
    output = ROOT / "results" / "step1" / "model_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Restored {report['restored_variables_total']} variables and loaded 3840-D PCA whitening.")
    print(f"Q01 -> C01: frame map {frame_map.shape}, temporal map {temporal_map.shape}, score {score:.6f}")
    print(output.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visil-archive", type=Path, help="Import the author-posted TensorFlow ZIP")
    parser.add_argument("--offline", action="store_true", help="Use a verified local archive")
    parser.add_argument("--ffmpeg", help="Path to an FFmpeg executable")
    args = parser.parse_args()
    try:
        checkpoint_root = ensure_visil(ROOT, args.visil_archive, args.offline)
        verify(checkpoint_root, find_ffmpeg(args.ffmpeg))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

"""Run DSNet Anchor-Free on the verified TVSum video and verify the exported summary."""

import argparse
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch

from .dsnet_postprocess import NMS_THRESHOLD, select_keyshots
from .prepare_resources import ASSETS, CHECKPOINT, FEATURES, RESOURCES, ROOT, VIDEO, VIDEO_ID
from .verify_step1 import DSNET_COMMIT, load_model, predict_model, require, verify_features, verify_split, verify_video


RESULTS = ROOT / "results" / "step2"
FRAME_BUDGET = 1589
OUTPUT_FILES = ("summary.mp4", "predictions.npz", "selected_segments.csv",
                "importance_timeline.png", "representative_frames.png", "metrics.json")


def run_ffmpeg(command):
    result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"FFmpeg exited {result.returncode}:\n{result.stderr[-3000:]}")
    return result.stderr


def export_summary(ffmpeg, source, destination, bounds, source_indices, rate):
    # FFmpeg numbers decoded frames in presentation order. Bounds from TVSum are inclusive.
    include = "+".join(f"between(n\\,{start}\\,{last})" for start, last in bounds)
    filters = f"select={include},showinfo=checksum=0,settb=1/{rate.numerator},setpts=N*{rate.denominator}"
    command = [ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-y",
               "-i", str(source), "-map", "0:v:0", "-an", "-vf", filters, "-fps_mode", "cfr",
               "-r", str(rate), "-c:v", "libx264", "-crf", "18", "-preset", "fast",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    log = run_ffmpeg(command)
    time_base = re.search(r"config in time_base:\s*(\d+/\d+)", log)
    frames = re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\b", log)
    require(time_base is not None and len(frames) == len(source_indices),
            "FFmpeg did not report a source timestamp for every selected frame")
    frames_per_tick = Fraction(time_base[1]) * rate
    for output_index, ((number, pts), source_index) in enumerate(zip(frames, source_indices, strict=True)):
        require(int(number) == output_index and int(pts) * frames_per_tick == int(source_index),
                f"FFmpeg selected the wrong source frame at output frame {output_index}")
    return command, time_base[1]


def read_frame(capture, index):
    require(capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)), f"Cannot seek to frame {index}")
    ok, frame = capture.read()
    require(ok and capture.get(cv2.CAP_PROP_POS_FRAMES) == int(index) + 1,
            f"Cannot decode requested frame {index}")
    return frame


def verify_export(ffmpeg, path, source, original, source_indices):
    exported, _ = verify_video(path)
    exported["path"] = path.name
    for field in ("width", "height", "fps_ratio"):
        require(exported[field] == original[field], f"Export changed the source {field}")
    count = exported["decoded_frames"]
    require(count == len(source_indices) <= FRAME_BUDGET, "Exported count or frame budget failed")

    log = run_ffmpeg([ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
                      "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"])
    streams = re.findall(r"^\s*Stream #0:\d+[^\n]*", log.partition("Stream mapping:")[0], re.MULTILINE)
    streams = [line.strip() for line in streams]
    require(len(streams) == 1 and "Video: h264" in streams[0], "Expected one H.264 stream without audio")

    # Use the midpoint of each of nine equal parts of the actual export for the contact sheet.
    sample_count = min(9, count)
    sample_indices = (2 * np.arange(sample_count) + 1) * count // (2 * sample_count)
    source_cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    export_cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    thumbnails = []
    try:
        require(source_cap.isOpened() and export_cap.isOpened(), "Cannot open videos for visual comparison")
        for index in sample_indices:
            source_index = int(source_indices[index])
            frame = read_frame(export_cap, index)
            expected = read_frame(source_cap, source_index)
            error = cv2.norm(frame, expected, cv2.NORM_L1) / frame.size
            require(error < 8.0, f"Export frame {index} differs from its mapped source frame {source_index}")
            thumbnails.append((frame, int(index), source_index, error))
    finally:
        source_cap.release()
        export_cap.release()

    exported["streams"] = streams
    exported["audio_streams"] = 0
    exported["bytes"] = path.stat().st_size
    return exported, thumbnails


def write_segments(path, selected, change_points, means, values, fps):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("segment_index", "source_start_frame", "source_end_frame_exclusive",
                         "source_start_seconds", "source_end_seconds_exclusive", "length_frames",
                         "mean_frame_score", "knapsack_value", "summary_start_frame",
                         "summary_end_frame_exclusive", "summary_start_seconds", "summary_end_seconds_exclusive"))
        summary_start = 0
        for index in selected:
            start, last = map(int, change_points[index])
            stop = last + 1
            summary_stop = summary_start + stop - start
            writer.writerow((int(index), start, stop, f"{start / fps:.9f}", f"{stop / fps:.9f}",
                             stop - start, f"{means[index]:.9f}", int(values[index]),
                             summary_start, summary_stop, f"{summary_start / fps:.9f}",
                             f"{summary_stop / fps:.9f}"))
            summary_start = summary_stop


def clock_label(seconds):
    minutes, remainder = divmod(round(seconds * 10), 600)
    seconds, tenths = divmod(remainder, 10)
    return f"{minutes:02d}:{seconds:02d}.{tenths}"


def write_figures(directory, picks, sample_scores, frame_count, bounds, fps, thumbnails, plot_packages):
    if plot_packages:
        require(plot_packages.is_dir(), f"Matplotlib package directory does not exist: {plot_packages}")
        sys.path.append(str(plot_packages.resolve()))
    # Keep the font cache inside the staging directory and use a noninteractive renderer.
    os.environ["MPLCONFIGDIR"] = str(directory / "matplotlib-cache")
    try:
        import matplotlib
    except ImportError as error:
        raise RuntimeError("Matplotlib is required for figures. Install the packages in requirements.txt.") from error
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    figure, axis = plt.subplots(figsize=(11, 3.9), layout="constrained")
    axis.stairs(sample_scores, np.r_[picks, frame_count] / fps, baseline=None,
                color="#183f68", linewidth=1.35, label="Reconstructed DSNet score")
    for index, (start, last) in enumerate(bounds):
        axis.axvspan(start / fps, (last + 1) / fps, color="#078477", alpha=0.25, linewidth=0,
                     label="Selected segment" if index == 0 else None)
    axis.set(xlim=(0, frame_count / fps), ylim=(0, 1.05), xlabel="Source time (mm:ss)",
             ylabel="Importance score")
    axis.xaxis.set_major_locator(MultipleLocator(60))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda seconds, _: f"{int(seconds // 60):02d}:00"))
    axis.yaxis.set_major_locator(MultipleLocator(0.25))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#deE4eb", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.set_title("DSNet frame importance over the source video", loc="left", fontweight="bold")
    figure.legend(loc="outside upper right", frameon=False, ncols=2, fontsize=9)
    figure.savefig(directory / "importance_timeline.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    figure.suptitle("Representative frames from the exported summary", x=0.018, ha="left", fontweight="bold")
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, (frame, index, source_index, _) in zip(axes.flat, thumbnails):
        axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axis.set_title(f"Source {clock_label(source_index / fps)}  |  Summary {clock_label(index / fps)}",
                       fontsize=9.5, loc="left")
    figure.savefig(directory / "representative_frames.png", dpi=160)
    plt.close(figure)
    return matplotlib.__version__


def generate(ffmpeg, plot_packages):
    start = perf_counter()
    for asset in ASSETS:
        asset.verify(RESOURCES / asset.name)
    source = RESOURCES / VIDEO.name
    video, times = verify_video(source)
    metadata, features = verify_features(times)
    split = verify_split(metadata["hdf5_group"])
    with h5py.File(RESOURCES / FEATURES.name, "r") as dataset:
        group = dataset[metadata["hdf5_group"]]
        picks = group["picks"][:]
        change_points = group["change_points"][:]
        lengths = group["n_frame_per_seg"][:]
        user_summaries = group["user_summary"][:].astype(bool)
    frame_count = video["decoded_frames"]
    require(frame_count * 15 // 100 == FRAME_BUDGET, "Frame budget differs from the verified TVSum input")
    fps = video["fps"]
    rate = Fraction(video["fps_ratio"])
    checked = perf_counter()
    print(f"Verified {VIDEO_ID}: {frame_count:,} frames, {len(picks)} feature rows, TVSum fold {split['fold']}.", flush=True)

    model, tensors = load_model()
    sequence = torch.from_numpy(features).unsqueeze(0)
    loaded = perf_counter()
    (importance, offsets, centerness), (confidence, candidate_bounds) = predict_model(model, sequence)
    inferred = perf_counter()

    selection = select_keyshots(confidence, candidate_bounds, picks, change_points, lengths,
                                frame_count, FRAME_BUDGET)
    selected = selection["selected_segment_indices"]
    mask = selection["frame_selection_mask"]
    source_indices = np.flatnonzero(mask)
    selected_count = len(source_indices)
    require(len(selected) > 0 and np.all(np.diff(selected) > 0), "Segments are empty or out of order")
    require(selected_count == lengths[selected].sum() and selected_count <= FRAME_BUDGET,
            "Selected segments and frame mask disagree or exceed the budget")
    overlap = np.count_nonzero(user_summaries & mask, axis=1)
    annotator_f1 = 2 * overlap / (selected_count + np.count_nonzero(user_summaries, axis=1))
    selected_bounds = change_points[selected]
    scored = perf_counter()
    print(f"NMS kept {len(selection['nms_bounds'])} of {len(picks)} proposals. "
          f"Knapsack selected {len(selected)} segments and {selected_count:,} frames.", flush=True)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS.parent, prefix=".step2-") as staging:
        directory = Path(staging)
        summary_path = directory / "summary.mp4"
        ffmpeg_command, source_time_base = export_summary(ffmpeg, source, summary_path, selected_bounds,
                                                         source_indices, rate)
        encoded = perf_counter()
        exported, thumbnails = verify_export(ffmpeg, summary_path, source, video, source_indices)
        verified = perf_counter()
        print(f"Verified {exported['decoded_frames']:,} exported frames at {rate} fps and zero audio streams.", flush=True)

        np.savez_compressed(directory / "predictions.npz",
                            importance=importance.numpy(), centerness=centerness.numpy(), offsets=offsets.numpy(),
                            confidence=confidence, candidate_bounds=candidate_bounds, picks=picks,
                            change_points=change_points, n_frame_per_seg=lengths, source_indices=source_indices,
                            annotator_f1=annotator_f1, **selection)
        write_segments(directory / "selected_segments.csv", selected, change_points,
                       selection["segment_mean_scores"], selection["segment_knapsack_values"], fps)
        plot_start = perf_counter()
        plot_version = write_figures(directory, picks, selection["sample_scores"], frame_count,
                                     selected_bounds, fps, thumbnails, plot_packages)
        finished = perf_counter()
        metrics = {
            "status": "passed",
            "video_id": VIDEO_ID,
            "source": video,
            "summary": exported,
            "model": {"commit": DSNET_COMMIT, "checkpoint": CHECKPOINT.name, "tensors": tensors,
                      "hdf5_group": metadata["hdf5_group"], "fold": split["fold"], "device": "cpu",
                      "torch": torch.__version__, "feature_shape": list(features.shape)},
            "selection": {"nms_threshold": NMS_THRESHOLD, "raw_proposals": len(candidate_bounds),
                          "proposals_after_nms": len(selection["nms_bounds"]), "total_segments": len(lengths),
                          "selected_segments": len(selected), "selected_frames": selected_count,
                          "budget_frames": FRAME_BUDGET, "used_percentage": selected_count * 100 / frame_count,
                          "knapsack_value": int(selection["segment_knapsack_values"][selected].sum())},
            "tvsum_evaluation": {"annotators": len(annotator_f1), "mean_f1": float(annotator_f1.mean()),
                                 "min_f1": float(annotator_f1.min()), "max_f1": float(annotator_f1.max())},
            "checks": {"exports_match_selection": True, "chronological_order": True,
                       "source_timestamps_matched": selected_count, "source_time_base": source_time_base,
                       "dimensions_and_rate_match": True, "no_audio": True, "within_budget": True,
                       "representative_frames_compared": len(thumbnails),
                       "maximum_preview_pixel_mean_absolute_error": max(item[3] for item in thumbnails)},
            "representative_frames": [
                {"source_frame": source_index, "summary_frame": index, "source_seconds": source_index / fps,
                 "summary_seconds": index / fps, "pixel_mean_absolute_error": error}
                for _, index, source_index, error in thumbnails
            ],
            "input_sha256": {asset.name: asset.sha256 for asset in ASSETS},
            "ffmpeg_export_command": ffmpeg_command,
            "matplotlib_version": plot_version,
            "elapsed_seconds": {"input_validation": round(checked - start, 3),
                                "model_loading": round(loaded - checked, 3), "inference": round(inferred - loaded, 3),
                                "postprocessing_and_f1": round(scored - inferred, 3),
                                "encoding": round(encoded - scored, 3), "export_verification": round(verified - encoded, 3),
                                "figures": round(finished - plot_start, 3), "total": round(finished - start, 3)},
        }
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        RESULTS.mkdir(exist_ok=True)
        for name in OUTPUT_FILES:
            (directory / name).replace(RESULTS / name)

    print(f"Summary retained {metrics['selection']['used_percentage']:.4f}% of source frames. "
          f"Mean TVSum F1 {annotator_f1.mean():.4f}. Processed in {metrics['elapsed_seconds']['total']:.3f} s.", flush=True)
    print(f"Saved results in {RESULTS}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", help="FFmpeg executable with libx264 (default: bundled FFmpeg)")
    parser.add_argument("--plot-site-packages", type=Path, help="existing Python 3.12 Matplotlib packages")
    parser.add_argument("--player", help="open the MP4 with this player instead of the default app")
    parser.add_argument("--no-open", action="store_true", help="skip opening the video after verification")
    args = parser.parse_args()
    player = shutil.which(args.player) if args.player and not args.no_open else None
    if args.player and not args.no_open and not player:
        parser.error(f"Video player was not found: {args.player}")

    try:
        if args.ffmpeg:
            ffmpeg = shutil.which(args.ffmpeg)
            if not ffmpeg:
                parser.error(f"FFmpeg was not found: {args.ffmpeg}")
        else:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        generate(ffmpeg, args.plot_site_packages)
        if not args.no_open:
            summary = RESULTS / "summary.mp4"
            if player:
                subprocess.Popen([player, str(summary)], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif os.name == "nt":
                os.startfile(str(summary))
            else:
                subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(summary)], check=True)
            handler = Path(player).name if player else "the default video app"
            print(f"Sent {summary.name} to {handler} for playback.", flush=True)
    except (AssertionError, ImportError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Video summarization failed: {error}\n")


if __name__ == "__main__":
    main()

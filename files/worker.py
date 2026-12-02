"""Adapt the verified labs for web jobs without writing into a lab directory."""

from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
MODULES = {"image": 1, "video": 2, "summary": 3}


class InputError(Exception):
    """An issue that can be shown directly to the user."""


def status(message):
    print("WEB_STATUS " + message, flush=True)


def image_retrieval(source, output, _ffmpeg):
    from PIL import Image
    import torch
    from scripts.retrieve_images import search_image
    from scripts.download_resources import PROJECT_DIR

    status("Checking the image.")
    try:
        with Image.open(source) as uploaded:
            if uploaded.format not in {"PNG", "JPEG"}:
                raise InputError("Choose a JPEG or PNG image.")
            if uploaded.width * uploaded.height > 60_000_000:
                raise InputError("Choose an image with at most 60 megapixels.")
            uploaded.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InputError("This image could not be decoded. Choose a valid JPEG or PNG.") from error

    status("Running VGG16-GeM and ranking the gallery.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        query, hits, excluded = search_image(source)
    except ValueError as error:
        if str(error).startswith("Cannot decode image"):
            raise InputError("This image could not be decoded. Choose a valid JPEG or PNG.") from error
        if str(error).startswith("VGG16 needs"):
            raise InputError(str(error)) from error
        raise

    status("Preparing the five gallery images.")
    query.thumbnail((720, 720), Image.Resampling.LANCZOS)
    query.save(output / "query.png")
    rows = []
    for rank, hit in enumerate(hits, 1):
        asset = f"rank-{rank}.png"
        shutil.copyfile(PROJECT_DIR / hit.image.relative_path, output / asset)
        rows.append({"rank": rank, "id": hit.image.image_id, "score": hit.score, "asset": asset})
    return {"query": "query.png", "hits": rows, "excluded": excluded}


def check_video_input(ffmpeg, source):
    from scripts.video_io import inspect_video

    with source.open("rb") as stream:
        header = stream.read(12)
    is_webm = header[:4] == b"\x1a\x45\xdf\xa3"
    is_quicktime = header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
    if not is_webm and not is_quicktime:
        raise InputError("This file could not be decoded as an MP4, MOV, M4V, or WebM video.")
    try:
        video = inspect_video(ffmpeg, source)
    except (ValueError, RuntimeError) as error:
        raise InputError("This video could not be decoded. Choose a valid MP4, MOV, M4V, or WebM.") from error
    decoded_bytes = (math.ceil(video.duration) + 1) * video.width * video.height * 3
    if video.duration > 90.1 or decoded_bytes > 256 * 1024 * 1024:
        raise InputError("Choose a clip up to 90 seconds. Use a lower resolution if the clip is large.")
    return video


def video_preview(ffmpeg, source, output, codec):
    from scripts.video_io import run_ffmpeg

    suffix = source.suffix.lower()
    if (suffix == ".mp4" and codec == "h264") or (suffix == ".webm" and codec in {"vp8", "vp9"}):
        name = f"query{suffix}"
        shutil.copyfile(source, output / name)
        return name
    name = "query.mp4"
    run_ffmpeg(ffmpeg, [
        "-threads", "2", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac", "-movflags", "+faststart",
        str(output / name),
    ])
    return name


def video_retrieval(source, output, ffmpeg_path):
    if sys.version_info[:3] != (3, 7, 9):
        raise InputError("ViSiL requires Python 3.7.9 and TensorFlow 1.15.0. Check the Lab 2 setup in README.md.")

    import numpy as np
    from scripts.extract_features import BATCH_SIZE, REGION_SHAPE, load_metadata
    from scripts.resources import CHECKPOINT_FILES, ROOT as LAB_ROOT, VISIL, sha256_file
    from scripts.retrieve_videos import (
        FEATURE_REPORT, TOP_K, compare_pair, decode_query, identical_clips, rank_candidates, read_feature_cache,
    )
    from scripts.verify_visil import cpu_tensorflow, load_visil
    from scripts.video_io import find_ffmpeg

    status("Checking and sampling the query video.")
    ffmpeg = find_ffmpeg(ffmpeg_path)
    video = check_video_input(ffmpeg, source)
    try:
        sampled = decode_query(ffmpeg, source)
    except ValueError as error:
        raise InputError("ViSiL needs at least four readable frames sampled at about one frame per second.") from error

    status("Verifying the ViSiL checkpoint and gallery features.")
    checkpoint = LAB_ROOT / "resources" / "visil"
    inventory = json.loads((checkpoint / "checksums.json").read_text(encoding="utf-8"))
    members = {f"ckpt/resnet/{name}" for name in CHECKPOINT_FILES}
    if (inventory["archive_sha256"] != VISIL.sha256 or set(inventory["files"]) != members
            or any(sha256_file(checkpoint / name) != inventory["files"][name] for name in members)):
        raise RuntimeError("The extracted ViSiL checkpoint differs from the verified lab files.")

    clips = load_metadata()
    identical = identical_clips(clips, sha256_file(source), sampled)
    excluded = [video_id for video_id in identical if video_id.startswith("C")]
    candidates = [video_id for video_id in clips if video_id.startswith("C") and video_id not in excluded]
    report = json.loads(FEATURE_REPORT.read_text(encoding="utf-8"))
    features = read_feature_cache(clips, candidates + identical[:1], report)

    status("Loading the pretrained ViSiL model.")
    tf = cpu_tensorflow()
    with tf.Graph().as_default():
        model = load_visil(checkpoint, tf)
        try:
            if identical:
                query = features[identical[0]]
            else:
                status("Extracting regional features from the query.")
                frames = np.frombuffer(sampled.rgb, dtype=np.uint8).reshape(
                    len(sampled.times), sampled.height, sampled.width, 3
                )
                query = model.extract_features(frames, batch_sz=BATCH_SIZE)
                if (query.shape != (len(sampled.times),) + REGION_SHAPE
                        or query.dtype != np.float32 or not np.isfinite(query).all()):
                    raise RuntimeError("ViSiL did not return valid regional descriptors.")
            status(f"Scoring {len(candidates)} candidate videos.")
            results = {video_id: compare_pair(model, query, features[video_id]) for video_id in candidates}
        finally:
            model.sess.close()

    status("Preparing playback and frame similarity maps.")
    ranking = rank_candidates(results)[:TOP_K]
    hits = []
    for rank, video_id in enumerate(ranking, 1):
        clip = clips[video_id]
        path = LAB_ROOT / clip["relative_path"]
        if sha256_file(path) != clip["clip_sha256"]:
            raise RuntimeError(f"{video_id} does not match its verified features.")
        asset = f"rank-{rank}.mp4"
        shutil.copyfile(path, output / asset)
        hits.append({
            "rank": rank, "id": video_id, "score": results[video_id].score, "asset": asset,
            "frame_map": results[video_id].frames.tolist(), "times": clip["clip_times_s"].tolist(),
        })
    return {
        "query": video_preview(ffmpeg, source, output, video.codec),
        "query_times": sampled.times,
        "hits": hits,
        "candidates": len(candidates),
        "excluded": excluded,
    }


def video_summary(source, output, ffmpeg_path):
    import cv2
    import h5py
    import numpy as np
    import torch
    from scripts.dsnet_postprocess import select_keyshots
    from scripts.prepare_resources import CHECKPOINT, FEATURES, INDEX, RESOURCES, VIDEO, VIDEO_ID
    from scripts.summarize_video import export_summary, verify_export
    from scripts.verify_step1 import load_model, predict_model, verify_features, verify_split, verify_video

    status("Checking that the source matches the TVSum features.")
    try:
        VIDEO.verify(source)
    except ValueError as error:
        raise InputError(f"Matching features are only available for the original {VIDEO.name.split('/')[-1]}. "
                         "Choose the sample or upload an unmodified copy.") from error

    for asset in (INDEX, FEATURES, CHECKPOINT):
        asset.verify(RESOURCES / asset.name)
    original, times = verify_video(source)
    metadata, features = verify_features(times)
    group = metadata["hdf5_group"]
    split = verify_split(group)
    with h5py.File(RESOURCES / FEATURES.name, "r") as dataset:
        picks = dataset[group]["picks"][:]
        bounds = dataset[group]["change_points"][:]
        lengths = dataset[group]["n_frame_per_seg"][:]

    status("Running DSNet Anchor-Free on the matched features.")
    model, _ = load_model()
    _, (confidence, proposals) = predict_model(model, torch.from_numpy(features).unsqueeze(0))
    frame_count = original["decoded_frames"]
    budget = frame_count * 15 // 100
    selection = select_keyshots(confidence, proposals, picks, bounds, lengths, frame_count, budget)
    selected = selection["selected_segment_indices"]
    indices = np.flatnonzero(selection["frame_selection_mask"])
    if not len(selected) or not 0 < len(indices) == lengths[selected].sum() <= budget:
        raise RuntimeError("The selected frames do not satisfy the 15% budget.")

    if ffmpeg_path is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg_path = get_ffmpeg_exe()
    summary = output / "summary.mp4"
    fps = original["fps"]
    status("Encoding the selected segments within the 15% frame budget.")
    export_summary(ffmpeg_path, source, summary, bounds[selected], indices, Fraction(original["fps_ratio"]))
    status("Verifying the export and extracting representative frames.")
    exported, thumbnails = verify_export(ffmpeg_path, summary, source, original, indices)

    frames = []
    for number, (frame, summary_index, source_index, _) in enumerate(thumbnails, 1):
        name = f"frame-{number}.jpg"
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("Could not encode a representative frame.")
        (output / name).write_bytes(encoded.tobytes())
        frames.append({"asset": name, "source_seconds": source_index / fps,
                       "summary_seconds": summary_index / fps})

    segments = []
    offset = 0
    for index in selected:
        start, last = map(int, bounds[index])
        end = last + 1
        length = end - start
        segments.append({
            "id": int(index) + 1, "source_start": start / fps, "source_end": end / fps,
            "summary_start": offset / fps, "summary_end": (offset + length) / fps,
            "frames": length, "score": float(selection["segment_mean_scores"][index]),
        })
        offset += length

    if source.parent == output:
        source_asset = source.name
    else:
        source_asset = "source.mp4"
        shutil.copyfile(source, output / source_asset)
    return {
        "id": VIDEO_ID, "original": source_asset, "summary": summary.name, "frames": frames, "segments": segments,
        "original_seconds": original["duration_seconds"], "summary_seconds": exported["duration_seconds"],
        "original_frames": frame_count, "summary_frames": exported["decoded_frames"], "budget": budget,
        "times": (picks / fps).tolist(), "scores": selection["sample_scores"].tolist(),
        "feature_rows": len(picks), "fold": split["fold"],
    }


def main():
    module, source, output, *options = sys.argv[1:]
    sys.path.insert(0, str(ROOT / f"Multimedia_Lab{MODULES[module]}"))
    source, output = Path(source), Path(output)
    adapter = {"image": image_retrieval, "video": video_retrieval, "summary": video_summary}[module]
    try:
        result = adapter(source, output, options[0] if options else None)
        (output / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    except InputError as error:
        print(f"WEB_ERROR {error}", flush=True)
        raise SystemExit(2)
    except (ImportError, FileNotFoundError):
        print(f"WEB_ERROR Lab {MODULES[module]} is missing a dependency or resource. See README.md.", flush=True)
        raise


if __name__ == "__main__":
    main()

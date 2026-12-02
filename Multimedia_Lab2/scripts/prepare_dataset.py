"""Rebuild the Lab 2 TVSum clips, source inventory and retrieval annotations."""

import argparse
import csv
import hashlib
import io
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .resources import ROOT, ensure_tvsum, read_tvsum_info, sha256_file
from .segments import SEGMENTS_CSV
from .video_io import encode_clip, find_ffmpeg, inspect_video, sample_frames


QUERY_SECONDS = 10
CANDIDATE_SECONDS = 12
CLIP_FIELDS = [
    "video_id", "relative_path", "source_video_id", "source_relative_path", "category",
    "start_s", "end_s", "segment_duration_s", "decoded_duration_s", "width", "height",
    "native_fps", "decoded_frames", "sampled_frames_1fps", "sha256", "clip_type",
    "transform", "visual_content",
]
FRAME_FIELDS = ["video_id", "frame_index", "clip_time_s", "estimated_source_time_s", "rgb_sha256"]
PAIR_FIELDS = [
    "query_id", "candidate_id", "query_source_video_id", "candidate_source_video_id",
    "source_overlap_s", "relevant", "relationship", "visual_evidence",
]


@dataclass(frozen=True)
class Clip:
    video_id: str
    source_id: str
    start: int
    duration: int
    kind: str
    content: str

    @property
    def end(self):
        return self.start + self.duration

    @property
    def relative_path(self):
        folder = "queries" if self.kind == "query" else "candidates"
        return f"data/clips/{folder}/{self.video_id}.mp4"


def read_selection():
    selection = list(csv.DictReader(io.StringIO(SEGMENTS_CSV)))
    if len(selection) != 10:
        raise ValueError("Expected 10 reviewed TVSum segment definitions")
    snapshots = []
    for i, row in enumerate(selection, 1):
        source = row["source_video_id"]
        clips = (
            Clip(f"Q{i:02}", source, int(row["query_start_s"]), QUERY_SECONDS, "query",
                 row["query_content"]),
            Clip(f"C{i:02}", source, int(row["match_start_s"]), CANDIDATE_SECONDS, "matching",
                 row["match_content"]),
            Clip(f"C{i+10:02}", source, int(row["same_source_start_s"]), CANDIDATE_SECONDS,
                 "same_source_nonoverlap", row["same_source_content"]),
            Clip(f"C{i+20:02}", row["unrelated_source_video_id"], int(row["unrelated_start_s"]),
                 CANDIDATE_SECONDS, "unrelated", row["unrelated_content"]),
        )
        if row["query_id"] != clips[0].video_id or not all(clip.content.strip() for clip in clips):
            raise ValueError(f"Invalid clip identifiers or content notes in selection row {i}")
        snapshots.append((clips, row["match_evidence"]))
    return snapshots


def make_relevance(groups, candidates):
    matched_sources = {clips[0].source_id for clips, _ in groups}
    unrelated_sources = {clips[3].source_id for clips, _ in groups}
    if len(matched_sources) != 10 or len(unrelated_sources) != 10 or matched_sources & unrelated_sources:
        raise ValueError("Use ten query sources and ten separate unrelated sources")

    rows = []
    for (query, matching, different_time, _), evidence in groups:
        if query.start == matching.start or different_time.source_id != query.source_id:
            raise ValueError(f"{query.video_id}: invalid matching or same-source segment")
        for candidate in candidates:
            shared_source = query.source_id == candidate.source_id
            overlap = (
                max(0, min(query.end, candidate.end) - max(query.start, candidate.start))
                if shared_source else 0
            )
            relation = "different_source"
            note = f"Query shows {query.content}. Candidate shows {candidate.content}."
            if candidate == matching:
                if overlap < 6 or overlap >= query.duration or not evidence.strip():
                    raise ValueError(f"{query.video_id}: matching clip needs a shifted visual overlap")
                relation, note = "visual_match", evidence
            elif shared_source:
                if candidate != different_time or overlap:
                    raise ValueError(f"{query.video_id}: the same-source negative overlaps the query")
                relation = "same_source_nonoverlap"
            rows.append({
                "query_id": query.video_id,
                "candidate_id": candidate.video_id,
                "query_source_video_id": query.source_id,
                "candidate_source_video_id": candidate.source_id,
                "source_overlap_s": overlap,
                "relevant": int(relation == "visual_match"),
                "relationship": relation,
                "visual_evidence": note,
            })
    return rows


def scan_sources(ffmpeg, directory, hashes):
    def scan(row):
        identifier = row["video_id"]
        name = f"video/{identifier}.mp4"
        source = directory / name
        observed = inspect_video(ffmpeg, source)
        return {
            "source_video_id": identifier,
            "relative_path": source.relative_to(ROOT).as_posix(),
            "category": row["category"],
            "title": row["title"],
            "official_duration": row["length"],
            "decoded_duration_s": f"{observed.duration:.6f}",
            "width": observed.width,
            "height": observed.height,
            "native_fps": observed.fps,
            "decoded_frames": observed.frames,
            "codec": observed.codec,
            "readable": 1,
            "sha256": hashes[name],
            "source_url": row["url"],
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(scan, read_tvsum_info(directory)))
    return sorted(sources, key=lambda row: row["source_video_id"])


def cut_and_verify(ffmpeg, clip, source, staging):
    if clip.start < 0 or clip.end > float(source["decoded_duration_s"]):
        raise ValueError(f"{clip.video_id}: segment is outside {clip.source_id}")
    output = staging / clip.relative_path
    encode_clip(ffmpeg, ROOT / source["relative_path"], output, clip.start, clip.duration,
                crop=clip.kind == "matching")
    video = inspect_video(ffmpeg, output)
    sampled = sample_frames(ffmpeg, output)
    if video.codec != "h264" or abs(video.duration - clip.duration) > 0.1:
        raise ValueError(f"{clip.video_id}: expected a playable {clip.duration}s H.264 clip")
    tolerance = 1.1 / video.fps
    if len(sampled.times) != clip.duration or any(
        abs(timestamp - index) > tolerance for index, timestamp in enumerate(sampled.times)
    ):
        raise ValueError(f"{clip.video_id}: invalid 1 FPS sample times {sampled.times}")
    clip_row = {
        "video_id": clip.video_id,
        "relative_path": clip.relative_path,
        "source_video_id": clip.source_id,
        "source_relative_path": source["relative_path"],
        "category": source["category"],
        "start_s": clip.start,
        "end_s": clip.end,
        "segment_duration_s": clip.duration,
        "decoded_duration_s": f"{video.duration:.6f}",
        "width": video.width,
        "height": video.height,
        "native_fps": video.fps,
        "decoded_frames": video.frames,
        "sampled_frames_1fps": len(sampled.times),
        "sha256": sha256_file(output),
        "clip_type": clip.kind,
        "transform": "center_crop_90pct" if clip.kind == "matching" else "none",
        "visual_content": clip.content,
    }
    frame_rows = [
        {
            "video_id": clip.video_id,
            "frame_index": i,
            "clip_time_s": f"{timestamp:.6f}",
            "estimated_source_time_s": f"{clip.start + timestamp:.6f}",
            "rgb_sha256": hashlib.sha256(sampled.frame_bytes(i)).hexdigest(),
        }
        for i, timestamp in enumerate(sampled.times)
    ]
    return clip_row, frame_rows, sampled


def review_sheet(rows):
    from PIL import Image, ImageDraw, ImageOps

    cell_width, image_height, row_height = 130, 72, 106
    canvas = Image.new("RGB", (12 * cell_width, 4 * row_height), "#16202a")
    draw = ImageDraw.Draw(canvas)
    for lane, (row, frames) in enumerate(rows):
        top = lane * row_height
        label = f'{row["video_id"]}  {row["clip_type"]}  {row["source_video_id"]}  '
        label += f'{row["start_s"]}-{row["end_s"]}s  {row["visual_content"]}'
        draw.text((5, top + 3), label, fill="white")
        for i, timestamp in enumerate(frames.times):
            frame = Image.frombytes("RGB", (frames.width, frames.height), frames.frame_bytes(i))
            tile = ImageOps.pad(frame, (cell_width - 3, image_height), color="black")
            left = i * cell_width
            canvas.paste(tile, (left, top + 18))
            draw.text((left + 4, top + 91), f'{row["start_s"] + timestamp:.2f}s', fill="#dce8f3")
    return canvas


def write_table(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def publish(staging, root):
    files = [path for path in staging.rglob("*") if path.is_file()]
    for path in sorted(files, key=lambda path: path.suffix == ".csv"):
        destination = root / path.relative_to(staging)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, destination)


def prepare(ffmpeg, source_directory, source_hashes, review=False):
    groups = read_selection()
    candidates = sorted(
        (clip for clips, _ in groups for clip in clips[1:]), key=lambda clip: clip.video_id
    )
    pairs = make_relevance(groups, candidates)
    sources = scan_sources(ffmpeg, source_directory, source_hashes)
    sources_by_id = {source["source_video_id"]: source for source in sources}
    print(f"Fully decoded {len(sources)} TVSum source videos", flush=True)

    clips_by_id, decoded_hashes, all_frames = {}, {}, []
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=ROOT) as temporary:
        staging = Path(temporary)
        for clips, _ in groups:
            review_rows = []
            for clip in clips:
                row, frames, sampled = cut_and_verify(
                    ffmpeg, clip, sources_by_id[clip.source_id], staging
                )
                clips_by_id[clip.video_id] = row
                decoded_hashes[clip.video_id] = hashlib.sha256(sampled.rgb).hexdigest()
                all_frames.extend(frames)
                if review:
                    review_rows.append((row, sampled))
            if review:
                sheet = staging / "results" / "step1" / "contact_sheets" / f"{clips[0].video_id}.jpg"
                sheet.parent.mkdir(parents=True, exist_ok=True)
                review_sheet(review_rows).save(sheet, quality=90)
            print(f"Verified {clips[0].video_id} and {', '.join(c.video_id for c in clips[1:])}",
                  flush=True)

        if len(set(decoded_hashes.values())) != len(decoded_hashes):
            raise ValueError("Two clips have identical decoded sample sequences")
        if len({row["sha256"] for row in clips_by_id.values()}) != len(clips_by_id):
            raise ValueError("Two playable clips are identical files")
        rows = [clips_by_id[key] for key in sorted(clips_by_id)]
        write_table(staging / "data" / "queries.csv", CLIP_FIELDS,
                    (row for row in rows if row["clip_type"] == "query"))
        write_table(staging / "data" / "candidates.csv", CLIP_FIELDS,
                    (row for row in rows if row["clip_type"] != "query"))
        write_table(staging / "data" / "sources.csv", list(sources[0]), sources)
        write_table(staging / "data" / "relevance.csv", PAIR_FIELDS, pairs)
        write_table(staging / "data" / "sampled_frames.csv", FRAME_FIELDS,
                    sorted(all_frames, key=lambda row: (row["video_id"], row["frame_index"])))
        publish(staging, ROOT)
    labels = Counter(row["relationship"] for row in pairs)
    print(f"Created 10 queries, 30 candidates, {len(pairs)} labels and {len(all_frames)} samples")
    print(dict(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tvsum-archive", type=Path, help="Import a verified TVSum release archive")
    parser.add_argument("--offline", action="store_true", help="Use a verified local archive")
    parser.add_argument("--ffmpeg", help="Path to an FFmpeg executable")
    parser.add_argument("--review", action="store_true", help="Write one contact sheet per query")
    args = parser.parse_args()
    try:
        ffmpeg = find_ffmpeg(args.ffmpeg)
        directory, source_hashes = ensure_tvsum(ROOT, args.tvsum_archive, args.offline)
        prepare(ffmpeg, directory, source_hashes, args.review)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

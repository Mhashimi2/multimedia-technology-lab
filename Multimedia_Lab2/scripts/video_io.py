"""Encode playable clips and decode one actual RGB frame per second."""

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List


MIN_SAMPLED_FRAMES = 4
CENTER_CROP = "crop=trunc(iw*0.90/2)*2:trunc(ih*0.90/2)*2"
SHOWINFO_FRAME = re.compile(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:(\S+).*?\bs:(\d+)x(\d+)")


@dataclass
class Video:
    width: int
    height: int
    fps: float
    duration: float
    frames: int
    codec: str


@dataclass
class SampledVideo:
    width: int
    height: int
    times: List[float]
    rgb: bytes

    def frame_bytes(self, index):
        size = self.width * self.height * 3
        return self.rgb[index * size:(index + 1) * size]


def find_ffmpeg(explicit=None):
    if explicit is not None:
        path = Path(explicit).resolve()
        if path.is_file():
            return str(path)
        raise FileNotFoundError(f"FFmpeg executable is missing: {path}")
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        path = shutil.which("ffmpeg")
        if path:
            return path
        raise FileNotFoundError("Install imageio-ffmpeg or pass --ffmpeg with a local executable.")


def run_ffmpeg(ffmpeg, args, log_level="error"):
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", log_level, "-xerror", *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    log = result.stderr.decode("utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"FFmpeg exited with code {result.returncode}\n{log[-2400:]}")
    return result.stdout, log


def seconds(timestamp):
    hours, minutes, second = map(float, timestamp.split(":"))
    return hours * 3600 + minutes * 60 + second


def inspect_video(ffmpeg, path):
    """Decode the entire video stream and return observed dimensions, duration and count."""
    progress, log = run_ffmpeg(
        ffmpeg, [
            "-progress", "pipe:1", "-threads", "2", "-i", str(path),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vsync", "0", "-f", "null", "-",
        ],
        log_level="info",
    )
    stream = next(
        (line for line in log.splitlines() if "Stream #0:" in line and ": Video:" in line), ""
    )
    geometry = re.search(r"\b(\d{2,5})x(\d{2,5})(?=[ ,\[]|$)", stream)
    rate = re.search(r"\b([\d.]+) fps\b", stream)
    codec = re.search(r"Video: (\w+)", stream)
    fields = dict(line.split("=", 1) for line in progress.decode("ascii").splitlines() if "=" in line)
    if not all((geometry, rate, codec)) or fields.get("progress") != "end":
        raise ValueError(f"Could not verify the video stream in {path}")
    width, height = map(int, geometry.groups())
    frame_count = int(fields["frame"])
    duration = seconds(fields["out_time"])
    fps = float(rate[1])
    if min(duration, fps, frame_count) <= 0:
        raise ValueError(f"No readable video frames in {path}")
    return Video(width, height, fps, duration, frame_count, codec[1])


def encode_clip(ffmpeg, source, destination, start, duration, crop=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    video_filter = ["-vf", CENTER_CROP] if crop else []
    run_ffmpeg(ffmpeg, [
        "-threads", "2", "-ss", str(start), "-i", str(source), "-t", str(duration),
        "-map", "0:v:0", "-an", "-sn", "-dn", *video_filter,
        "-vsync", "vfr", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2", str(destination),
    ])


def sample_frames(ffmpeg, path):
    """Select the first decoded frame at or after each whole second in clip time."""
    rgb, log = run_ffmpeg(
        ffmpeg, [
            "-threads", "2", "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn",
            "-vf", r"select=gte(t\,selected_n),showinfo",
            "-vsync", "0", "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ],
        log_level="info",
    )
    stamps = SHOWINFO_FRAME.findall(log)
    if len(stamps) < MIN_SAMPLED_FRAMES:
        raise ValueError(f"{path}: decoded only {len(stamps)} frames at approximately 1 FPS")
    times = [float(stamp[0]) for stamp in stamps]
    width, height = map(int, stamps[0][1:])
    if not all(stamp[1:] == stamps[0][1:] for stamp in stamps):
        raise ValueError(f"{path}: frame dimensions changed while sampling")
    if len(rgb) != len(times) * width * height * 3:
        raise ValueError(f"{path}: frame buffer and decoded frame timestamps disagree")
    if any(end <= start for start, end in zip(times, times[1:])):
        raise ValueError(f"{path}: decoded frame timestamps did not increase")
    return SampledVideo(width, height, times, rgb)

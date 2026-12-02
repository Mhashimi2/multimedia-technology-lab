"""Draw retrieval contact sheets and ViSiL frame similarity maps with Pillow."""

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


BACKGROUND = "#F1F4F8"
PAPER = "#FFFFFF"
INK = "#14253B"
MUTED = "#465C72"
LINE = "#CFD8E3"
ACCENT = "#166E75"
FRAME_SIZE = (324, 182)
COLOR_STOPS = np.array([
    (44, 29, 74), (53, 89, 132), (34, 139, 140), (114, 191, 126), (248, 227, 87),
])


def font(size, bold=False):
    windows = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    segoe = "segoeuib.ttf" if bold else "segoeui.ttf"
    options = (
        str(Path(windows) / "Fonts" / segoe) if windows else segoe,
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "Arial Bold.ttf" if bold else "Arial.ttf",
    )
    for name in options:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_with_width(draw, text, face, width):
    if draw.textlength(text, font=face) <= width:
        return text
    while text and draw.textlength(text + "...", font=face) > width:
        text = text[:-1]
    return text.rstrip() + "..."


def time_label(seconds):
    return f"{seconds:.3f}".rstrip("0").rstrip(".")


def representative_frames(sampled):
    selected = [round((len(sampled.times) - 1) * fraction) for fraction in (0.25, 0.5, 0.75)]
    frames = []
    for index in selected:
        image = Image.frombytes("RGB", (sampled.width, sampled.height), sampled.frame_bytes(index))
        image = ImageOps.pad(image, FRAME_SIZE, method=Image.Resampling.LANCZOS, color="#111D2B")
        frames.append((image, sampled.times[index]))
    return frames


def retrieval_figure(path, title, subtitle, cards):
    width, height = 1488, 878
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font, heading_font = font(38, True), font(24, True)
    body_font, caption_font = font(20), font(17)
    draw.text((31, 20), title, fill=INK, font=title_font)
    draw.text((32, 68), text_with_width(draw, subtitle, body_font, width - 64),
              fill=MUTED, font=body_font)

    for column, card in enumerate(cards):
        left = 28 + 362 * column
        x = left + 12
        draw.rounded_rectangle((left, 111, left + 348, 853), radius=16, fill=PAPER, outline=LINE)
        role = "Query" if column == 0 else f"Rank {column}"
        heading = text_with_width(draw, f"{role}  |  {card['video_id']}", heading_font, FRAME_SIZE[0])
        draw.text((x, 122), heading, font=heading_font, fill=INK)
        if card.get("source_video_id"):
            draw.text((x, 157), "TVSum " + card["source_video_id"], font=caption_font, fill=MUTED)
        if column:
            draw.text((x, 183), f"Score {card['similarity']:.6f}", font=body_font, fill=INK)
            if card.get("relevant") is not None:
                status = "Match" if card["relevant"] else "Non-match"
                foreground = "#175A47" if card["relevant"] else "#7C4426"
                background = "#DDF3E9" if card["relevant"] else "#FAEBE0"
                chip_width = round(draw.textlength(status, font=caption_font)) + 24
                chip_right = x + FRAME_SIZE[0]
                draw.rounded_rectangle(
                    (chip_right - chip_width, 182, chip_right, 210), radius=8, fill=background
                )
                draw.text((chip_right - chip_width + 12, 185), status, font=caption_font, fill=foreground)
        else:
            draw.text((x, 183), "Clip time in seconds", font=caption_font, fill=MUTED)

        for row, (frame, seconds) in enumerate(card["frames"]):
            top = 224 + 207 * row
            image.paste(frame, (x, top))
            draw.text((x + 1, top + FRAME_SIZE[1] + 1), f"{time_label(seconds)} s",
                      font=caption_font, fill=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def heatmap_color(value, minimum, maximum):
    fraction = (value - minimum) / (maximum - minimum)
    positions = np.linspace(0, 1, len(COLOR_STOPS))
    return tuple(int(np.rint(np.interp(fraction, positions, channel))) for channel in COLOR_STOPS.T)


def frame_heatmap(path, case, matrix, query_times, candidate_times, scale):
    minimum, maximum = scale
    image = Image.new("RGB", (1070, 778), PAPER)
    draw = ImageDraw.Draw(image)
    title_font, body_font, tick_font = font(37, True), font(21), font(16)
    heading = f"{case['query_id']} to {case['candidate_id']}"
    draw.text((37, 22), heading, font=title_font, fill=INK)
    draw.text((39, 72), f"{case['description']}  |  Rank {case['rank']}  |  Video score {case['score']:.6f}",
              font=body_font, fill=MUTED)
    draw.line((39, 113, 1028, 113), fill=LINE, width=2)

    left, top, plot_width, plot_height = 131, 140, 687, 520
    rows, columns = matrix.shape
    x_edges = np.round(np.linspace(left, left + plot_width, columns + 1)).astype(int).tolist()
    y_edges = np.round(np.linspace(top, top + plot_height, rows + 1)).astype(int).tolist()
    for row in range(rows):
        for column in range(columns):
            draw.rectangle((x_edges[column], y_edges[row], x_edges[column + 1] - 1, y_edges[row + 1] - 1),
                           fill=heatmap_color(matrix[row, column], minimum, maximum))
    draw.rectangle((left, top, left + plot_width, top + plot_height), outline=INK, width=1)

    for value, start, stop in zip(candidate_times, x_edges, x_edges[1:]):
        center = (start + stop) // 2
        draw.line((center, top + plot_height, center, top + plot_height + 5), fill=INK)
        draw.text((center, top + plot_height + 10), time_label(value), font=tick_font, fill=INK, anchor="mt")
    for value, start, stop in zip(query_times, y_edges, y_edges[1:]):
        center = (start + stop) // 2
        draw.line((left - 5, center, left, center), fill=INK)
        draw.text((left - 11, center), time_label(value), font=tick_font, fill=INK, anchor="rm")
    draw.text((left + plot_width // 2, 708), "Candidate clip time (s)", font=body_font, fill=INK, anchor="mt")

    y_label = Image.new("RGBA", (225, 32))
    ImageDraw.Draw(y_label).text((108, 4), "Query clip time (s)", font=body_font, fill=INK, anchor="mt")
    y_label = y_label.transpose(Image.Transpose.ROTATE_90)
    image.paste(y_label, (43, top + (plot_height - y_label.height) // 2), y_label)

    bar_x, bar_top, bar_height = 868, 196, 400
    draw.text((866, 139), "Regional Chamfer", font=body_font, fill=INK)
    draw.text((866, 166), "similarity", font=body_font, fill=INK)
    for offset, value in enumerate(np.linspace(maximum, minimum, bar_height)):
        draw.line((bar_x, bar_top + offset, bar_x + 29, bar_top + offset),
                  fill=heatmap_color(value, minimum, maximum))
    for fraction in np.linspace(0, 1, 5):
        y = bar_top + round(fraction * (bar_height - 1))
        draw.line((bar_x + 30, y, bar_x + 35, y), fill=INK)
        draw.text((bar_x + 43, y), f"{maximum - fraction * (maximum - minimum):.2f}",
                  font=tick_font, fill=INK, anchor="lm")
    draw.text((865, 624), "Before temporal CNN", font=tick_font, fill=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)

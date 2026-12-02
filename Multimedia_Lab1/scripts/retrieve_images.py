"""Evaluate COIL-100 retrieval or search its gallery with one image."""

import argparse
import csv
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .extract_features import CACHE_PATH, read_splits, verify_cache
from .gem_model import load_model
from .prepare_dataset import PROJECT_DIR, ImageRecord


TOP_K = 5
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TOP5_CSV = "top5.csv"
EVALUATION_CSV = "evaluation.csv"
INDIVIDUAL_FIGURE = RESULTS_DIR / "individual_retrieval.png"


class Hit(NamedTuple):
    image: ImageRecord
    score: float
    relevant: bool | None


def read_retrieval_cache():
    splits = read_splits()
    verify_cache(CACHE_PATH, splits)
    with np.load(CACHE_PATH, allow_pickle=False) as cache:
        queries = cache["query_descriptors"]
        gallery = cache["gallery_descriptors"]
    return splits, queries, gallery


def dot_products(queries: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    return queries.astype(np.float64) @ gallery.astype(np.float64).T


def rank_by_score(scores: np.ndarray) -> np.ndarray:
    # Resolve exact ties in gallery CSV order.
    return np.argsort(-scores, axis=-1, kind="stable")


def read_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


@lru_cache
def figure_font(size: int, bold: bool = False):
    font_name = "segoeuib.ttf" if bold else "segoeui.ttf"
    try:
        return ImageFont.truetype(font_name, size)
    except OSError:
        return ImageFont.load_default()


def fit_text(draw, text: str, font, width: int) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "...", font=font) > width:
        text = text[:-1]
    return text + "..."


def render_figure(
    query_image: Image.Image, query_id: str, hits: list[Hit], matches: int | None = None
) -> Image.Image:
    padding, gap = 18, 12
    card_width, card_height, card_top = 170, 232, 56
    image_side = 144
    width = 2 * padding + (TOP_K + 1) * card_width + TOP_K * gap
    height = card_top + card_height + padding
    canvas = Image.new("RGB", (width, height), "#f4f6f9")
    draw = ImageDraw.Draw(canvas)
    heading = "Top-5 gallery results" if matches is None else f"P@5  {matches / TOP_K:.2f}  ({matches}/{TOP_K} matches)"
    draw.text((padding, 13), heading, font=figure_font(25, True), fill="#172438")

    for index, hit in enumerate([None, *hits]):
        x = padding + index * (card_width + gap)
        score = None
        if hit is None:
            label, color = "Query", "#1d4d7a"
            image_id, photo = query_id, query_image
        else:
            label, color = f"Rank {index}", "#334155"
            if hit.relevant is not None:
                status = "Match" if hit.relevant else "Different object"
                label = f"{index}  {status}"
                color = "#166534" if hit.relevant else "#9f1239"
            image_id = hit.image.image_id
            photo = read_rgb_image(PROJECT_DIR / hit.image.relative_path)
            score = hit.score

        draw.rounded_rectangle(
            (x, card_top, x + card_width, card_top + card_height),
            radius=8, fill="white", outline="#cbd5e1",
        )
        draw.text((x + 13, card_top + 8), label, font=figure_font(16, True), fill=color)
        photo = ImageOps.contain(photo, (image_side, image_side), Image.Resampling.LANCZOS)
        image_x = x + (card_width - photo.width) // 2
        image_y = card_top + 35 + (image_side - photo.height) // 2
        canvas.paste(photo, (image_x, image_y))

        id_font = figure_font(17, True)
        text = fit_text(draw, image_id, id_font, card_width - 26)
        draw.text((x + 13, card_top + 184), text, font=id_font, fill="#172438")
        if score is not None:
            draw.text(
                (x + 13, card_top + 207), f"Score {score:.6f}",
                font=figure_font(15), fill="#334155",
            )
    return canvas


def write_evaluation(queries, gallery, scores: np.ndarray, top5: np.ndarray) -> list[int]:
    match_counts = []
    RESULTS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RESULTS_DIR) as temporary:
        stage = Path(temporary)
        figures = stage / "figures"
        figures.mkdir()
        with (
            (stage / TOP5_CSV).open("w", newline="", encoding="utf-8") as ranking_file,
            (stage / EVALUATION_CSV).open("w", newline="", encoding="utf-8") as evaluation_file,
        ):
            ranking = csv.writer(ranking_file)
            evaluation = csv.writer(evaluation_file)
            ranking.writerow(["query_image_id", "rank", "retrieved_image_id", "similarity_score", "relevant"])
            evaluation.writerow(["scope", "query_image_id", "query_count", "top5_matches", "p_at_5"])

            for query, row_scores, row_top5 in zip(queries, scores, top5, strict=True):
                hits = [
                    Hit(gallery[j], float(row_scores[j]), gallery[j].object_id == query.object_id)
                    for j in row_top5
                ]
                for rank, hit in enumerate(hits, 1):
                    ranking.writerow([query.image_id, rank, hit.image.image_id, hit.score, int(hit.relevant)])
                matches = sum(hit.relevant for hit in hits)
                match_counts.append(matches)
                evaluation.writerow(["query", query.image_id, 1, matches, f"{matches / TOP_K:.1f}"])
                image = read_rgb_image(PROJECT_DIR / query.relative_path)
                render_figure(image, query.image_id, hits, matches).save(figures / f"{query.image_id}.png")

            mean = sum(match_counts) / (len(queries) * TOP_K)
            evaluation.writerow(["overall", "", len(queries), sum(match_counts), f"{mean:.3f}"])

        FIGURES_DIR.mkdir(exist_ok=True)
        for figure in figures.iterdir():
            figure.replace(FIGURES_DIR / figure.name)
        for filename in (TOP5_CSV, EVALUATION_CSV):
            (stage / filename).replace(RESULTS_DIR / filename)
    return match_counts


def evaluate():
    started = perf_counter()
    splits, queries, gallery = read_retrieval_cache()
    score_started = perf_counter()
    scores = dot_products(queries, gallery)
    top5 = rank_by_score(scores)[:, :TOP_K]
    score_elapsed = perf_counter() - score_started

    counts = write_evaluation(splits["query"], splits["gallery"], scores, top5)
    total_matches = sum(counts)
    p_at_5_distribution = {matches / TOP_K: count for matches, count in sorted(Counter(counts).items())}
    print(f"Scored and ranked {scores.size:,} pairs in {score_elapsed:.3f} s.")
    print(f"Mean P@5 {total_matches / (len(counts) * TOP_K):.3f} ({total_matches}/{len(counts) * TOP_K} matches)")
    print(f"P@5 distribution {p_at_5_distribution}")
    print(f"Saved {len(counts)} figures and two CSVs in results/.")
    print(f"Evaluation elapsed {perf_counter() - started:.3f} s.")


def read_user_image(path: Path) -> Image.Image:
    if not path.is_file():
        raise ValueError(f"Image file is missing or unreadable. {path}")
    try:
        with Image.open(path) as image:
            image.verify()
        return read_rgb_image(path)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"Cannot decode image {path}. Check for a corrupted file or unsupported format.") from error


def search_image(path: Path) -> tuple[Image.Image, list[Hit], list[str]]:
    query_image = read_user_image(path)
    model = load_model()
    with torch.inference_mode():
        image = model.preprocess_image(path)
        if min(image.shape[-2:]) < 16:
            raise ValueError("VGG16 needs at least 16 pixels on each side after preprocessing.")
        descriptor = model(image.unsqueeze(0)).numpy()
    if not np.isfinite(descriptor).all():
        raise ValueError("The image produced a non-finite descriptor.")

    splits, _, gallery = read_retrieval_cache()
    scores = dot_products(descriptor, gallery)[0]
    query_pixels = query_image.tobytes()
    excluded, hits = [], []
    for index in rank_by_score(scores):
        record = splits["gallery"][index]
        candidate = read_rgb_image(PROJECT_DIR / record.relative_path)
        if candidate.size == query_image.size and candidate.tobytes() == query_pixels:
            excluded.append(record.image_id)
            continue
        hits.append(Hit(record, float(scores[index]), None))
        if len(hits) == TOP_K:
            return query_image, hits, excluded
    raise ValueError("The gallery has fewer than five results after excluding identical images.")


def display_figure(path: Path):
    try:
        import tkinter as tk
        from PIL import ImageTk
    except ImportError as error:
        raise OSError(f"Tkinter is required for the preview. The figure is saved at {path}.") from error

    try:
        window = tk.Tk()
    except tk.TclError as error:
        raise OSError(f"Could not open the result window. The figure is saved at {path}.") from error

    window.title("COIL-100 Top-5 retrieval")
    with Image.open(path) as figure:
        preview_size = (window.winfo_screenwidth() - 48, window.winfo_screenheight() - 96)
        figure.thumbnail(preview_size, Image.Resampling.LANCZOS)
        preview = ImageTk.PhotoImage(figure, master=window)
    tk.Label(window, image=preview, borderwidth=0).pack()
    window.mainloop()


def retrieve_one(path: Path):
    started = perf_counter()
    query, hits, excluded = search_image(path)
    RESULTS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RESULTS_DIR) as temporary:
        staged = Path(temporary) / INDIVIDUAL_FIGURE.name
        render_figure(query, path.name, hits).save(staged)
        staged.replace(INDIVIDUAL_FIGURE)
    if excluded:
        print(f"Excluded identical gallery images {', '.join(excluded)}")
    for rank, hit in enumerate(hits, 1):
        print(f"{rank}  {hit.image.image_id}  {hit.score:.9f}")
    print(f"Saved {INDIVIDUAL_FIGURE.relative_to(PROJECT_DIR).as_posix()}", flush=True)
    print(f"Individual retrieval elapsed {perf_counter() - started:.3f} s.", flush=True)
    display_figure(INDIVIDUAL_FIGURE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Search the gallery with this image file.")
    args = parser.parse_args()
    try:
        if args.image is None:
            evaluate()
        else:
            retrieve_one(args.image)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Retrieval error. {error}\n")


if __name__ == "__main__":
    main()

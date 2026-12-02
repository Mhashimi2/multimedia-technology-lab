"""Evaluate TVSum retrieval and search the saved candidate gallery with one video."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extract_features import (
    BATCH_SIZE, FEATURE_DIR, REGION_SHAPE, REPORT_PATH as FEATURE_REPORT,
    SCORE_TOLERANCE, TIMESTAMP_TOLERANCE, load_metadata, load_saved_features, read_csv,
)
from .prepare_dataset import publish, write_table
from .resources import ROOT, ensure_visil, sha256_file
from .retrieval_figures import frame_heatmap, representative_frames, retrieval_figure
from .verify_visil import cpu_tensorflow, load_visil
from .video_io import MIN_SAMPLED_FRAMES, find_ffmpeg, sample_frames


OUTPUT = ROOT / "results" / "step3"
TOP_K = 3


@dataclass
class Similarity:
    score: float
    frames: np.ndarray
    temporal: np.ndarray


@contextmanager
def visil_session():
    tf = cpu_tensorflow()
    checkpoint = ensure_visil(ROOT, offline=True)
    with tf.Graph().as_default():
        model = load_visil(checkpoint, tf)
        try:
            yield model
        finally:
            model.sess.close()


def read_feature_cache(clips, video_ids, report):
    expected = {row["video_id"]: row["sha256"] for row in report["files"]}
    features = {}
    for video_id in video_ids:
        path = FEATURE_DIR / f"{video_id}.npz"
        if not path.is_file() or sha256_file(path) != expected[video_id]:
            raise ValueError(f"{video_id}: feature file differs from the verified Step 2 cache")
        features[video_id] = load_saved_features(path, clips[video_id])
    return features


def compare_pair(model, query, candidate):
    # Fetch all three outputs from the same pretrained graph and keep query direction.
    frame_map, temporal, result = model.sess.run(
        (model.sim_matrix, model.visil_output, model.similarity),
        feed_dict={model.query: query, model.target: candidate},
    )
    score = float(result)
    expected = (len(query), len(candidate))
    if (
        frame_map.shape != expected
        or temporal.shape != tuple(n // 4 for n in expected)
        or not np.isfinite(frame_map).all()
        or not np.isfinite(temporal).all()
        or np.any(np.abs(temporal) > 1)
        or not np.isclose(score, temporal.max(axis=1).mean(), rtol=0, atol=SCORE_TOLERANCE)
    ):
        raise RuntimeError("Invalid output from the full query-to-candidate ViSiL graph")
    return Similarity(score, frame_map, temporal)


def rank_candidates(results):
    return sorted(results, key=lambda video_id: (-results[video_id].score, video_id))


def load_labels(clips, query_ids, candidate_ids):
    rows = read_csv("relevance.csv")
    labels = {(row["query_id"], row["candidate_id"]): row for row in rows}
    if len(rows) != len(labels) or labels.keys() != {(q, c) for q in query_ids for c in candidate_ids}:
        raise ValueError("Relevance labels must cover every query-candidate pair exactly once")
    for (q, c), row in labels.items():
        if (row["relevant"] not in {"0", "1"}
                or row["query_source_video_id"] != clips[q]["source_video_id"]
                or row["candidate_source_video_id"] != clips[c]["source_video_id"]):
            raise ValueError(f"{q} and {c}: relevance row disagrees with the prepared clips")
    return labels


def evaluate(rankings, labels):
    evaluation = []
    for q, ranking in rankings.items():
        matches = [(rank, c) for rank, c in enumerate(ranking, 1) if labels[q, c]["relevant"] == "1"]
        if len(matches) != 1:
            raise ValueError(f"{q}: expected one visual match from the prepared TVSum protocol")
        rank, match = matches[0]
        evaluation.append({
            "query_id": q,
            "matching_candidate_id": match,
            "matching_rank": rank,
            "hit_at_3": int(rank <= TOP_K),
        })
    return evaluation


def frame_hashes(sampled):
    return [hashlib.sha256(sampled.frame_bytes(i)).hexdigest() for i in range(len(sampled.times))]


def preview(ffmpeg, clip):
    path = ROOT / clip["relative_path"]
    if sha256_file(path) != clip["clip_sha256"]:
        raise ValueError(f"{clip['video_id']}: MP4 differs from the verified feature input")
    sampled = sample_frames(ffmpeg, path)
    if (not np.array_equal(frame_hashes(sampled), clip["rgb_sha256"])
            or not np.allclose(sampled.times, clip["clip_times_s"], rtol=0, atol=TIMESTAMP_TOLERANCE)):
        raise ValueError(f"{clip['video_id']}: representative frames differ from the Step 2 samples")
    return {"video_id": clip["video_id"], "source_video_id": clip["source_video_id"],
            "frames": representative_frames(sampled)}


def benchmark_tables(stage, results, rankings, labels, evaluation):
    write_table(stage / "scores.csv", ["query_id", "candidate_id", "similarity"], (
        {"query_id": q, "candidate_id": c, "similarity": result.score}
        for q, scores in results.items() for c, result in scores.items()
    ))
    write_table(stage / "top3.csv",
                ["query_id", "rank", "candidate_id", "similarity", "relevant", "relationship"], (
        {"query_id": q, "rank": rank, "candidate_id": c, "similarity": results[q][c].score,
         "relevant": labels[q, c]["relevant"], "relationship": labels[q, c]["relationship"]}
        for q, ranking in rankings.items() for rank, c in enumerate(ranking[:TOP_K], 1)
    ))
    shutil.copyfile(ROOT / "data" / "relevance.csv", stage / "relevance.csv")
    hits = sum(row["hit_at_3"] for row in evaluation)
    rate = hits / len(evaluation)
    fields = ["query_id", "matching_candidate_id", "matching_rank", "hit_at_3",
              "successful_queries", "total_queries", "hit_rate_at_3"]
    write_table(stage / "evaluation.csv", fields, evaluation + [{
        "query_id": "overall", "successful_queries": hits, "total_queries": len(evaluation),
        "hit_rate_at_3": rate,
    }])
    return hits, rate


def benchmark_figures(stage, ffmpeg, clips, results, rankings, labels, evaluation):
    previews = {}
    for row in evaluation:
        q = row["query_id"]
        cards = []
        for c in [q] + rankings[q][:TOP_K]:
            if c not in previews:
                previews[c] = preview(ffmpeg, clips[c])
            card = dict(previews[c])
            if c != q:
                card.update(similarity=results[q][c].score, relevant=labels[q, c]["relevant"] == "1")
            cards.append(card)
        hit = "Top-3 hit" if row["hit_at_3"] else "Top-3 miss"
        subtitle = f"{hit}  |  Labeled match {row['matching_candidate_id']} at rank {row['matching_rank']}"
        retrieval_figure(stage / "retrieval" / f"{q}.png", f"{q}  ViSiL Top-3", subtitle, cards)


def representative_cases(stage, clips, results, rankings, labels, evaluation):
    def strongest_nonmatch(q):
        return next(c for c in rankings[q] if labels[q, c]["relevant"] == "0")

    def difficulty(row):
        q, c = row["query_id"], row["matching_candidate_id"]
        margin = results[q][c].score - results[q][strongest_nonmatch(q)].score
        return -row["matching_rank"], margin, q

    successful = next((row for row in evaluation if row["hit_at_3"]), None)
    hardest = min(evaluation, key=difficulty)
    q, match = hardest["query_id"], hardest["matching_candidate_id"]
    nonmatch = strongest_nonmatch(q)
    choices = []
    if successful:
        choices.append(("successful_match", successful["query_id"], successful["matching_candidate_id"],
                        "Successful retrieval"))
    if hardest != successful:
        choices.append(("comparison_match", q, match, "Labeled match"))
    description = "Higher-ranked nonmatch" if hardest["matching_rank"] > 1 else "Closest distractor"
    choices.append(("distractor", q, nonmatch, description))
    matrices = [results[q][c].frames for _, q, c, _ in choices]
    low = math.floor(min(float(matrix.min()) for matrix in matrices) * 20) / 20
    high = math.ceil(max(float(matrix.max()) for matrix in matrices) * 20) / 20
    scale = low, max(high, low + 0.05)
    cases = []
    for name, q, c, description in choices:
        result = results[q][c]
        matrix = result.frames
        file = Path("similarity") / f"{name}.png"
        q_times, c_times = clips[q]["clip_times_s"], clips[c]["clip_times_s"]
        peak_row, peak_column = np.unravel_index(matrix.argmax(), matrix.shape)
        case = {
            "query_id": q, "candidate_id": c, "description": description,
            "rank": rankings[q].index(c) + 1, "score": result.score,
            "relevant": int(labels[q, c]["relevant"]), "figure": file.as_posix(),
            "relationship": labels[q, c]["relationship"],
            "frame_chamfer_shape": list(matrix.shape), "temporal_cnn_shape": list(result.temporal.shape),
            "regional_similarity_range": [float(matrix.min()), float(matrix.max())],
            "strongest_query_and_candidate_clip_times_s": [float(q_times[peak_row]), float(c_times[peak_column])],
        }
        if case["relevant"]:
            query_source = clips[q]["estimated_source_times_s"]
            candidate_source = clips[c]["estimated_source_times_s"]
            aligned = np.isclose(query_source[:, None], candidate_source[None, :], rtol=0, atol=0.02)
            if aligned.any() and (~aligned).any():
                case["aligned_mean"] = float(matrix[aligned].mean())
                case["other_pairs_mean"] = float(matrix[~aligned].mean())
        frame_heatmap(stage / file, case, matrix, q_times, c_times, scale)
        cases.append(case)
    return cases, scale


def verify_reference(results, features, reference):
    q, c = reference["query_id"], reference["candidate_id"]
    result = results[q][c]
    difference = abs(result.score - reference["query_to_candidate_similarity"])
    # Independent regional Chamfer calculation for the Step 2 reference pair.
    query, candidate = features[q], features[c]
    tq, rq, dims = query.shape
    tc, rc, _ = candidate.shape
    dots = query.reshape(-1, dims) @ candidate.reshape(-1, dims).T
    frame_map = dots.reshape(tq, rq, tc, rc).max(axis=3).mean(axis=1)
    frame_difference = float(np.max(np.abs(frame_map - result.frames)))
    if difference > SCORE_TOLERANCE or frame_difference > 2e-6:
        raise RuntimeError(f"{q} to {c} did not reproduce the reference score or regional Chamfer")
    return {"query_id": q, "candidate_id": c, "absolute_score_difference": difference,
            "max_absolute_regional_chamfer_difference": frame_difference}


def benchmark(ffmpeg):
    started = time.perf_counter()
    clips = load_metadata()
    query_ids = [video_id for video_id in clips if video_id.startswith("Q")]
    candidate_ids = [video_id for video_id in clips if video_id.startswith("C")]
    labels = load_labels(clips, query_ids, candidate_ids)
    reference = json.loads(FEATURE_REPORT.read_text(encoding="utf-8"))
    features = read_feature_cache(clips, clips.keys(), reference)
    results = {}
    with visil_session() as model:
        scoring_started = time.perf_counter()
        for q in query_ids:
            results[q] = {c: compare_pair(model, features[q], features[c]) for c in candidate_ids}
            print(f"{q}: scored and verified {len(results[q])} candidates", flush=True)
        scoring_seconds = time.perf_counter() - scoring_started
    reference_check = verify_reference(results, features, reference["pair_check"])
    rankings = {q: rank_candidates(values) for q, values in results.items()}
    evaluation = evaluate(rankings, labels)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".benchmark-", dir=OUTPUT) as temporary:
        stage = Path(temporary)
        hits, rate = benchmark_tables(stage, results, rankings, labels, evaluation)
        benchmark_figures(stage, ffmpeg, clips, results, rankings, labels, evaluation)
        cases, scale = representative_cases(stage, clips, results, rankings, labels, evaluation)
        report = {
            "pairs": len(labels), "cached_query_features": len(query_ids),
            "cached_candidate_features": len(candidate_ids),
            "successful_queries": hits, "total_queries": len(query_ids),
            "hit_rate_at_3": rate, "rank_one_matches": sum(row["matching_rank"] == 1 for row in evaluation),
            "scoring_seconds": round(scoring_seconds, 3),
            "wall_seconds": round(time.perf_counter() - started, 3),
            "reference_pair_check": reference_check,
            "shared_heatmap_scale": list(scale),
            "cases": cases,
        }
        (stage / "retrieval_verification.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8",
        )
        publish(stage, OUTPUT)
    print(f"Top-3 hits {hits}/{len(query_ids)} ({rate:.1%})", flush=True)
    print(f"Scored {len(labels)} pairs in {scoring_seconds:.3f} s; full run {report['wall_seconds']:.3f} s")


def decode_query(ffmpeg, path):
    if not path.is_file():
        raise ValueError(f"Query video file does not exist or is not a file: {path}")
    try:
        return sample_frames(ffmpeg, path)
    except RuntimeError as error:
        raise ValueError(f"Could not decode query video {path.name}. FFmpeg reported:\n{error}") from error
    except ValueError as error:
        raise ValueError(
            f"Invalid query video. It needs at least {MIN_SAMPLED_FRAMES} actual sampled frames "
            f"at approximately 1 FPS. {error}"
        ) from error


def identical_clips(clips, file_hash, sampled):
    hashes = frame_hashes(sampled)
    return [
        video_id for video_id, clip in clips.items()
        if file_hash == clip["clip_sha256"] or (
            np.array_equal(hashes, clip["rgb_sha256"])
            and np.allclose(sampled.times, clip["clip_times_s"], rtol=0, atol=TIMESTAMP_TOLERANCE)
        )
    ]


def display_image(path):
    if os.name == "nt":
        os.startfile(str(path))
    else:
        viewer = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([viewer, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def individual(ffmpeg, path, show):
    started = time.perf_counter()
    sampled = decode_query(ffmpeg, path)
    clips = load_metadata()
    identical = identical_clips(clips, sha256_file(path), sampled)
    excluded = [video_id for video_id in identical if video_id.startswith("C")]
    candidate_ids = [video_id for video_id in clips if video_id.startswith("C") and video_id not in excluded]
    if len(candidate_ids) < TOP_K:
        raise ValueError("The gallery has fewer than three candidates after identical clips were excluded")
    reference = json.loads(FEATURE_REPORT.read_text(encoding="utf-8"))
    features = read_feature_cache(clips, candidate_ids + identical[:1], reference)
    with visil_session() as model:
        if identical:
            query = features[identical[0]]
            origin = f"reused {identical[0]} features"
        else:
            frames = np.frombuffer(sampled.rgb, dtype=np.uint8).reshape(
                len(sampled.times), sampled.height, sampled.width, 3
            )
            query = model.extract_features(frames, batch_sz=BATCH_SIZE)
            if (query.shape != (len(sampled.times),) + REGION_SHAPE
                    or query.dtype != np.float32 or not np.isfinite(query).all()):
                raise RuntimeError("The model did not return valid regional descriptors for this query")
            origin = "extracted features for the query"
        results = {c: compare_pair(model, query, features[c]) for c in candidate_ids}

    ranking = rank_candidates(results)[:TOP_K]
    query_card = {"video_id": identical[0] if identical else path.stem,
                  "frames": representative_frames(sampled)}
    if identical:
        query_card["source_video_id"] = clips[identical[0]]["source_video_id"]
    cards = [query_card] + [dict(preview(ffmpeg, clips[c]), similarity=results[c].score) for c in ranking]
    rows = [{"query_video": path.name, "rank": rank, "candidate_id": c,
             "source_video_id": clips[c]["source_video_id"], "similarity": results[c].score}
            for rank, c in enumerate(ranking, 1)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".individual-", dir=OUTPUT) as temporary:
        stage = Path(temporary)
        subtitle = f"{path.name}  |  {len(candidate_ids)} candidates scored"
        if excluded:
            subtitle += f"  |  Identical clip excluded: {', '.join(excluded)}"
        retrieval_figure(stage / "individual_top3.png", "Individual video retrieval", subtitle, cards)
        write_table(stage / "individual_top3.csv", list(rows[0]), rows)
        publish(stage, OUTPUT)

    print(f"Query provided {len(sampled.times)} sampled frames; {origin}.")
    if excluded:
        print(f"Excluded identical candidates: {', '.join(excluded)}")
    for row in rows:
        print(f"{row['rank']}. {row['candidate_id']}  {row['similarity']:.9f}")
    print(f"Scored {len(results)} candidates in a {time.perf_counter() - started:.3f} s run")
    figure = OUTPUT / "individual_top3.png"
    print(f"Top-3 figure saved to {figure.relative_to(ROOT)}")
    if show:
        try:
            display_image(figure)
        except OSError as error:
            print(f"Could not open the result viewer: {error}. Open {figure} directly.", file=sys.stderr)
        else:
            print("Requested the default image viewer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="Evaluate the prepared TVSum queries (default)")
    mode.add_argument("--query", type=Path, help="Find the three closest candidates to a video file")
    parser.add_argument("--no-show", action="store_true", help="Save individual results without opening the viewer")
    parser.add_argument("--ffmpeg", help="Path to the FFmpeg executable used in Step 1")
    args = parser.parse_args()
    try:
        ffmpeg = find_ffmpeg(args.ffmpeg)
        if args.query is None:
            benchmark(ffmpeg)
        else:
            individual(ffmpeg, args.query.resolve(), not args.no_show)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

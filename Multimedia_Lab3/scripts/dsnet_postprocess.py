"""TVSum keyshot selection from the authors' DSNet Anchor-Free outputs.

Scoring and reconstruction follow evaluate.py and helpers/vsumm_helper.py
from DSNet commit 1804176e2e8b57846beb063667448982273fca89.
Copyright (c) 2020 Jiahao Li. See scripts/vendor/dsnet/LICENSE (MIT).
"""

import numpy as np

from .vendor.dsnet.src.helpers.bbox_helper import nms


NMS_THRESHOLD = 0.4


def knapsack(values, lengths, budget):
    """Solve the authors' integer 0/1 objective with dynamic programming."""
    best = np.zeros((len(values) + 1, budget + 1), dtype=np.int64)
    for row, (value, length) in enumerate(zip(values, lengths, strict=True), start=1):
        best[row] = best[row - 1]
        if length <= budget:
            np.maximum(best[row, length:], best[row - 1, :budget + 1 - length] + value,
                       out=best[row, length:])

    selected = []
    remaining = budget
    for index in range(len(values) - 1, -1, -1):
        if best[index + 1, remaining] > best[index, remaining]:
            selected.append(index)
            remaining -= int(lengths[index])
    return np.asarray(selected[::-1], dtype=np.int64)


def select_keyshots(confidence, candidate_bounds, picks, change_points, lengths, frame_count, budget):
    """Return the author-style summary mask and each intermediate score array."""
    step_count = len(picks)
    rounded_bounds = np.clip(candidate_bounds, 0, step_count).round().astype(np.int32)
    kept_confidence, kept_bounds = nms(confidence, rounded_bounds, NMS_THRESHOLD)

    sample_scores = np.zeros(step_count, dtype=np.float32)
    for (start, stop), score in zip(kept_bounds, kept_confidence, strict=True):
        sample_scores[start:stop] = np.maximum(sample_scores[start:stop], score)

    # Author mapping: hold each score until the next pick, or to the end of the video.
    frame_scores = np.zeros(frame_count, dtype=np.float32)
    for start, stop, score in zip(picks, np.r_[picks[1:], frame_count], sample_scores, strict=True):
        frame_scores[start:stop] = score

    segment_means = np.asarray([frame_scores[start:stop + 1].mean()
                                for start, stop in change_points], dtype=np.float32)
    # The author's NumPy 1.x scalar multiplication promotes to float64 before truncation.
    values = (segment_means.astype(np.float64) * 1000).astype(np.int32)
    selected = knapsack(values, lengths, budget)
    mask = np.zeros(frame_count, dtype=bool)
    for start, stop in change_points[selected]:
        mask[start:stop + 1] = True

    return {
        "candidate_bounds_rounded": rounded_bounds,
        "nms_confidence": kept_confidence,
        "nms_bounds": kept_bounds,
        "sample_scores": sample_scores,
        "frame_scores": frame_scores,
        "segment_mean_scores": segment_means,
        "segment_knapsack_values": values,
        "selected_segment_indices": selected,
        "frame_selection_mask": mask,
    }

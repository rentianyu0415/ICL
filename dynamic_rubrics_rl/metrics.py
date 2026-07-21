from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Sequence


def rank_metrics(similarity: Sequence[Sequence[float]], query_pids: Sequence[int], gallery_pids: Sequence[int]) -> dict[str, float]:
    if len(similarity) != len(query_pids):
        raise ValueError("similarity rows and query PIDs must align")
    cmc = defaultdict(float)
    average_precisions: list[float] = []
    ranks: list[int] = []
    for row, query_pid in zip(similarity, query_pids):
        order = sorted(range(len(row)), key=lambda index: row[index], reverse=True)
        matches = [gallery_pids[index] == query_pid for index in order]
        positive_positions = [index + 1 for index, match in enumerate(matches) if match]
        if not positive_positions:
            raise ValueError(f"query PID {query_pid} has no ground-truth gallery image")
        ranks.append(positive_positions[0])
        for cutoff in (1, 5):
            cmc[cutoff] += float(any(matches[:cutoff]))
        hits = 0
        precision_sum = 0.0
        for position, match in enumerate(matches, start=1):
            if match:
                hits += 1
                precision_sum += hits / position
        average_precisions.append(precision_sum / hits)
    n = len(query_pids) or 1
    return {
        "rank1": 100.0 * cmc[1] / n,
        "rank5": 100.0 * cmc[5] / n,
        "mAP": 100.0 * sum(average_precisions) / n,
        "mean_best_positive_rank": sum(ranks) / n,
    }


def binary_metrics(labels: Iterable[bool], predictions: Iterable[bool]) -> dict[str, float]:
    pairs = list(zip(labels, predictions))
    tp = sum(label and prediction for label, prediction in pairs)
    fp = sum((not label) and prediction for label, prediction in pairs)
    fn = sum(label and (not prediction) for label, prediction in pairs)
    tn = sum((not label) and (not prediction) for label, prediction in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "false_accept_rate": far}


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Spearman correlation needs aligned sequences with at least two values")

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=values.__getitem__)
        output = [0.0] * len(values)
        cursor = 0
        while cursor < len(order):
            end = cursor + 1
            while end < len(order) and values[order[end]] == values[order[cursor]]:
                end += 1
            average = (cursor + 1 + end) / 2.0
            for index in order[cursor:end]:
                output[index] = average
            cursor = end
        return output

    lhs, rhs = ranks(left), ranks(right)
    lhs_mean = sum(lhs) / len(lhs)
    rhs_mean = sum(rhs) / len(rhs)
    numerator = sum((a - lhs_mean) * (b - rhs_mean) for a, b in zip(lhs, rhs))
    lhs_var = sum((a - lhs_mean) ** 2 for a in lhs)
    rhs_var = sum((b - rhs_mean) ** 2 for b in rhs)
    denominator = math.sqrt(lhs_var * rhs_var)
    return numerator / denominator if denominator else 0.0

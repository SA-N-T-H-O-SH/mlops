"""
Online model evaluation: when a reviewer saves ground truth for a frame, the model's predictions
for that frame are matched against it (greedy IoU matching, same species) and the resulting
TP / FP / FN counts are stored per species. Precision, recall, F1 and detection accuracy are
derived from those counts (see hitl_app /metrics and the Grafana model-performance dashboard).

Note: reviewers mainly see uncertain detections, so these numbers describe the model on hard
cases and are a lower bound of the overall quality.
"""
import json
from collections import defaultdict

from Service.db import DetectionEvent, EvaluationResult

IOU_MATCH_THRESHOLD = 0.5


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(predictions, ground_truth, threshold=IOU_MATCH_THRESHOLD):
    """predictions / ground_truth: lists of (species, [x1, y1, x2, y2]).
    Returns {species: [tp, fp, fn]}"""
    counts = defaultdict(lambda: [0, 0, 0])
    unmatched_gt = list(range(len(ground_truth)))
    # highest-overlap pairs first
    pairs = sorted(
        ((iou(p[1], g[1]), pi, gi) for pi, p in enumerate(predictions) for gi, g in enumerate(ground_truth)
         if p[0] == g[0]),
        reverse=True,
    )
    matched_pred = set()
    for overlap, pi, gi in pairs:
        if overlap < threshold:
            break
        if pi in matched_pred or gi not in unmatched_gt:
            continue
        matched_pred.add(pi)
        unmatched_gt.remove(gi)
        counts[predictions[pi][0]][0] += 1
    for pi, pred in enumerate(predictions):
        if pi not in matched_pred:
            counts[pred[0]][1] += 1
    for gi in unmatched_gt:
        counts[ground_truth[gi][0]][2] += 1
    return dict(counts)


def evaluate_frame(db, s3_key, ground_truth):
    """Stores TP/FP/FN for the model's predictions on `s3_key` vs `ground_truth` [(species, bbox)].
    Replaces any earlier evaluation of the same frame (a reviewer may correct their labels)."""
    events = db.query(DetectionEvent).filter(DetectionEvent.s3_key == s3_key).all()
    if not events:
        return {}
    predictions = []
    for e in events:
        try:
            box = json.loads(e.bbox) if isinstance(e.bbox, str) else e.bbox
            predictions.append((e.species, [float(v) for v in box[:4]]))
        except Exception:
            continue
    model_version = next((e.model_version for e in events if e.model_version), "unknown")
    counts = match_boxes(predictions, [(s, [float(v) for v in b[:4]]) for s, b in ground_truth])

    db.query(EvaluationResult).filter(EvaluationResult.s3_key == s3_key).delete()
    for species, (tp, fp, fn) in counts.items():
        db.add(EvaluationResult(s3_key=s3_key, model_version=model_version, species=species,
                                true_positives=tp, false_positives=fp, false_negatives=fn))
    return counts


def online_performance(db, model_version=None, hours=168, group_by_species=False):
    """Aggregated TP/FP/FN over the last `hours` -> summary dict (or {species: summary})"""
    from datetime import datetime, timedelta
    from sqlalchemy import func

    query = db.query(
        EvaluationResult.species if group_by_species else EvaluationResult.model_version,
        func.coalesce(func.sum(EvaluationResult.true_positives), 0),
        func.coalesce(func.sum(EvaluationResult.false_positives), 0),
        func.coalesce(func.sum(EvaluationResult.false_negatives), 0),
    ).filter(EvaluationResult.created_at >= datetime.utcnow() - timedelta(hours=hours))
    if model_version:
        query = query.filter(EvaluationResult.model_version == model_version)
    rows = query.group_by(EvaluationResult.species if group_by_species else EvaluationResult.model_version).all()
    if group_by_species:
        return {key: summarize(int(tp), int(fp), int(fn)) for key, tp, fp, fn in rows}
    tp, fp, fn = (sum(int(r[i]) for r in rows) for i in (1, 2, 3))
    return summarize(tp, fp, fn)


def summarize(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # Detection "accuracy": there are no true negatives in object detection, so TP / (TP + FP + FN)
    accuracy = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
            "tp": tp, "fp": fp, "fn": fn}

"""Per-window test predictions for word decoding.

One row per scored word window, with the rank of the true word inside each
retrieval set. Any aggregate (pooled, per subject, per word, another top-k) can
be recomputed from these rows without re-running a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


FULL_VOCAB_LABEL = "full"
PREDICTIONS_FILENAME = "test_predictions.csv.gz"
SUMMARY_FILENAME = "test_predictions_summary.json"
# Opt-in (evaluation.save_test_scores): cosine similarity of every window to
# every vocabulary word. Word strings are in vocab.json.
SCORES_FILENAME = "test_scores.npz"
VOCAB_FILENAME = "vocab.json"


def retrieval_label(retrieval_size: Optional[int]) -> str:
    return FULL_VOCAB_LABEL if retrieval_size is None else str(int(retrieval_size))


def compute_window_ranks(
    pred_embeddings: torch.Tensor,
    true_labels: torch.Tensor,
    vocab_embeddings: torch.Tensor,
    retrieval_set_sizes: Sequence[Optional[int]],
    k: int = 10,
    chunk_size: int = 4096,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Rank of the true word and the top-1 prediction in each retrieval set.

    The vocabulary is ordered by frequency, so a retrieval set of size ``S`` is
    ``vocab_embeddings[:S]``; ``None`` means the full vocabulary. The rank is
    1-based and counts candidates with a strictly larger cosine similarity, so
    ``rank <= k`` matches membership in ``torch.topk(similarity, k)`` whenever
    there are no exact ties. Windows whose true word is outside the retrieval
    set get rank 0 and are not scored for that set.
    """
    vocab_norm = F.normalize(vocab_embeddings.float(), p=2, dim=1)
    n_windows = int(true_labels.shape[0])
    results: Dict[str, Dict[str, torch.Tensor]] = {}
    for retrieval_size in retrieval_set_sizes:
        size = vocab_norm.shape[0] if retrieval_size is None else min(
            int(retrieval_size), vocab_norm.shape[0]
        )
        candidates = vocab_norm[:size]
        actual_k = min(int(k), size)
        ranks = torch.zeros(n_windows, dtype=torch.long)
        top1 = torch.zeros(n_windows, dtype=torch.long)
        topk = torch.zeros((n_windows, actual_k), dtype=torch.long)
        for start in range(0, n_windows, chunk_size):
            stop = min(start + chunk_size, n_windows)
            pred_norm = F.normalize(pred_embeddings[start:stop].float(), p=2, dim=1)
            similarity = pred_norm @ candidates.T
            labels = true_labels[start:stop].long()
            in_set = labels < size
            true_similarity = similarity.gather(
                1, labels.clamp(max=size - 1).unsqueeze(1)
            )
            chunk_ranks = (similarity > true_similarity).sum(dim=1) + 1
            ranks[start:stop] = torch.where(
                in_set, chunk_ranks, torch.zeros_like(chunk_ranks)
            )
            chunk_topk = similarity.topk(actual_k, dim=1).indices
            topk[start:stop] = chunk_topk
            top1[start:stop] = chunk_topk[:, 0]
        results[retrieval_label(retrieval_size)] = {
            "rank": ranks,
            "top1": top1,
            "topk": topk,
            "size": torch.tensor(size),
        }
    return results


def balanced_top_k_from_ranks(
    ranks: torch.Tensor, labels: torch.Tensor, k: int = 10
) -> float:
    """Macro average over the classes present of the top-k hit rate."""
    scored = ranks > 0
    if not bool(scored.any()):
        return 0.0
    frame = pd.DataFrame({
        "label": labels[scored].numpy(),
        "hit": (ranks[scored] <= k).numpy(),
    })
    return float(frame.groupby("label")["hit"].mean().mean())


def build_window_prediction_frame(
    window_meta: Sequence[Mapping[str, Any]],
    true_labels: torch.Tensor,
    ranks: Mapping[str, Mapping[str, torch.Tensor]],
    split_id: str = "",
) -> pd.DataFrame:
    frame = pd.DataFrame({
        "subject": [str(meta.get("subject", "")) for meta in window_meta],
        "run": [str(meta.get("run", "")) for meta in window_meta],
        "sequence_id": [int(meta.get("segment_idx", -1)) for meta in window_meta],
        "position": [int(meta.get("position", -1)) for meta in window_meta],
        "word": [str(meta.get("word", "")) for meta in window_meta],
        "word_index": true_labels.long().numpy(),
    })
    for label, values in ranks.items():
        frame[f"rank_{label}"] = values["rank"].numpy()
        frame[f"top1_{label}"] = values["top1"].numpy()
    frame["split_id"] = split_id
    return frame


def summarise_prediction_collapse(
    ranks: Mapping[str, Mapping[str, torch.Tensor]],
) -> Dict[str, Any]:
    """Detect a model that outputs the same prediction for every window."""
    summary: Dict[str, Any] = {}
    for label, values in ranks.items():
        topk = values["topk"]
        if topk.shape[0] == 0:
            continue
        sorted_topk = topk.sort(dim=1).values
        summary[label] = {
            "retrieval_size": int(values["size"]),
            "n_scored_windows": int((values["rank"] > 0).sum()),
            "n_distinct_top1": int(values["top1"].unique().numel()),
            "n_distinct_topk_sets": int(sorted_topk.unique(dim=0).shape[0]),
            "constant_topk": bool((sorted_topk == sorted_topk[0]).all()),
        }
    return summary


def read_split_id(save_dir: Path) -> str:
    path = Path(save_dir) / "split_assignment.json"
    if not path.exists():
        return ""
    return str(json.loads(path.read_text(encoding="utf-8")).get("split_id", ""))


def save_window_predictions(
    save_dir: Path,
    window_meta: Sequence[Mapping[str, Any]],
    pred_embeddings: torch.Tensor,
    true_labels: torch.Tensor,
    vocab_embeddings: torch.Tensor,
    retrieval_set_sizes: Sequence[int],
    k: int = 10,
    save_scores: bool = False,
) -> Dict[str, Any]:
    """Write the per-window table and a collapse summary next to the results."""
    save_dir = Path(save_dir)
    if len(window_meta) != int(true_labels.shape[0]):
        raise ValueError(
            f"{len(window_meta)} window records for {int(true_labels.shape[0])} predictions"
        )
    sizes: List[Optional[int]] = [int(size) for size in retrieval_set_sizes] + [None]
    ranks = compute_window_ranks(
        pred_embeddings, true_labels, vocab_embeddings, sizes, k=k
    )
    split_id = read_split_id(save_dir)
    frame = build_window_prediction_frame(window_meta, true_labels, ranks, split_id)
    frame.to_csv(save_dir / PREDICTIONS_FILENAME, index=False, compression="gzip")

    summary: Dict[str, Any] = {
        "split_id": split_id,
        "k": int(k),
        "n_windows": int(len(frame)),
        "vocab_size": int(vocab_embeddings.shape[0]),
        "retrieval_sets": summarise_prediction_collapse(ranks),
    }
    for label, values in ranks.items():
        summary["retrieval_sets"][label]["balanced_topk_accuracy"] = (
            balanced_top_k_from_ranks(values["rank"], true_labels, k)
        )
    (save_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    if save_scores:
        save_window_scores(save_dir, window_meta, pred_embeddings, true_labels, vocab_embeddings)
    return summary


def save_window_scores(
    save_dir: Path,
    window_meta: Sequence[Mapping[str, Any]],
    pred_embeddings: torch.Tensor,
    true_labels: torch.Tensor,
    vocab_embeddings: torch.Tensor,
    chunk_size: int = 4096,
) -> Path:
    """Cosine similarity [windows, vocabulary] (float16) plus the window keys."""
    vocab_norm = F.normalize(vocab_embeddings.float(), p=2, dim=1)
    similarity = np.empty((int(true_labels.shape[0]), vocab_norm.shape[0]), dtype=np.float16)
    for start in range(0, similarity.shape[0], chunk_size):
        pred = F.normalize(pred_embeddings[start:start + chunk_size].float(), p=2, dim=1)
        similarity[start:start + chunk_size] = (pred @ vocab_norm.T).numpy()
    path = Path(save_dir) / SCORES_FILENAME
    np.savez_compressed(
        path,
        similarity=similarity,
        word_index=true_labels.long().numpy(),
        subject=np.array([str(m.get("subject", "")) for m in window_meta]),
        run=np.array([str(m.get("run", "")) for m in window_meta]),
        sequence_id=np.array([int(m.get("segment_idx", -1)) for m in window_meta]),
        position=np.array([int(m.get("position", -1)) for m in window_meta]),
        word=np.array([str(m.get("word", "")) for m in window_meta]),
    )
    return path

"""Checks of the ds004408 word-decoding protocol on the real TextGrids.

Only the word alignment and the split are exercised (no EEG is read), so this
runs in seconds and never touches an EEG cache:

* with the historical behaviour switched back on (pause markers kept, clitics
  kept, threshold split salted with the run seed) the scored test windows match
  the counts logged by the old runs;
* with the current protocol no pause marker reaches the vocabulary, the
  partition is the same for every run seed, and no sequence text is shared
  between partitions.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from omegaconf import OmegaConf

from brainstorm import evaluate_criss_cross_word_classification as evaluator
from brainstorm.data.openneuroEEG_ds004408_word_aligned_dataset import (
    DEFAULT_PAUSE_MARKERS,
    OpenNeuroEEGDs004408WordAlignedDataset,
)

# n_samples_retrieval250 / n_samples_retrieval50 logged by
# results/ds004408_four_way/20260925_121121 for these run seeds.
LEGACY_TEST_COUNTS = {42: (28120, 20045), 44: (21717, 16264)}
JAYALATH_VAL_RUNS = [3, 9, 19]
JAYALATH_TEST_RUNS = [7, 8, 14]


def _dataset(root: str, scratch: str, **kwargs: Any) -> OpenNeuroEEGDs004408WordAlignedDataset:
    return OpenNeuroEEGDs004408WordAlignedDataset(
        data_root=root,
        cache_dir=scratch,
        eeg_sensor_type="eeg",
        allow_missing_word_alignment=False,
        **kwargs,
    )


def _cfg(seed: int, **data: Any):
    base = {"split_group": "sentence", "split_ratios": [0.8, 0.1, 0.1]}
    base.update(data)
    return OmegaConf.create({"seed": seed, "data": base})


def _split_report(dataset: Any, cfg: Any) -> Dict[str, Any]:
    train, val, test, groups = evaluator.assign_no_leak_splits(dataset, cfg)
    vocab, counter = evaluator.build_vocabulary_from_word_datasets([dataset])
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    texts = {
        name: {" ".join(dataset.get_segment_words(idx)) for idx in indices}
        for name, indices in (("train", train), ("val", val), ("test", test))
    }
    test_labels = [
        word_to_idx[word] for idx in test for word in dataset.get_segment_words(idx)
    ]
    return {
        "segments": {"train": len(train), "val": len(val), "test": len(test)},
        "unique_sequences": {name: len(values) for name, values in texts.items()},
        "text_overlap": {
            "train_val": len(texts["train"] & texts["val"]),
            "train_test": len(texts["train"] & texts["test"]),
            "val_test": len(texts["val"] & texts["test"]),
        },
        "test_windows": len(test_labels),
        "test_windows_top250": sum(label < 250 for label in test_labels),
        "test_windows_top50": sum(label < 50 for label in test_labels),
        "test_classes_top250": len({label for label in test_labels if label < 250}),
        "test_classes_top50": len({label for label in test_labels if label < 50}),
        "test_classes_full": len(set(test_labels)),
        "_texts": texts,
    }


def _corpus_report(dataset: Any) -> Dict[str, Any]:
    vocab, counter = evaluator.build_vocabulary_from_word_datasets([dataset])
    subjects = {rec["subject"] for rec in dataset.recordings}
    return {
        "recordings": len(dataset.recordings),
        "subjects": len(subjects),
        "segments": len(dataset),
        "words_in_complete_sequences": int(sum(counter.values())),
        "unique_words": len(vocab),
        "unique_sequences": len(
            {" ".join(dataset.get_segment_words(idx)) for idx in range(len(dataset))}
        ),
        "top_words": counter.most_common(15),
        "pause_markers_in_vocab": sorted(set(DEFAULT_PAUSE_MARKERS) & set(vocab)),
        "token_filter_counts": dict(
            dataset.alignment_report.get("token_filter_counts", {})
        ),
        "top50_token_coverage": sum(counter[w] for w in vocab[:50]) / sum(counter.values()),
        "top250_token_coverage": sum(counter[w] for w in vocab[:250]) / sum(counter.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="./datasets/OpenNeuroEEG_ds004408")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44, 45, 46])
    parser.add_argument("--split-seeds", type=int, nargs="*", default=[42, 43, 44])
    args = parser.parse_args()

    failures: List[str] = []
    report: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as scratch:
        legacy = _dataset(
            args.root, scratch, drop_pause_markers=False, clitic_handling="keep"
        )
        report["legacy_corpus"] = _corpus_report(legacy)
        report["legacy_split"] = {}
        for seed, (expected_250, expected_50) in LEGACY_TEST_COUNTS.items():
            result = _split_report(
                legacy, _cfg(seed, split_method="hash_threshold", split_seed=None)
            )
            result.pop("_texts")
            result["expected_top250"] = expected_250
            result["expected_top50"] = expected_50
            report["legacy_split"][str(seed)] = result
            if (result["test_windows_top250"], result["test_windows_top50"]) != (
                expected_250,
                expected_50,
            ):
                failures.append(
                    f"legacy seed {seed}: scored windows "
                    f"{result['test_windows_top250']}/{result['test_windows_top50']} "
                    f"!= logged {expected_250}/{expected_50}"
                )

        current = _dataset(args.root, scratch)
        report["corpus"] = _corpus_report(current)
        if report["corpus"]["pause_markers_in_vocab"]:
            failures.append(
                f"pause markers in vocabulary: {report['corpus']['pause_markers_in_vocab']}"
            )
        per_subject = Counter()
        for idx in range(len(current)):
            per_subject[current.get_segment_metadata(idx)["subject"]] += 1
        report["corpus"]["segments_per_subject"] = dict(sorted(per_subject.items()))

        report["hash_rank_split"] = {}
        for split_seed in args.split_seeds:
            reference = None
            for seed in args.seeds:
                result = _split_report(
                    current, _cfg(seed, split_method="hash_rank", split_seed=split_seed)
                )
                texts = result.pop("_texts")
                if any(result["text_overlap"].values()):
                    failures.append(f"split_seed {split_seed}: text shared between partitions")
                if reference is None:
                    reference = texts
                    report["hash_rank_split"][str(split_seed)] = result
                elif texts != reference:
                    failures.append(
                        f"split_seed {split_seed}: partition differs for run seed {seed}"
                    )

        runs = _split_report(
            current,
            _cfg(
                42,
                split_method="runs",
                val_runs=JAYALATH_VAL_RUNS,
                test_runs=JAYALATH_TEST_RUNS,
            ),
        )
        runs.pop("_texts")
        report["held_out_run_split"] = runs

    report["failures"] = failures
    text = json.dumps(report, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if failures:
        raise SystemExit("FAILED: " + "; ".join(failures))
    print("All protocol checks passed.")


if __name__ == "__main__":
    main()

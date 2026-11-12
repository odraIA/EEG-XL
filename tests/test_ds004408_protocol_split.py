from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeWordDataset:
    """Every subject hears the same sequences, as in ds004408."""

    def __init__(self, n_subjects: int = 4, n_runs: int = 5, per_run: int = 12):
        self.rows = []
        for subject in range(1, n_subjects + 1):
            for run in range(1, n_runs + 1):
                for segment in range(per_run):
                    self.rows.append({
                        "dataset_name": "fake",
                        "subject": f"sub-{subject:03d}",
                        "session": "",
                        "run": f"{run:02d}",
                        "segment_idx": segment,
                        "text": f"run {run} sequence {segment}",
                    })

    def __len__(self) -> int:
        return len(self.rows)

    def get_segment_words(self, idx: int):
        return self.rows[idx]["text"].split()

    def get_segment_metadata(self, idx: int):
        return dict(self.rows[idx])

    def get_split_group(self, idx: int, group_kind: str = "sentence") -> str:
        return self.rows[idx]["text"]


class ProtocolSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from omegaconf import OmegaConf
            from brainstorm import evaluate_criss_cross_word_classification as evaluator
        except ModuleNotFoundError as exc:
            self.skipTest(f"missing optional dependency: {exc.name}")
        self.OmegaConf = OmegaConf
        self.evaluator = evaluator
        self.dataset = _FakeWordDataset()

    def _cfg(self, seed: int, **data):
        base = {
            "split_group": "sentence",
            "split_ratios": [0.8, 0.1, 0.1],
            "split_method": "hash_rank",
            "split_seed": 42,
        }
        base.update(data)
        return self.OmegaConf.create({"seed": seed, "data": base})

    def _texts(self, cfg):
        train, val, test, _ = self.evaluator.assign_no_leak_splits(self.dataset, cfg)
        return tuple(
            frozenset(self.dataset.rows[idx]["text"] for idx in indices)
            for indices in (train, val, test)
        )

    def test_split_is_identical_across_seeds(self) -> None:
        reference = self._texts(self._cfg(42))
        for seed in (43, 44, 45, 46):
            self.assertEqual(self._texts(self._cfg(seed)), reference)

    def test_no_sequence_text_in_two_partitions(self) -> None:
        train, val, test = self._texts(self._cfg(42))
        self.assertFalse(train & val)
        self.assertFalse(train & test)
        self.assertFalse(val & test)
        self.assertEqual(len(train | val | test), 60)

    def test_rank_split_has_exact_sizes(self) -> None:
        for split_seed in (42, 43, 44):
            train, val, test = self._texts(self._cfg(42, split_seed=split_seed))
            self.assertEqual((len(train), len(val), len(test)), (48, 6, 6))

    def test_split_seed_changes_the_partition(self) -> None:
        self.assertNotEqual(
            self._texts(self._cfg(42, split_seed=42)),
            self._texts(self._cfg(42, split_seed=43)),
        )

    def test_rank_split_ignores_key_order(self) -> None:
        keys = [f"sequence {i}" for i in range(37)]
        forward = self.evaluator.rank_keys_to_splits(keys, [0.8, 0.1, 0.1], 42)
        backward = self.evaluator.rank_keys_to_splits(keys[::-1] + keys, [0.8, 0.1, 0.1], 42)
        self.assertEqual(forward, backward)

    def test_unset_split_seed_reproduces_seeded_threshold_split(self) -> None:
        for seed in (42, 44):
            cfg = self._cfg(seed, split_method="hash_threshold", split_seed=None)
            train, val, test = self._texts(cfg)
            for name, texts in (("train", train), ("val", val), ("test", test)):
                for text in texts:
                    self.assertEqual(
                        self.evaluator.hash_key_to_split(text, [0.8, 0.1, 0.1], seed),
                        name,
                    )

    def test_held_out_run_split(self) -> None:
        cfg = self._cfg(42, split_method="runs", val_runs=[3], test_runs=["04", 5])
        train, val, test, _ = self.evaluator.assign_no_leak_splits(self.dataset, cfg)
        runs = lambda indices: {int(self.dataset.rows[idx]["run"]) for idx in indices}
        self.assertEqual(runs(train), {1, 2})
        self.assertEqual(runs(val), {3})
        self.assertEqual(runs(test), {4, 5})

    def test_split_id_tracks_the_partition_not_the_seed(self) -> None:
        import tempfile

        def split_id(cfg) -> str:
            train, val, test, groups = self.evaluator.assign_no_leak_splits(self.dataset, cfg)
            with tempfile.TemporaryDirectory() as tmp:
                return self.evaluator.write_split_assignment(
                    Path(tmp), self.dataset, cfg,
                    {"train": train, "val": val, "test": test}, groups,
                )["split_id"]

        self.assertEqual(split_id(self._cfg(42)), split_id(self._cfg(46)))
        self.assertNotEqual(split_id(self._cfg(42)), split_id(self._cfg(42, split_seed=43)))


class WindowRankTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import torch
            from brainstorm import evaluate_criss_cross_word_classification as evaluator
            from brainstorm import window_predictions
        except ModuleNotFoundError as exc:
            self.skipTest(f"missing optional dependency: {exc.name}")
        self.torch = torch
        self.evaluator = evaluator
        self.wp = window_predictions
        generator = torch.Generator().manual_seed(0)
        self.vocab = torch.randn(300, 32, generator=generator)
        self.labels = torch.randint(0, 300, (2000,), generator=generator)
        self.pred = self.vocab[self.labels] * 0.4 + torch.randn(2000, 32, generator=generator)

    def test_ranks_reproduce_the_balanced_metric(self) -> None:
        ranks = self.wp.compute_window_ranks(
            self.pred, self.labels, self.vocab, [50, 250, None], k=10, chunk_size=333
        )
        for size in (50, 250):
            expected = self.evaluator.compute_balanced_top_k_accuracy_with_retrieval_set(
                self.pred, self.labels, self.vocab, retrieval_set_size=size, k=10
            )
            observed = self.wp.balanced_top_k_from_ranks(ranks[str(size)]["rank"], self.labels, 10)
            self.assertAlmostEqual(observed, expected, places=6)
            counted = self.evaluator.compute_top_k_accuracy_with_retrieval_set(
                self.pred, self.labels, self.vocab, retrieval_set_size=size, k=10
            )
            self.assertEqual(
                int((ranks[str(size)]["rank"] > 0).sum()),
                counted[f"n_samples_retrieval{size}"],
            )
        expected_full = self.evaluator.compute_balanced_top_k_accuracy(
            self.pred, self.labels, self.vocab, k=10
        )
        observed_full = self.wp.balanced_top_k_from_ranks(ranks["full"]["rank"], self.labels, 10)
        self.assertAlmostEqual(observed_full, expected_full, places=6)

    def test_constant_prediction_is_flagged(self) -> None:
        constant = self.torch.ones(2000, 32)
        ranks = self.wp.compute_window_ranks(constant, self.labels, self.vocab, [50, 250, None])
        summary = self.wp.summarise_prediction_collapse(ranks)
        for label in ("50", "250", "full"):
            self.assertTrue(summary[label]["constant_topk"])
            self.assertEqual(summary[label]["n_distinct_top1"], 1)
        # All 50 classes are present, and a constant top-10 hits exactly 10.
        self.assertEqual(len(set(self.labels[self.labels < 50].tolist())), 50)
        balanced = self.wp.balanced_top_k_from_ranks(ranks["50"]["rank"], self.labels, 10)
        self.assertAlmostEqual(balanced, 0.2, places=6)

        healthy = self.wp.compute_window_ranks(self.pred, self.labels, self.vocab, [50])
        self.assertFalse(self.wp.summarise_prediction_collapse(healthy)["50"]["constant_topk"])

    def test_prediction_file_round_trip(self) -> None:
        import tempfile
        import pandas as pd

        meta = [
            {"subject": f"sub-{i % 3:03d}", "run": "01", "segment_idx": i // 50,
             "position": i % 50, "word": f"w{int(label)}"}
            for i, label in enumerate(self.labels.tolist())
        ]
        with tempfile.TemporaryDirectory() as tmp:
            summary = self.wp.save_window_predictions(
                Path(tmp), meta, self.pred, self.labels, self.vocab, [50, 250], k=10
            )
            frame = pd.read_csv(Path(tmp) / self.wp.PREDICTIONS_FILENAME)
        self.assertEqual(len(frame), 2000)
        for column in ("subject", "run", "sequence_id", "position", "word",
                       "rank_50", "rank_250", "rank_full", "split_id"):
            self.assertIn(column, frame.columns)
        scored = frame[frame["rank_250"] > 0]
        recomputed = (scored["rank_250"] <= 10).groupby(scored["word_index"]).mean().mean()
        self.assertAlmostEqual(
            recomputed, summary["retrieval_sets"]["250"]["balanced_topk_accuracy"], places=6
        )


if __name__ == "__main__":
    unittest.main()

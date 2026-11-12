from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0
xmax = 2
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2
        intervals: size = 2
        intervals [1]:
            xmin = 0.75
            xmax = 1.20
            text = "Hello"
        intervals [2]:
            xmin = 1.20
            xmax = 1.70
            text = "world"
    item [2]:
        class = "IntervalTier"
        name = "phonemes"
        xmin = 0
        xmax = 2
        intervals: size = 2
        intervals [1]:
            xmin = 0.75
            xmax = 1.20
            text = "HH AH"
        intervals [2]:
            xmin = 1.20
            xmax = 1.70
            text = "W ERLD"
'''

# Word tier as the forced aligner writes it: "sil"/"sp" pause labels and
# clitics split off into their own zero-gap interval.
TEXTGRID_PAUSES = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0
xmax = 9
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 9
        intervals: size = 10
        intervals [1]:
            xmin = 0.0
            xmax = 0.8
            text = "sil"
        intervals [2]:
            xmin = 0.8
            xmax = 1.2
            text = "THE"
        intervals [3]:
            xmin = 1.2
            xmax = 1.6
            text = "BOY"
        intervals [4]:
            xmin = 1.6
            xmax = 1.7
            text = "S"
        intervals [5]:
            xmin = 1.7
            xmax = 2.4
            text = "sp"
        intervals [6]:
            xmin = 2.4
            xmax = 2.8
            text = "I"
        intervals [7]:
            xmin = 2.8
            xmax = 3.3
            text = "sp"
        intervals [8]:
            xmin = 3.3
            xmax = 3.5
            text = "LL"
        intervals [9]:
            xmin = 3.5
            xmax = 4.0
            text = "DON"
        intervals [10]:
            xmin = 4.0
            xmax = 4.1
            text = "T"
'''


class Ds004408WordAlignmentTests(unittest.TestCase):
    @staticmethod
    def _make_subject(root: Path, subject: str) -> None:
        eeg_dir = root / subject / "eeg"
        eeg_dir.mkdir(parents=True, exist_ok=True)
        (eeg_dir / f"{subject}_task-listening_run-01_eeg.vhdr").touch()

    def _dataset(self, root: Path, **overrides):
        try:
            from brainstorm.data.openneuroEEG_ds004408_word_aligned_dataset import (
                OpenNeuroEEGDs004408WordAlignedDataset,
            )
        except ModuleNotFoundError as exc:
            self.skipTest(f"missing optional dependency: {exc.name}")
        kwargs = dict(
            data_root=str(root),
            cache_dir=str(root / "cache"),
            words_per_segment=2,
            subsegment_duration=1.0,
            segment_length=2.0,
            window_onset_offset=-0.5,
            target_sfreq=10.0,
            max_channel_dim=128,
            eeg_sensor_type="eeg",
        )
        kwargs.update(overrides)
        return OpenNeuroEEGDs004408WordAlignedDataset(**kwargs)

    def _pause_dataset(self, root: Path, **overrides):
        self._make_subject(root, "sub-001")
        (root / "stimuli").mkdir()
        (root / "stimuli" / "audio01.TextGrid").write_text(
            TEXTGRID_PAUSES, encoding="utf-8"
        )
        return self._dataset(root, **overrides)

    @staticmethod
    def _all_words(dataset) -> list:
        return [
            word
            for idx in range(len(dataset))
            for word in dataset.get_segment_words(idx)
        ]

    def test_no_pause_marker_reaches_the_vocabulary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._pause_dataset(Path(tmp))
            words = self._all_words(dataset)
            self.assertEqual(words, ["the", "boy's", "i'll", "don't"])
            self.assertFalse({"sp", "sil", "spn"} & set(words))
            counts = dataset.alignment_report["token_filter_counts"]
            self.assertEqual(counts["pause_markers_dropped"], 3)
            self.assertEqual(counts["clitics_merged"], 3)

    def test_merged_clitic_keeps_host_onset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._pause_dataset(Path(tmp))
            events = [e for groups in dataset.word_groups for g in groups for e in g]
            boy = next(e for e in events if e["word"] == "boy's")
            self.assertAlmostEqual(boy["onset"], 1.2)
            self.assertAlmostEqual(boy["duration"], 0.5)

    def test_clitics_can_be_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._pause_dataset(Path(tmp), clitic_handling="drop")
            self.assertEqual(self._all_words(dataset), ["the", "boy", "i", "don"])

    def test_legacy_token_stream_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._pause_dataset(
                Path(tmp), drop_pause_markers=False, clitic_handling="keep"
            )
            # The leading "sil" starts before the first full window and the
            # trailing "t" does not complete a two-word group.
            self.assertEqual(
                self._all_words(dataset),
                ["the", "boy", "s", "sp", "i", "sp", "ll", "don"],
            )

    def test_word_tier_excludes_phonemes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_subject(root, "sub-001")
            (root / "stimuli").mkdir()
            (root / "stimuli" / "audio01.TextGrid").write_text(TEXTGRID, encoding="utf-8")
            dataset = self._dataset(root)
            self.assertEqual(dataset.get_segment_words(0), ["hello", "world"])
            self.assertEqual(
                set(dataset.alignment_report["textgrid_word_tiers"].values()),
                {"words"},
            )

    def test_sentence_split_key_is_shared_across_subjects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_subject(root, "sub-001")
            self._make_subject(root, "sub-002")
            (root / "stimuli").mkdir()
            (root / "stimuli" / "audio01.TextGrid").write_text(TEXTGRID, encoding="utf-8")
            dataset = self._dataset(root)
            keys = {dataset.get_split_group(idx, "sentence") for idx in range(len(dataset))}
            self.assertEqual(keys, {"hello world"})


if __name__ == "__main__":
    unittest.main()

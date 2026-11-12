"""MEG-XL-compatible word-aligned loader for OpenNeuro ds004408 EEG.

The release stores one TextGrid per audio fragment. Each TextGrid contains both
word and phoneme tiers, so this loader deliberately selects the word tier instead
of treating every TextGrid interval as a word label.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import mne
import numpy as np
import pandas as pd

from .eeg_word_aligned_dataset import (
    _TEXTGRID_INTERVAL_RE,
    _tokenize_text,
    OpenNeuroEEGWordAlignedDataset,
)


DATASET_ID = "ds004408"
DATASET_NAME = "openneuroEEG_ds004408"
TASK_MODE = "listening"
DEFAULT_TASKS: List[str] = ["listening"]
DEFAULT_WORD_TIER_NAMES: Tuple[str, ...] = ("word", "words")
DEFAULT_MONTAGE = "biosemi128"
CACHE_VERSION = "ds004408_word_aligned_v3"
LEGACY_CACHE_VERSION = "ds004408_word_aligned_v2"
# Forced-aligner non-speech labels found in the word tier ("sp" between words,
# "sil" at the edges of each audio file). They are not words.
DEFAULT_PAUSE_MARKERS: Tuple[str, ...] = ("sp", "sil", "spn")
# The aligner transcript splits clitics into their own zero-gap interval
# ("BOY" + "S", "DON" + "T", "I" + "LL"). Every occurrence of these tokens in
# the 20 TextGrids is such a clitic.
DEFAULT_CLITIC_TOKENS: Tuple[str, ...] = ("s", "t", "ll", "ve", "d", "re", "m")
CLITIC_HANDLING_MODES: Tuple[str, ...] = ("merge", "drop", "keep")
DEFAULT_VAL_SUBJECTS: List[str] = []
DEFAULT_VAL_SESSIONS: List[str] = []

_TEXTGRID_ITEM_RE = re.compile(
    r"(?ms)^\s*item\s*\[(?P<index>\d+)\]\s*:\s*"
    r"(?P<body>.*?)(?=^\s*item\s*\[\d+\]\s*:|\Z)"
)
_TEXTGRID_NAME_RE = re.compile(
    r'(?m)^\s*name\s*=\s*"(?P<name>(?:""|[^"])*)"\s*$'
)


def _normalise_tier_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _sensor_type_id(value: str) -> int:
    aliases = {
        "grad": 0,
        "gradiometer": 0,
        "mag": 1,
        "meg": 1,
        "magnetometer": 1,
        "eeg": 2,
    }
    key = str(value).strip().lower()
    if key not in aliases:
        raise ValueError(
            f"Unknown eeg_sensor_type {value!r}; expected one of {sorted(aliases)}"
        )
    return aliases[key]


class OpenNeuroEEGDs004408WordAlignedDataset(OpenNeuroEEGWordAlignedDataset):
    """Expose ds004408 as consecutive word-onset-aligned EEG windows.

    The wrapper selects only the word tier, applies BioSemi-128 geometry,
    optionally removes channels marked bad, and supports reusing MEG-XL's
    gradiometer sensor-type embedding as in the Weissbart/Alice transfer setup.
    """

    def __init__(
        self,
        data_root: str,
        segment_length: float = 150.0,
        subsegment_duration: float = 3.0,
        words_per_segment: int = 50,
        window_onset_offset: float = -0.5,
        cache_dir: str = "./data/cache/ds004408_word_aligned_v3",
        subjects: Optional[Sequence[str]] = None,
        sessions: Optional[Sequence[str]] = None,
        tasks: Optional[Sequence[str]] = None,
        l_freq: float = 0.1,
        h_freq: float = 40.0,
        target_sfreq: float = 50.0,
        channel_filter=None,
        max_channel_dim: Optional[int] = 128,
        baseline_duration: float = 0.5,
        clip_range: tuple = (-5, 5),
        tokenizer_name: str = "biocodec",
        allow_missing_word_alignment: bool = False,
        dataset_name: str = DATASET_NAME,
        task_mode: str = TASK_MODE,
        word_tier_names: Optional[Sequence[str]] = None,
        montage_name: str = DEFAULT_MONTAGE,
        drop_bad_channels: bool = True,
        eeg_sensor_type: str = "grad",
        cache_version: str = CACHE_VERSION,
        drop_pause_markers: bool = True,
        pause_markers: Optional[Sequence[str]] = None,
        clitic_handling: str = "merge",
        clitic_tokens: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> None:
        if clitic_handling not in CLITIC_HANDLING_MODES:
            raise ValueError(
                f"clitic_handling must be one of {CLITIC_HANDLING_MODES}; "
                f"got {clitic_handling!r}"
            )
        self.drop_pause_markers = bool(drop_pause_markers)
        self.pause_markers = frozenset(
            str(marker).strip().lower()
            for marker in (pause_markers or DEFAULT_PAUSE_MARKERS)
        )
        self.clitic_handling = str(clitic_handling)
        self.clitic_tokens = frozenset(
            str(token).strip().lower()
            for token in (clitic_tokens or DEFAULT_CLITIC_TOKENS)
        )
        self.word_tier_names = tuple(word_tier_names or DEFAULT_WORD_TIER_NAMES)
        self.montage_name = str(montage_name)
        self.drop_bad_channels = bool(drop_bad_channels)
        self.eeg_sensor_type = str(eeg_sensor_type)
        self.eeg_sensor_type_id = _sensor_type_id(eeg_sensor_type)
        self.cache_version = str(cache_version)
        self._sensor_type_caches_ready: set[Path] = set()

        super().__init__(
            data_root=data_root,
            dataset_name=dataset_name,
            task_mode=task_mode,
            segment_length=segment_length,
            subsegment_duration=subsegment_duration,
            words_per_segment=words_per_segment,
            window_onset_offset=window_onset_offset,
            cache_dir=cache_dir,
            subjects=list(subjects) if subjects is not None else None,
            sessions=list(sessions) if sessions is not None else None,
            tasks=list(tasks) if tasks is not None else list(DEFAULT_TASKS),
            l_freq=l_freq,
            h_freq=h_freq,
            target_sfreq=target_sfreq,
            channel_filter=channel_filter,
            max_channel_dim=max_channel_dim,
            baseline_duration=baseline_duration,
            clip_range=clip_range,
            tokenizer_name=tokenizer_name,
            allow_missing_word_alignment=allow_missing_word_alignment,
            **kwargs,
        )

    def _cache_path(self, subject: str, session: str, task: str, run: str) -> Path:
        base_path = super()._cache_path(subject, session, task, run)
        identity = {
            "cache_version": self.cache_version,
            "word_tier_names": list(self.word_tier_names),
            "montage_name": self.montage_name,
            "drop_bad_channels": self.drop_bad_channels,
            "eeg_sensor_type_id": self.eeg_sensor_type_id,
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode("utf-8")
        ).hexdigest()[:10]
        return base_path.with_name(f"{base_path.stem}_{self.cache_version}_{digest}.h5")

    def _select_word_tier(
        self, textgrid_path: Path, text: str
    ) -> Tuple[str, List[re.Match[str]]]:
        tiers: List[Tuple[str, List[re.Match[str]]]] = []
        for item_match in _TEXTGRID_ITEM_RE.finditer(text):
            body = item_match.group("body")
            name_match = _TEXTGRID_NAME_RE.search(body)
            if name_match is None:
                continue
            name = name_match.group("name").replace('""', '"').strip()
            intervals = list(_TEXTGRID_INTERVAL_RE.finditer(body))
            if intervals:
                tiers.append((name, intervals))

        if not tiers:
            flat_intervals = list(_TEXTGRID_INTERVAL_RE.finditer(text))
            if flat_intervals:
                return "flat", flat_intervals
            raise ValueError(f"No interval tiers found in {textgrid_path}")

        preferred = {_normalise_tier_name(name) for name in self.word_tier_names}
        for name, intervals in tiers:
            if _normalise_tier_name(name) in preferred:
                return name, intervals
        for name, intervals in tiers:
            if "word" in _normalise_tier_name(name):
                return name, intervals

        if len(tiers) == 1:
            warnings.warn(
                f"Using the only interval tier {tiers[0][0]!r} in {textgrid_path}; "
                f"configured word tiers are {self.word_tier_names}.",
                RuntimeWarning,
            )
            return tiers[0]

        available = [name for name, _intervals in tiers]
        raise ValueError(
            f"Could not identify a word tier in {textgrid_path}. "
            f"Configured={self.word_tier_names}; available={available}."
        )

    def _build_textgrid_word_events(self, rec: Dict[str, Any]) -> List[Dict[str, Any]]:
        textgrid_path = self._find_textgrid(rec)
        if textgrid_path is None:
            return []
        if not textgrid_path.exists():
            raise FileNotFoundError(
                f"TextGrid sidecar exists but is not materialized: {textgrid_path}. "
                "Run scripts/clone_openneuro_ds004408.sh first."
            )
        if textgrid_path.stat().st_size == 0:
            raise ValueError(f"TextGrid sidecar is empty: {textgrid_path}")

        audio_onset = 0.0
        events_frame = self._read_events(rec)
        if events_frame is not None and "onset" in events_frame.columns and len(events_frame):
            onsets = pd.to_numeric(events_frame["onset"], errors="coerce").dropna()
            if len(onsets):
                audio_onset = float(onsets.min())

        text = textgrid_path.read_text(encoding="utf-8", errors="replace")
        tier_name, interval_matches = self._select_word_tier(textgrid_path, text)
        self.alignment_report.setdefault("textgrid_word_tiers", {})[
            str(textgrid_path)
        ] = tier_name

        counts = self.alignment_report.setdefault(
            "token_filter_counts",
            {
                "pause_markers_dropped": 0,
                "clitics_merged": 0,
                "clitics_dropped": 0,
                "clitics_without_host": 0,
            },
        )
        # (word, onset, duration) in tier order; windows are built afterwards
        # so that a merged clitic keeps the onset of its host word.
        tokens_in_order: List[List[Any]] = []
        for match in interval_matches:
            tokens = _tokenize_text(match.group("text"))
            if not tokens:
                continue
            xmin = float(match.group("xmin"))
            xmax = float(match.group("xmax"))
            duration = max(0.0, xmax - xmin)
            token_duration = duration / len(tokens) if duration > 0 else 0.0
            for token_idx, word in enumerate(tokens):
                if self.drop_pause_markers and word in self.pause_markers:
                    counts["pause_markers_dropped"] += 1
                    continue
                onset = audio_onset + xmin + token_idx * token_duration
                if self.clitic_handling != "keep" and word in self.clitic_tokens:
                    if self.clitic_handling == "drop":
                        counts["clitics_dropped"] += 1
                        continue
                    if tokens_in_order:
                        host = tokens_in_order[-1]
                        host[0] = f"{host[0]}'{word}"
                        host[2] = max(host[2], onset + token_duration - host[1])
                        counts["clitics_merged"] += 1
                    else:
                        counts["clitics_without_host"] += 1
                    continue
                tokens_in_order.append([word, onset, token_duration])

        events: List[Dict[str, Any]] = [
            self._word_event(word, onset, duration, rec)
            for word, onset, duration in tokens_in_order
        ]
        events.sort(key=lambda item: item["window_start"])
        if not events:
            raise ValueError(
                f"Selected tier {tier_name!r} contains no parseable words: {textgrid_path}"
            )
        return events

    @staticmethod
    def _channels_tsv_path(raw_path: Path) -> Path:
        base = raw_path.name.rsplit("_eeg.", 1)[0]
        return raw_path.with_name(f"{base}_channels.tsv")

    def _read_bad_channels(self, raw_path: Path) -> List[str]:
        channels_path = self._channels_tsv_path(raw_path)
        if not channels_path.exists():
            return []
        frame = pd.read_csv(channels_path, sep="\t")
        if "name" not in frame.columns or "status" not in frame.columns:
            return []
        bad_mask = frame["status"].astype(str).str.strip().str.lower().eq("bad")
        return frame.loc[bad_mask, "name"].astype(str).tolist()

    def _read_raw(self, raw_path: Path) -> mne.io.BaseRaw:
        raw = super()._read_raw(raw_path)
        try:
            montage = mne.channels.make_standard_montage(self.montage_name)
            raw.set_montage(
                montage,
                match_case=True,
                on_missing="raise",
                verbose=False,
            )
        except Exception as exc:
            raise ValueError(
                f"Could not apply montage {self.montage_name!r} to {raw_path}: {exc}"
            ) from exc

        if self.drop_bad_channels:
            bad_channels = [
                channel for channel in self._read_bad_channels(raw_path)
                if channel in raw.ch_names
            ]
            if bad_channels:
                raw.drop_channels(bad_channels)
        return raw

    def _stamp_cache_file(self, h5_file: h5py.File) -> None:
        h5_file["sensor_types"][...] = self.eeg_sensor_type_id
        h5_file.attrs["ds004408_cache_version"] = self.cache_version
        h5_file.attrs["ds004408_word_tiers"] = json.dumps(self.word_tier_names)
        h5_file.attrs["ds004408_montage"] = self.montage_name
        h5_file.attrs["ds004408_drop_bad_channels"] = int(self.drop_bad_channels)
        h5_file.attrs["ds004408_eeg_sensor_type"] = self.eeg_sensor_type

    def _ensure_cache(self, rec: Dict[str, Any]) -> Path:
        cache_path = super()._ensure_cache(rec)
        if cache_path in self._sensor_type_caches_ready:
            return cache_path
        # Read-only on purpose. This used to reopen the file for writing in
        # every loader worker of every run, and files were left truncated.
        with h5py.File(cache_path, "r") as h5_file:
            sensor_types = np.asarray(h5_file["sensor_types"])
        if not np.all(sensor_types == self.eeg_sensor_type_id):
            # Built but never stamped by an interrupted run of the old code.
            cache_path.unlink(missing_ok=True)
            cache_path = super()._ensure_cache(rec)
        self._sensor_type_caches_ready.add(cache_path)
        return cache_path


OpenNeuroEEG_ds004408_WordAlignedDataset = OpenNeuroEEGDs004408WordAlignedDataset
OpenNeuroEEGDS004408WordAlignedDataset = OpenNeuroEEGDs004408WordAlignedDataset

__all__ = [
    "DATASET_ID",
    "DATASET_NAME",
    "TASK_MODE",
    "DEFAULT_TASKS",
    "DEFAULT_WORD_TIER_NAMES",
    "DEFAULT_MONTAGE",
    "CACHE_VERSION",
    "LEGACY_CACHE_VERSION",
    "DEFAULT_PAUSE_MARKERS",
    "DEFAULT_CLITIC_TOKENS",
    "DEFAULT_VAL_SUBJECTS",
    "DEFAULT_VAL_SESSIONS",
    "OpenNeuroEEGDs004408WordAlignedDataset",
    "OpenNeuroEEG_ds004408_WordAlignedDataset",
    "OpenNeuroEEGDS004408WordAlignedDataset",
]

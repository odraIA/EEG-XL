"""Verify the preprocessed ds004408 EEG cache before queuing runs.

Every cache file is opened and read to the end, so a truncated file (the
"truncated file: eof = ..., stored_eof = ..." error of h5py) is found here and
not hours into a training run. Leftover ``.tmp`` and ``.lock`` files of killed
builds are reported too. With ``--summary`` the files the word alignment
expects are also checked for existence.

Nothing is changed unless ``--delete`` is given, which removes the damaged and
leftover files; the next ``prepare_ds004408_word_aligned.py --warm-cache`` (or
``run_ds004408_protocol_blocks.py --rewarm-cache``) rebuilds them from the raw
recordings. Run it while no training is using the cache.

  python scripts/check_ds004408_cache.py --cache-dir ./data/cache/ds004408_word_aligned_v3
  python scripts/check_ds004408_cache.py --cache-dir ./data/cache/ds004408_word_aligned_v3 \\
      --summary results/ds004408_protocol_matched/20261006/word_aligned/summary.json --delete

Exit status: 0 when every file is intact (or, with --delete, was removed), 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import h5py
import numpy as np

REQUIRED_DATASETS = ("data", "sensor_xyzdir", "sensor_types", "channel_names")
READ_BLOCK_SAMPLES = 50_000


def cache_file_problem(path: Path) -> Optional[str]:
    """Return what is wrong with one cache file, or None when it is intact."""
    try:
        with h5py.File(path, "r") as h5_file:
            missing = [name for name in REQUIRED_DATASETS if name not in h5_file]
            if missing:
                return f"missing datasets {missing}"
            data = h5_file["data"]
            n_channels, n_samples = data.shape
            if n_channels == 0 or n_samples == 0:
                return f"empty data {data.shape}"
            for name in ("n_channels", "n_samples"):
                if name not in h5_file.attrs:
                    return f"missing attribute {name}"
            if (int(h5_file.attrs["n_channels"]), int(h5_file.attrs["n_samples"])) != data.shape:
                return f"data shape {data.shape} does not match the stored attributes"
            for name in ("sensor_xyzdir", "sensor_types", "channel_names"):
                if h5_file[name].shape[0] != n_channels:
                    return f"{name} has {h5_file[name].shape[0]} rows for {n_channels} channels"
                np.asarray(h5_file[name])
            for start in range(0, n_samples, READ_BLOCK_SAMPLES):
                block = data[:, start:start + READ_BLOCK_SAMPLES]
                if not np.isfinite(block).all():
                    return f"non-finite values near sample {start}"
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=Path("./data/cache/ds004408_word_aligned_v3"))
    parser.add_argument("--summary", type=Path, action="append", default=[],
                        help="summary.json written by prepare_ds004408_word_aligned.py --warm-cache; "
                             "its cache files must exist. Can be repeated.")
    parser.add_argument("--delete", action="store_true",
                        help="Remove damaged files and leftover .tmp/.lock files.")
    args = parser.parse_args()

    if not args.cache_dir.is_dir():
        parser.error(f"Cache directory not found: {args.cache_dir}")

    files = sorted(args.cache_dir.rglob("*.h5"))
    leftovers = sorted(
        path for pattern in ("*.tmp", "*.lock") for path in args.cache_dir.rglob(pattern)
    )
    damaged: List[Path] = []
    for position, path in enumerate(files, start=1):
        problem = cache_file_problem(path)
        if problem is not None:
            damaged.append(path)
            print(f"DAMAGED  {path}\n         {problem}", flush=True)
        elif position % 50 == 0:
            print(f"  {position}/{len(files)} checked", flush=True)
    for path in leftovers:
        print(f"LEFTOVER {path}", flush=True)

    expected: List[Path] = []
    for summary_path in args.summary:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected += [Path(name) for name in summary.get("cache_files", [])]
    absent = sorted({path for path in expected if not path.exists()})
    for path in absent:
        print(f"MISSING  {path}", flush=True)

    removed = 0
    if args.delete:
        for path in damaged + leftovers:
            path.unlink(missing_ok=True)
            removed += 1

    print(
        f"{len(files)} cache files: {len(files) - len(damaged)} intact, {len(damaged)} damaged, "
        f"{len(leftovers)} leftover .tmp/.lock"
        + (f", {len(absent)} of {len(set(expected))} expected files missing" if args.summary else "")
        + (f"; removed {removed}" if args.delete else "")
    )
    if damaged or leftovers or absent:
        if args.delete:
            print("Rebuild the removed and missing files by warming the cache again.")
        else:
            print("Re-run with --delete, then warm the cache again.")
    sys.exit(0 if args.delete or not (damaged or leftovers or absent) else 1)


if __name__ == "__main__":
    main()

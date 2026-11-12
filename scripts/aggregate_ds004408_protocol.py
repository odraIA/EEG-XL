"""Aggregate the protocol-matched ds004408 runs from their per-window predictions.

Reads every run under results/ds004408_protocol_matched/<run_id>/runs and writes,
next to them:

  runs_long.csv             one row per run and retrieval set
  per_subject.csv           one row per run, subject and retrieval set
  summary_by_condition.csv  mean, s.d. and SEM over seeds
  paired_differences.csv    per-seed differences between conditions
  figure3_data_efficiency_50.{pdf,png}, figure6_data_efficiency_250.{pdf,png}
  RESULTS.md

Two aggregations of balanced top-10 accuracy are reported:
  pooled       macro average over words, all test windows pooled (MEG-XL);
  per-subject  the same within each subject, then mean and SEM over subjects
               (d'Ascoli et al.).
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

K = 10
NEAR_COLLAPSE_SETS = 20
RETRIEVALS = ["50", "250", "full"]
ORDER = [
    "random_init", "dascoli_supervised",
    "eeg_from_scratch", "megxl_direct", "megxl_direct_grad",
    "megxl_eeg2", "megxl_eeg1",
]
DISPLAY = {
    "random_init": "Random init",
    "dascoli_supervised": "d'Ascoli et al. model, supervised (this protocol)",
    "eeg_from_scratch": "EEG curriculum (from scratch)",
    "megxl_direct": "MEG-XL, no EEG pre-training",
    "megxl_direct_grad": "MEG-XL, no EEG pre-training (channels as gradiometers)",
    "megxl_eeg2": "MEG-XL -> EEG curriculum",
    "megxl_eeg1": "MEG-XL -> EEG curriculum (mag row; replicate)",
}
# Replicates and controls that are tabulated but left out of the figures.
NOT_PLOTTED = {"megxl_eeg1", "megxl_direct_grad"}
COLORS = {
    "random_init": "#6f6f6f",
    "dascoli_supervised": "#66ccee",
    "eeg_from_scratch": "#4477aa",
    "megxl_direct": "#ee6677",
    "megxl_eeg2": "#228833",
    "megxl_eeg1": "#ccbb44",
    "megxl_direct_grad": "#aa3377",
}
BLOCK_TITLES = {
    "A": "A. 100% of the training data, primary split",
    "B": "B. 13% of the training data, primary split",
    "C": "C. Data-efficiency curve, primary split",
    "D": "D. Split robustness, 100% of the training data",
}

# Published reference values (balanced top-10 accuracy, %).
MEGXL_REFERENCE = [
    ("50 words, 13%", "47.0 ± 0.9", "54.9 ± 0.5", "57.3 ± 0.4"),
    ("50 words, 100%", "46.4 ± 1.3", "61.2 ± 0.4", "63.0 ± 0.4"),
    ("250 words, 13%", "16.8 ± 0.4", "19.7 ± 0.3", "19.8 ± 0.4"),
    ("250 words, 100%", "16.8 ± 1.7", "25.4 ± 0.1", "25.4 ± 0.3"),
]


def balanced_accuracy(frame: pd.DataFrame, rank_column: str) -> Dict[str, float]:
    scored = frame[frame[rank_column] > 0]
    if scored.empty:
        return {"balanced": np.nan, "accuracy": np.nan, "n_windows": 0, "n_classes": 0}
    hits = scored[rank_column] <= K
    per_class = hits.groupby(scored["word_index"]).mean()
    return {
        "balanced": float(per_class.mean()),
        "accuracy": float(hits.mean()),
        "n_windows": int(len(scored)),
        "n_classes": int(len(per_class)),
    }


def load_run(run_dir: Path) -> Optional[Dict[str, Any]]:
    predictions = run_dir / "test_predictions.csv.gz"
    if not predictions.exists() or not (run_dir / "final_results.json").exists():
        return None
    block, label, split, pct, seed = run_dir.parts[-5:]
    frame = pd.read_csv(predictions, dtype={"subject": str, "run": str, "word": str})
    summary = json.loads((run_dir / "test_predictions_summary.json").read_text())
    split_info = json.loads((run_dir / "split_assignment.json").read_text())
    history = run_dir / "epoch_metrics.csv"
    epochs = best_epoch = np.nan
    if history.exists():
        epoch_frame = pd.read_csv(history)
        epochs = int(len(epoch_frame))
        if "val/best_epoch" in epoch_frame:
            best_epoch = int(epoch_frame["val/best_epoch"].iloc[-1])
    sets = summary["retrieval_sets"]
    return {
        "frame": frame,
        "meta": {
            "block": block,
            "condition": label,
            "split": split,
            "split_id": split_info["split_id"],
            "train_pct": float(pct.removeprefix("pct")),
            "seed": int(seed.removeprefix("seed")),
            "epochs_run": epochs,
            "best_val_epoch": best_epoch,
            "vocab_size": summary["vocab_size"],
            # Collapsed: the same top-10 for every window, which puts balanced
            # accuracy exactly at chance when every class is present.
            "collapsed": bool(sets["50"]["constant_topk"] and sets["250"]["constant_topk"]),
            # Near-collapsed: a handful of distinct top-10 lists over ~16k windows.
            "near_collapsed": bool(sets["250"]["n_distinct_topk_sets"] <= NEAR_COLLAPSE_SETS),
            "distinct_top10_sets_50": sets["50"]["n_distinct_topk_sets"],
            "distinct_top10_sets_250": sets["250"]["n_distinct_topk_sets"],
            "run_dir": str(run_dir),
        },
    }


def collect(runs_root: Path, include_smoke: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_rows: List[Dict[str, Any]] = []
    subject_rows: List[Dict[str, Any]] = []
    for results in sorted(runs_root.glob("*/*/*/pct*/seed*/final_results.json")):
        run = load_run(results.parent)
        if run is None or (run["meta"]["block"] == "smoke" and not include_smoke):
            continue
        frame, meta = run["frame"], run["meta"]
        for retrieval in RETRIEVALS:
            column = f"rank_{retrieval}"
            pooled = balanced_accuracy(frame, column)
            per_subject = []
            for subject, subject_frame in frame.groupby("subject"):
                values = balanced_accuracy(subject_frame, column)
                per_subject.append(values["balanced"])
                subject_rows.append({
                    **{k: meta[k] for k in ("block", "condition", "split", "train_pct", "seed")},
                    "retrieval": retrieval, "subject": subject,
                    "balanced_top10": values["balanced"], "top10": values["accuracy"],
                    "n_windows": values["n_windows"], "n_classes": values["n_classes"],
                })
            per_subject_array = np.asarray(per_subject, dtype=float)
            size = meta["vocab_size"] if retrieval == "full" else int(retrieval)
            run_rows.append({
                **meta, "retrieval": retrieval, "retrieval_size": size,
                "chance": K / size,
                "pooled_balanced_top10": pooled["balanced"],
                "pooled_top10": pooled["accuracy"],
                "subject_mean_balanced_top10": float(np.nanmean(per_subject_array)),
                "subject_sem_balanced_top10": float(
                    np.nanstd(per_subject_array, ddof=1) / np.sqrt(len(per_subject_array))
                ) if len(per_subject_array) > 1 else np.nan,
                "n_subjects": int(len(per_subject_array)),
                "n_windows": pooled["n_windows"], "n_classes": pooled["n_classes"],
            })
    return pd.DataFrame(run_rows), pd.DataFrame(subject_rows)


GROUP = ["block", "split", "train_pct", "condition", "retrieval"]


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    def stats(group: pd.DataFrame) -> pd.Series:
        out: Dict[str, Any] = {
            "n_seeds": len(group),
            "seeds": " ".join(str(s) for s in sorted(group["seed"])),
            "n_collapsed": int((group["collapsed"] | group["near_collapsed"]).sum()),
            "n_windows": int(group["n_windows"].iloc[0]),
            "n_classes": int(group["n_classes"].iloc[0]),
            "chance": float(group["chance"].iloc[0]),
        }
        for name, column in (
            ("pooled", "pooled_balanced_top10"), ("subject", "subject_mean_balanced_top10"),
        ):
            values = group[column].to_numpy(dtype=float)
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            out[f"{name}_mean"] = float(np.mean(values))
            out[f"{name}_sd"] = sd
            out[f"{name}_sem"] = sd / np.sqrt(len(values)) if len(values) > 1 else np.nan
        # Mean over seeds of the across-subject SEM (the d'Ascoli error bar).
        out["subject_sem_across_subjects"] = float(group["subject_sem_balanced_top10"].mean())
        return pd.Series(out)

    return runs.groupby(GROUP, sort=False).apply(stats, include_groups=False).reset_index()


def paired_differences(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in runs.groupby(["block", "split", "train_pct", "retrieval"], sort=False):
        present = [c for c in ORDER if c in set(group["condition"])]
        for first, second in combinations(present, 2):
            a = group[group["condition"] == first].set_index("seed")
            b = group[group["condition"] == second].set_index("seed")
            for seed in sorted(set(a.index) & set(b.index)):
                for metric, column in (
                    ("pooled", "pooled_balanced_top10"),
                    ("subject_mean", "subject_mean_balanced_top10"),
                ):
                    rows.append({
                        **dict(zip(["block", "split", "train_pct", "retrieval"], keys)),
                        "condition_a": second, "condition_b": first, "seed": seed,
                        "metric": metric,
                        "difference_a_minus_b": float(b.loc[seed, column] - a.loc[seed, column]),
                    })
    return pd.DataFrame(rows)


def pct(value: float, digits: int = 1) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.{digits}f}"


def table(headers: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def block_table(summary: pd.DataFrame) -> str:
    rows = []
    summary = summary.assign(
        _order=summary["condition"].map({c: i for i, c in enumerate(ORDER)})
    ).sort_values(["split", "train_pct", "_order"])
    for (split, train_pct, condition), group in summary.groupby(
        ["split", "train_pct", "condition"], sort=False
    ):
        row = [split, f"{100 * train_pct:g}%", condition]
        by = group.set_index("retrieval")
        row.append(f"{int(by['n_seeds'].iloc[0])}")
        for retrieval in RETRIEVALS:
            if retrieval not in by.index:
                row += ["–", "–"]
                continue
            r = by.loc[retrieval]
            row.append(f"{pct(r.pooled_mean)} ({pct(r.pooled_sd)}; {pct(r.pooled_sem)})")
            row.append(
                f"{pct(r.subject_mean)} ({pct(r.subject_sd)}; {pct(r.subject_sem)}) "
                f"[{pct(r.subject_sem_across_subjects)}]"
            )
        row.append(f"{int(by['n_collapsed'].iloc[0])}")
        rows.append(row)
    headers = ["split", "data", "condition", "seeds"]
    for retrieval in RETRIEVALS:
        headers += [f"{retrieval}: pooled", f"{retrieval}: per-subject"]
    headers.append("collapsed or near")
    return table(headers, rows)


def paired_table(paired: pd.DataFrame, block: str) -> str:
    subset = paired[(paired["block"] == block) & (paired["retrieval"].isin(["50", "250"]))]
    if subset.empty:
        return "_No pair of conditions shares a seed yet._"
    rows = []
    keys = ["split", "train_pct", "retrieval", "metric", "condition_a", "condition_b"]
    for values, group in subset.groupby(keys, sort=False):
        diffs = group.sort_values("seed")
        d = diffs["difference_a_minus_b"].to_numpy()
        sd = np.std(d, ddof=1) if len(d) > 1 else np.nan
        rows.append([
            values[0], f"{100 * values[1]:g}%", values[2], values[3],
            f"{values[4]} − {values[5]}",
            " ".join(f"{100 * x:+.1f}" for x in d),
            f"{100 * d.mean():+.1f}", pct(sd),
            f"{int((d > 0).sum())}/{len(d)}",
        ])
    return table(
        ["split", "data", "words", "aggregation", "difference", "per seed (pp, seeds ascending)",
         "mean", "s.d.", "seeds > 0"],
        rows,
    )


def plot_data_efficiency(summary: pd.DataFrame, retrieval: str, out: Path) -> Optional[Path]:
    data = summary[(summary["split"] == "primary") & (summary["retrieval"] == retrieval)]
    data = data[data["block"].isin(["A", "B", "C"])]
    if data["train_pct"].nunique() < 2:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for condition in ORDER:
        if condition in NOT_PLOTTED:
            continue
        rows = data[data["condition"] == condition].sort_values("train_pct")
        if rows.empty:
            continue
        x = 100 * rows["train_pct"].to_numpy()
        y = 100 * rows["pooled_mean"].to_numpy()
        sem = 100 * rows["pooled_sem"].fillna(0).to_numpy()
        ax.plot(x, y, marker="o", markersize=4, linewidth=1.6,
                color=COLORS[condition], label=DISPLAY[condition])
        ax.fill_between(x, y - sem, y + sem, color=COLORS[condition], alpha=0.18, linewidth=0)
    chance = 100 * K / int(retrieval)
    ax.axhline(chance, color="black", linestyle="--", linewidth=1, label=f"Chance ({chance:g}%)")
    ax.set_xscale("log")
    ticks = sorted(100 * data["train_pct"].unique())
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Fine-tuning data (% of training set)")
    ax.set_ylabel(f"Balanced top-{K} accuracy (%)")
    ax.set_title(f"ds004408, {retrieval}-word retrieval set", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    stem = out / f"figure{'3' if retrieval == '50' else '6'}_data_efficiency_{retrieval}"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return stem.with_suffix(".png")


def reference_section(summary: pd.DataFrame) -> str:
    def ours(block: str, train_pct: float, retrieval: str, condition: str, kind: str) -> str:
        rows = summary[
            (summary["block"] == block) & (summary["split"] == "primary")
            & (np.isclose(summary["train_pct"], train_pct))
            & (summary["retrieval"] == retrieval) & (summary["condition"] == condition)
        ]
        if rows.empty:
            return "not run yet"
        r = rows.iloc[0]
        if kind == "pooled":
            return f"{pct(r.pooled_mean)} ± {pct(r.pooled_sem)} (n={int(r.n_seeds)})"
        return f"{pct(r.subject_mean)} ± {pct(r.subject_sem_across_subjects)} (n={int(r.n_seeds)})"

    lines = ["### Against MEG-XL (pooled, mean ± SEM over seeds)\n"]
    rows = []
    for (name, masc, armeni, libri), (block, train_pct, retrieval) in zip(
        MEGXL_REFERENCE, [("B", 0.13, "50"), ("A", 1.0, "50"), ("B", 0.13, "250"), ("A", 1.0, "250")]
    ):
        rows.append([
            name, masc, armeni, libri,
            ours(block, train_pct, retrieval, "megxl_eeg2", "pooled"),
            ours(block, train_pct, retrieval, "eeg_from_scratch", "pooled"),
            ours(block, train_pct, retrieval, "megxl_direct", "pooled"),
        ])
    lines.append(table(
        ["", "MEG-XL MEG-MASC", "MEG-XL Armeni", "MEG-XL LibriBrain",
         "ours megxl_eeg2 (ds004408)", "ours eeg_from_scratch", "ours megxl_direct"], rows))
    lines.append(
        "\nMatched: 50 Hz, 0.1–40 Hz, 3-s word windows, 50-word sequences, T5-large layer-12 "
        "targets, SigLIP loss, fine-tuning hyper-parameters, 80/10/10 split by sequence text, "
        "vocabulary ranked by frequency over the whole dataset, balanced top-10, pooled over "
        "windows, SEM over seeds. Not matched: modality and dataset (128-channel EEG, 19 "
        "subjects, one hour each, against MEG); 5 seeds at 100% here against 3; the 13% row "
        "is 13% of this training set, not an equal number of hours."
    )
    lines.append("\n### Against d'Ascoli et al. (per-subject mean ± SEM across subjects)\n")
    lines.append(table(
        ["", "d'Ascoli et al. (Broderick)", "their model, this protocol",
         "ours megxl_eeg2", "ours eeg_from_scratch", "ours random_init"],
        [[
            "250 words, 100%", "≈20 (19.7 in the preprint's summary figure)",
            ours("A", 1.0, "250", "dascoli_supervised", "subject"),
            ours("A", 1.0, "250", "megxl_eeg2", "subject"),
            ours("A", 1.0, "250", "eeg_from_scratch", "subject"),
            ours("A", 1.0, "250", "random_init", "subject"),
        ]],
    ))
    lines.append(
        "\nMatched: dataset, band-pass, 50 Hz, clamp to [-5, 5], 3-s word-locked windows with "
        "0.5-s baseline, 80/10/10 split with identical text in one partition, T5-large "
        "middle-layer targets, 250 most frequent words, out-of-vocabulary windows discarded, "
        "balanced top-10 per subject then averaged. Not matched: their split is by sentence "
        "and ours by 50-word sequence (so the partitions differ, and the incomplete last "
        "sequence of each run is dropped); their model sees one window at a time, ours a "
        "50-word sequence; their exact word list is not published, so the 250 words are "
        "ours; the published figure is read from a summary plot."
    )
    return "\n".join(lines)


def write_results(root: Path, runs: pd.DataFrame, summary: pd.DataFrame, paired: pd.DataFrame,
                  figures: List[Path]) -> None:
    out = [f"# ds004408 word decoding, protocol-matched runs ({root.name})\n"]
    out.append(
        "Balanced top-10 accuracy on the test partition, in %. Each cell is "
        "`mean (s.d.; SEM)` over seeds. *Pooled*: macro average over words with all test "
        "windows pooled (MEG-XL). *Per-subject*: the same within each subject, averaged over "
        "the 19 subjects, with the mean across-subject SEM in square brackets (d'Ascoli et "
        "al.). Retrieval sets: the 50 and 250 most frequent words, and the full vocabulary. "
        "Tables are generated by `scripts/aggregate_ds004408_protocol.py` from the "
        "per-window prediction files; nothing here is typed by hand.\n"
    )
    check = root / "checks" / "protocol_check.json"
    if check.exists():
        corpus = json.loads(check.read_text())["corpus"]
        out.append(
            f"Corpus after removing pause markers and rejoining clitics: "
            f"{corpus['words_in_complete_sequences']:,} word windows in "
            f"{corpus['segments']:,} complete 50-word sequences "
            f"({corpus['unique_sequences']} distinct sequences, {corpus['unique_words']:,} "
            f"distinct words, {corpus['subjects']} subjects).\n"
        )
    planned = root / "plan.json"
    if planned.exists():
        plan = pd.DataFrame(json.loads(planned.read_text()))
        done = runs.drop_duplicates(["block", "condition", "split", "train_pct", "seed"])
        counts = []
        for block, group in plan.groupby("block"):
            counts.append(f"{block}: {int((done['block'] == block).sum())}/{len(group)}")
        out.append("Runs finished per block: " + ", ".join(counts) + ".\n")
    for block, title in BLOCK_TITLES.items():
        block_summary = summary[summary["block"] == block]
        out.append(f"## {title}\n")
        if block_summary.empty:
            out.append("_No finished run yet._\n")
            continue
        split_ids = runs[runs["block"] == block].groupby("split")["split_id"].unique()
        out.append("Split ids: " + "; ".join(
            f"{name} = {', '.join(ids)}" for name, ids in split_ids.items()) + "\n")
        out.append(block_table(block_summary) + "\n")
        out.append(f"Paired differences per seed (percentage points):\n\n{paired_table(paired, block)}\n")
    out.append("## E. d'Ascoli et al. baseline on the primary split\n")
    extra = root / "block_E.md"
    out.append(extra.read_text() if extra.exists() else "_Not available yet._\n")
    out.append("## F. MEG-XL on Armeni with this pipeline\n")
    extra = root / "block_F.md"
    out.append(extra.read_text() if extra.exists() else "_Not available yet._\n")
    out.append("## Side by side with the reference papers\n")
    out.append(reference_section(summary) + "\n")
    at_250 = runs[runs["retrieval"] == "250"]
    at_50 = runs[runs["retrieval"] == "50"].set_index("run_dir")["pooled_balanced_top10"]
    collapsed = at_250[at_250["collapsed"] | at_250["near_collapsed"]]
    out.append("## Collapsed runs\n")
    out.append(
        "A run is *collapsed* when it returns the same top-10 for every test window "
        "(balanced accuracy is then exactly chance for the 50-word set), and "
        f"*near-collapsed* when it returns at most {NEAR_COLLAPSE_SETS} distinct top-10 "
        "lists for the 250-word set. Collapsed runs are kept in the means above.\n"
    )
    if collapsed.empty:
        out.append(f"None of the {len(at_250)} finished runs is collapsed or near-collapsed.\n")
    else:
        out.append(table(
            ["block", "condition", "split", "data", "seed", "state",
             "distinct top-10 lists (50 / 250)", "pooled 50", "pooled 250"],
            [[r.block, r.condition, r.split, f"{100 * r.train_pct:g}%", r.seed,
              "collapsed" if r.collapsed else "near-collapsed",
              f"{r.distinct_top10_sets_50} / {r.distinct_top10_sets_250}",
              pct(at_50.get(r.run_dir, np.nan)), pct(r.pooled_balanced_top10)]
             for r in collapsed.itertuples()]) + "\n")
    if figures:
        out.append("## Figures\n")
        out += [f"![{figure.stem}]({figure.name})\n" for figure in figures]
    notes = root / "DECISIONS.md"
    if not notes.exists():
        notes = Path(__file__).resolve().parents[1] / "docs" / "ds004408_protocol_decisions.md"
    if notes.exists():
        out.append(notes.read_text())
    (root / "RESULTS.md").write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="results/ds004408_protocol_matched/<run_id>")
    parser.add_argument("--include-smoke", action="store_true",
                        help="Also aggregate one-epoch smoke runs (to test this script).")
    args = parser.parse_args()

    runs, subjects = collect(args.root / "runs", args.include_smoke)
    if runs.empty:
        raise SystemExit(f"No finished runs under {args.root / 'runs'}")
    summary = summarise(runs)
    paired = paired_differences(runs)
    runs.to_csv(args.root / "runs_long.csv", index=False)
    subjects.to_csv(args.root / "per_subject.csv", index=False)
    summary.to_csv(args.root / "summary_by_condition.csv", index=False)
    paired.to_csv(args.root / "paired_differences.csv", index=False)
    figures = [
        figure for figure in (plot_data_efficiency(summary, r, args.root) for r in ("50", "250"))
        if figure is not None
    ]
    write_results(args.root, runs, summary, paired, figures)
    print(f"{runs[['block', 'condition', 'split', 'train_pct', 'seed']].drop_duplicates().shape[0]} runs aggregated -> {args.root / 'RESULTS.md'}")


if __name__ == "__main__":
    main()

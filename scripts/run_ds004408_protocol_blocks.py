"""Queue the protocol-matched ds004408 word-decoding fine-tunings.

Blocks
  A  100% of the training data, seeds 42-46, primary split (main table);
     megxl_eeg1 is included here only, as a noise-floor replicate of megxl_eeg2.
  B  13% of the training data, 3 seeds, primary split.
  C  data-efficiency curve (1, 2, 4, 7, 25, 50%), 3 seeds, three conditions.
  D  split robustness at 100%, 3 seeds, two conditions: two more split seeds
     and the held-out-runs split of Jayalath et al. 2025.

Every job is one Docker container. Jobs are pulled from a queue by one worker
per GPU slot, a job only starts when its GPU has enough free memory, and jobs
whose results already exist are skipped, so the command can be re-run to resume.
A job that fails is queued again (--retries). The EEG cache is verified before
anything is queued; see scripts/check_ds004408_cache.py if that check fails.

The containers are started in their own session, so closing the terminal does
not kill them. Stop a run with `docker stop` on its ds004408pm_* container.

Without Python on the host, write the same queue out as a bash script from a
one-off container and run that on the host (it needs bash, docker, nvidia-smi
and flock):

  docker compose run --rm --no-deps eval_eeg_listening uv run --no-sync python \\
      scripts/run_ds004408_protocol_blocks.py --run-id 20261006 --blocks A,C,D \\
      --gpus 0,1 --emit-script relaunch_20261006.sh
  setsid nohup bash relaunch_20261006.sh > relaunch_20261006.log 2>&1 &

  python scripts/run_ds004408_protocol_blocks.py --run-id 20261006 --blocks A,B --dry-run
  python scripts/run_ds004408_protocol_blocks.py --run-id 20261006 --blocks A,B --gpus 0,1
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]

MEGXL = "./checkpoints/baseline/meg-xl-med.ckpt"
CURRICULUM = "./checkpoints/eeg_language_curriculum_three_models/20260629_004853"
BIOCODEC = "./brainstorm/neuro_tokenizers/biocodec_ckpt.pt"
DATA_ROOT = "./datasets/OpenNeuroEEG_ds004408"
CACHE_DIR = "./data/cache/ds004408_word_aligned_v3"
CACHE_VERSION = "ds004408_word_aligned_v3"
SERVICE = "eval_eeg_listening"

# label -> (train_from_scratch, checkpoint, EEG embedding row, copy mag row into EEG row)
CONDITIONS: Dict[str, tuple] = {
    "random_init": (True, MEGXL, 2, False),
    "eeg_from_scratch": (
        False, f"{CURRICULUM}/eeg_curriculum_from_scratch_language_seed42/checkpoint_best.pt", 2, False,
    ),
    "megxl_eeg2": (
        False, f"{CURRICULUM}/eeg_curriculum_megxl_eeg2_language_seed42/checkpoint_best.pt", 2, False,
    ),
    "megxl_eeg1": (
        False, f"{CURRICULUM}/eeg_curriculum_megxl_eeg1_language_seed42/checkpoint_best.pt", 1, False,
    ),
    "megxl_direct": (False, MEGXL, 2, True),
    # Control: MEG-XL fine-tuned with every EEG channel declared a gradiometer.
    # The data carry physical sensor type 0, so the model uses the gradiometer
    # type row and also adds the orientation embedding it uses for MEG coils
    # (it is zeroed for sensors declared as EEG). No EEG row is involved.
    "megxl_direct_grad": (False, MEGXL, 2, False),
    # Supervised model of d'Ascoli et al. (brainstorm/dascoli_baseline.py),
    # run through its own entry point and config (see ENTRY_POINTS).
    "dascoli_supervised": (True, MEGXL, 2, False),
}

# Conditions that use another entry point: label -> (module, Hydra config).
ENTRY_POINTS: Dict[str, tuple] = {
    "dascoli_supervised": (
        "scripts.evaluate_ds004408_dascoli_baseline", "ds004408_dascoli_baseline",
    ),
}
DEFAULT_ENTRY_POINT = (
    "scripts.evaluate_ds004408_word_classification", "ds004408_word_finetuning",
)

# Physical sensor type written into the data for each condition (default: eeg).
SENSOR_TYPES: Dict[str, str] = {"megxl_direct_grad": "grad"}

PRIMARY_SPLIT_SEED = 42
SPLITS: Dict[str, List[str]] = {
    "primary": ["data.split_method=hash_rank", f"data.split_seed={PRIMARY_SPLIT_SEED}"],
    "splitseed43": ["data.split_method=hash_rank", "data.split_seed=43"],
    "splitseed44": ["data.split_method=hash_rank", "data.split_seed=44"],
    # Broderick split of Jayalath et al. 2025, "Unlocking Non-Invasive Brain-to-Text".
    "heldout_runs": [
        "data.split_method=runs", "data.val_runs=[3,9,19]", "data.test_runs=[7,8,14]",
    ],
}

MAIN = ["random_init", "eeg_from_scratch", "megxl_eeg2", "megxl_direct"]
SEEDS5 = [42, 43, 44, 45, 46]
SEEDS3 = [42, 43, 44]
CURVE_RATIOS = [0.01, 0.02, 0.04, 0.07, 0.25, 0.5]

# Cost model measured on one RTX PRO 6000 with training.num_workers=6:
# 3.8 training sequences/s and 15 evaluation sequences/s per job. A job needs
# between 9.5 and 19 GB of GPU memory. Epochs to early stopping are taken from
# results/ds004408_four_way/20260925_121121 (11-31).
TRAIN_SEQ_PER_S = 3.8
EVAL_SEQ_PER_S = 15.0
TYPICAL_EPOCHS = {"random_init": 22, "dascoli_supervised": 50, "default": 14}
LOW_DATA_EPOCHS = 25


@dataclass
class Job:
    block: str
    label: str
    seed: int
    train_pct: float
    split: str = "primary"
    extra: List[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.block}/{self.label}/{self.split}/pct{self.train_pct:g}/seed{self.seed}"

    @property
    def container(self) -> str:
        pct = f"{self.train_pct:g}".replace(".", "p")
        return f"{self.block}_{self.label}_{self.split}_pct{pct}_s{self.seed}"


def build_jobs(blocks: Sequence[str], smoke: bool) -> List[Job]:
    jobs: List[Job] = []
    if smoke:
        return [
            Job("smoke", label, 42, 0.01, extra=["training.num_epochs=1"])
            for label in CONDITIONS
        ]
    if "A" in blocks:
        # Seed-major, so complete replicates of the main table finish first.
        for seed in SEEDS5:
            jobs += [Job("A", label, seed, 1.0) for label in MAIN]
        jobs += [Job("A", "megxl_eeg1", seed, 1.0) for seed in SEEDS5]
        jobs += [Job("A", "megxl_direct_grad", seed, 1.0) for seed in SEEDS5]
    if "B" in blocks:
        for seed in SEEDS3:
            jobs += [Job("B", label, seed, 0.13) for label in MAIN]
    if "C" in blocks:
        for seed in SEEDS3:
            for ratio in CURVE_RATIOS:
                jobs += [
                    Job("C", label, seed, ratio)
                    for label in ("random_init", "eeg_from_scratch", "megxl_eeg2")
                ]
    if "D" in blocks:
        for split in ("splitseed43", "splitseed44", "heldout_runs"):
            for seed in SEEDS3:
                jobs += [
                    Job("D", label, seed, 1.0, split=split)
                    for label in ("eeg_from_scratch", "megxl_eeg2")
                ]
    return jobs


def estimate_job_hours(job: Job) -> float:
    """Wall-clock hours of one job, which occupies one GPU slot."""
    n_total = 217 * 19
    if job.split == "heldout_runs":
        n_train, n_eval = 2888, 627
    else:
        n_train, n_eval = int(0.8 * n_total), int(0.1 * n_total)
    epochs = TYPICAL_EPOCHS.get(job.label, TYPICAL_EPOCHS["default"])
    if job.train_pct < 0.5:
        epochs = LOW_DATA_EPOCHS
    if "training.num_epochs=1" in job.extra:
        epochs = 1
    per_epoch = job.train_pct * n_train / TRAIN_SEQ_PER_S + n_eval / EVAL_SEQ_PER_S
    return (epochs * per_epoch + n_eval / EVAL_SEQ_PER_S + 240) / 3600


def print_plan(jobs: Sequence[Job], slots: int) -> None:
    per_block: Dict[str, List[Job]] = {}
    for job in jobs:
        per_block.setdefault(job.block, []).append(job)
    total = 0.0
    print(f"{'block':<6}{'runs':>6}{'GPU-hours':>12}{f'wall, {slots} concurrent':>22}")
    for block, block_jobs in per_block.items():
        hours = sum(estimate_job_hours(job) for job in block_jobs)
        total += hours
        print(f"{block:<6}{len(block_jobs):>6}{hours:>12.0f}{hours / slots / 24:>20.1f} d")
        labels = sorted({job.label for job in block_jobs})
        pcts = sorted({job.train_pct for job in block_jobs})
        splits = sorted({job.split for job in block_jobs})
        seeds = sorted({job.seed for job in block_jobs})
        print(f"      conditions={labels}\n      train_pct={pcts} splits={splits} seeds={seeds}")
    print(f"{'total':<6}{len(jobs):>6}{total:>12.0f}{total / slots / 24:>20.1f} d")
    print(
        "One job holds one GPU slot, so GPU-hours are job wall-clock hours. Epochs to "
        "early stopping varied between 11 and 31 in the previous run: expect +-40%."
    )


class Runner:
    def __init__(self, args: argparse.Namespace, jobs: Sequence[Job]):
        self.args = args
        self.jobs = list(jobs)
        self.results_root = ROOT / "results" / "ds004408_protocol_matched" / args.run_id
        self.runs_root = self.results_root / "runs"
        self.checkpoint_root = (
            ROOT / "checkpoints" / "word_classification_ds004408_protocol" / args.run_id
        )
        self.hydra_root = ROOT / "logs" / "hydra" / "ds004408_protocol" / args.run_id
        self.status_path = self.results_root / "runs.tsv"
        self.lock = threading.Lock()
        self.launch_locks: Dict[str, threading.Lock] = {}
        self.queue: "queue.Queue[Job]" = queue.Queue()
        self.attempts: Dict[str, int] = {}
        self.failures: List[str] = []

    def rel(self, path: Path) -> str:
        return "./" + str(path.relative_to(ROOT))

    def save_dir(self, job: Job) -> Path:
        return self.runs_root / job.key

    def is_done(self, job: Job) -> bool:
        save_dir = self.save_dir(job)
        return (save_dir / "final_results.json").exists() and (
            save_dir / "test_predictions.csv.gz"
        ).exists()

    def log_status(self, job: Job, gpu: str, status: str, started: str, code: object) -> None:
        with self.lock:
            new = not self.status_path.exists()
            with self.status_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, delimiter="\t")
                if new:
                    writer.writerow([
                        "block", "label", "split", "train_pct", "seed", "gpu",
                        "status", "exit_code", "started_at", "finished_at", "run_dir",
                    ])
                writer.writerow([
                    job.block, job.label, job.split, f"{job.train_pct:g}", job.seed, gpu,
                    status, code, started, dt.datetime.now().isoformat(timespec="seconds"),
                    self.rel(self.save_dir(job)),
                ])

    def free_mib(self, gpu: str) -> int:
        out = subprocess.run(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().split(",")
        return int(out[0]) - int(out[1])

    def wait_for_memory(self, gpu: str, job: Job) -> None:
        announced = False
        while self.free_mib(gpu) < self.args.min_free_mib:
            if not announced:
                print(f"[gpu{gpu}] waiting for {self.args.min_free_mib} MiB free before {job.key}", flush=True)
                announced = True
            time.sleep(60)

    def job_dirs(self, job: Job) -> List[Path]:
        return [self.save_dir(job), self.checkpoint_root / job.key, self.hydra_root / job.key]

    def command(self, job: Job, gpu: str, make_dirs: bool = True) -> List[str]:
        from_scratch, checkpoint, embedding_id, copy_mag = CONDITIONS[job.label]
        save_dir, checkpoint_dir, hydra_dir = self.job_dirs(job)
        if make_dirs:
            for path in (save_dir, checkpoint_dir, hydra_dir):
                path.mkdir(parents=True, exist_ok=True)
        container = f"ds004408pm_{self.args.run_id}_{job.container}"
        overrides = [
            f"seed={job.seed}",
            f"model.train_from_scratch={'true' if from_scratch else 'false'}",
            "model.use_promoted_checkpoint=false", "model.promoted_checkpoint=null",
            f"model.criss_cross_checkpoint={checkpoint}",
            f"model.eeg_sensor_embedding_type_id={embedding_id}",
            f"model.init_eeg_row_from_magnetometer={'true' if copy_mag else 'false'}",
            "model.tokenizer_name=biocodec", f"model.tokenizer_checkpoint={BIOCODEC}",
            f"data.root={DATA_ROOT}", f"data.cache_dir={CACHE_DIR}",
            f"data.cache_version={CACHE_VERSION}",
            f"data.eeg_sensor_type={SENSOR_TYPES.get(job.label, 'eeg')}",
            "data.montage_name=biosemi128",
            "data.drop_bad_channels=true",
            "data.drop_pause_markers=true", "data.clitic_handling=merge",
            f"data.train_pct={job.train_pct:g}",
            # Data loading only; the default of 0 leaves the GPU idle most of the time.
            f"training.num_workers={self.args.num_workers}",
            *SPLITS[job.split],
            "evaluation.retrieval_set_sizes=[50,250]", "evaluation.k=10",
            "evaluation.save_test_predictions=true",
            f"logging.experiment_name={container}",
            f"logging.save_dir={self.rel(save_dir)}",
            f"logging.checkpoint_dir={self.rel(checkpoint_dir)}",
            f"hydra.run.dir={self.rel(hydra_dir)}",
            *job.extra,
        ]
        module, config_name = ENTRY_POINTS.get(job.label, DEFAULT_ENTRY_POINT)
        return [
            "docker", "compose", "run", "--rm", "--no-deps", "--name", container,
            "-e", f"NVIDIA_VISIBLE_DEVICES={gpu}", "-e", "WANDB_MODE=offline",
            "-e", f"OMP_NUM_THREADS={self.args.omp_threads}",
            "-e", f"EEG_SENSOR_EMBEDDING_TYPE_ID={embedding_id}",
            *(
                ["-e", f"DS004408_GPU_MEMORY_LIMIT_MIB={self.args.gpu_memory_limit_mib}"]
                if self.args.gpu_memory_limit_mib else []
            ),
            SERVICE, "uv", "run", "--no-sync", "python", "-m",
            module, f"--config-name={config_name}", *overrides,
        ]

    def run_job(self, job: Job, gpu: str) -> None:
        if self.is_done(job):
            print(f"[gpu{gpu}] SKIP {job.key} (results exist)", flush=True)
            return
        # Stagger launches so the memory check sees the previous job's allocation.
        with self.launch_locks.setdefault(gpu, threading.Lock()):
            self.wait_for_memory(gpu, job)
            started = dt.datetime.now().isoformat(timespec="seconds")
            command = self.command(job, gpu)
            log_path = self.save_dir(job) / "container.log"
            print(f"[gpu{gpu}] START {job.key}", flush=True)
            handle = log_path.open("w", encoding="utf-8")
            env = {"EEG_GPU": gpu, "WANDB_MODE": "offline"}
            # Own session: a hangup of the launching terminal must not reach the run.
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                env={**os.environ, **env}, start_new_session=True,
            )
            time.sleep(self.args.launch_stagger)
        code = process.wait()
        handle.close()
        ok = code == 0 and self.is_done(job)
        if ok:
            # The best checkpoint is kept; the resume checkpoint is not needed.
            latest = self.checkpoint_root / job.key / "checkpoint_latest.pt"
            if latest.exists():
                latest.unlink()
        self.log_status(job, gpu, "COMPLETED" if ok else "FAILED", started, code)
        print(f"[gpu{gpu}] {'DONE' if ok else 'FAILED'} {job.key} (exit {code})", flush=True)
        if not ok:
            self.retry_or_fail(job, gpu, log_path)

    def retry_or_fail(self, job: Job, gpu: str, log_path: Optional[Path] = None) -> None:
        with self.lock:
            attempt = self.attempts.get(job.key, 0) + 1
            self.attempts[job.key] = attempt
            retry = attempt <= self.args.retries
            if not retry:
                self.failures.append(job.key)
        if log_path is not None and log_path.exists():
            # The next attempt truncates container.log; keep the failed one.
            log_path.replace(log_path.with_name(f"container.failed{attempt}.log"))
        if retry:
            print(f"[gpu{gpu}] RETRY {job.key} ({attempt}/{self.args.retries})", flush=True)
            self.queue.put(job)

    def worker(self, gpu: str) -> None:
        while True:
            try:
                job = self.queue.get_nowait()
            except queue.Empty:
                return
            try:
                self.run_job(job, gpu)
            except Exception as exc:  # keep the other slots running
                print(f"[gpu{gpu}] ERROR {job.key}: {exc}", flush=True)
                self.retry_or_fail(job, gpu)

    def prepare(self, gpu: str) -> None:
        # The cache files are keyed by the declared sensor type, so each type
        # used by a queued job is warmed once here. Otherwise the loader
        # workers of concurrent jobs would build the same files at once.
        sensor_types = sorted({SENSOR_TYPES.get(job.label, "eeg") for job in self.jobs})
        summaries = [self.prepare_sensor_type(gpu, sensor_type) for sensor_type in sensor_types]
        if not self.args.skip_cache_check:
            self.check_cache(gpu, summaries)

    def check_command(self, gpu: str, summaries: Sequence[Path]) -> List[str]:
        command = [
            "docker", "compose", "run", "--rm", "--no-deps",
            "-e", f"NVIDIA_VISIBLE_DEVICES={gpu}",
            SERVICE, "uv", "run", "--no-sync", "python", "scripts/check_ds004408_cache.py",
            "--cache-dir", CACHE_DIR,
        ]
        for summary in summaries:
            command += ["--summary", self.rel(summary)]
        return command

    def check_cache(self, gpu: str, summaries: Sequence[Path]) -> None:
        print("Verifying the EEG cache", flush=True)
        command = self.check_command(gpu, summaries)
        if subprocess.run(command, cwd=ROOT, env={**os.environ, "EEG_GPU": gpu}).returncode != 0:
            sys.exit(
                "The EEG cache has damaged or missing files (listed above). Nothing was queued.\n"
                "Run the same check with --delete inside the container, then this command "
                "again with --rewarm-cache."
            )

    def word_aligned_dir(self, sensor_type: str) -> Path:
        suffix = "" if sensor_type == "eeg" else f"_{sensor_type}"
        return self.results_root / f"word_aligned{suffix}"

    def needs_warming(self, sensor_type: str) -> bool:
        summary = self.word_aligned_dir(sensor_type) / "summary.json"
        return self.args.rewarm_cache or not summary.exists()

    def prepare_command(self, gpu: str, sensor_type: str) -> List[str]:
        return [
            "docker", "compose", "run", "--rm", "--no-deps",
            "-e", f"NVIDIA_VISIBLE_DEVICES={gpu}", "-e", "WANDB_MODE=offline",
            SERVICE, "uv", "run", "--no-sync", "python",
            "scripts/prepare_ds004408_word_aligned.py",
            "--root", DATA_ROOT, "--cache-dir", CACHE_DIR,
            "--output-dir", self.rel(self.word_aligned_dir(sensor_type)),
            "--eeg-sensor-type", sensor_type,
            "--montage-name", "biosemi128", "--drop-bad-channels",
            "--drop-pause-markers", "--clitic-handling", "merge", "--warm-cache",
        ]

    def prepare_sensor_type(self, gpu: str, sensor_type: str) -> Path:
        summary = self.word_aligned_dir(sensor_type) / "summary.json"
        if not self.needs_warming(sensor_type):
            return summary
        print(f"Preparing word alignment and warming the v3 cache ({sensor_type})", flush=True)
        subprocess.run(
            self.prepare_command(gpu, sensor_type),
            cwd=ROOT, check=True, env={**os.environ, "EEG_GPU": gpu},
        )
        return summary

    def emit_script(self, path: Path) -> None:
        """Write the queue as a bash script for a host without Python.

        Same commands, cache warm-up and check, retries, memory wait and lanes
        (one per GPU slot) as run(); the directories are created by the script
        on the host, so they belong to the user who runs it.
        """
        gpus = self.args.gpus.split(",")
        lanes: List[List[Job]] = [[] for _ in range(len(gpus) * self.args.jobs_per_gpu)]
        pending = [job for job in self.jobs if not self.is_done(job)]
        for index, job in enumerate(pending):
            lanes[index % len(lanes)].append(job)
        lane_gpus = [gpu for gpu in gpus for _ in range(self.args.jobs_per_gpu)]
        q = shlex.quote
        out = [
            "#!/usr/bin/env bash",
            f"# Generated by scripts/run_ds004408_protocol_blocks.py --emit-script on "
            f"{dt.datetime.now().isoformat(timespec='seconds')}.",
            f"# {len(pending)} jobs in {len(lanes)} lanes. Run it from the repository root:",
            f"#   setsid nohup bash {path.name} > {path.stem}.log 2>&1 &",
            "set -uo pipefail",
            '[[ -f scripts/run_ds004408_protocol_blocks.py ]] || '
            '{ echo "Run this from the repository root" >&2; exit 1; }',
            "export WANDB_MODE=offline",
            f"RETRIES={self.args.retries}",
            f"MIN_FREE_MIB={self.args.min_free_mib}",
            f"STAGGER={self.args.launch_stagger}",
            f"STATUS={q(self.rel(self.status_path))}",
            f"FAILED_FILE={q(self.rel(self.results_root / 'failed_jobs.txt'))}",
            'LOCK_DIR="${TMPDIR:-/tmp}"',
            ': > "$FAILED_FILE"',
            "",
            """log() { echo "[$(date '+%F %T')] $*"; }""",
            "free_mib() {",
            '  nvidia-smi -i "$1" --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \\',
            "    | awk -F', *' '{print $1 - $2}'",
            "}",
            "status() {  # gpu key status code started",
            '  IFS=/ read -r block label split pct seed <<< "$2"',
            '  printf "%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n" "$block" "$label" "$split" \\',
            '    "${pct#pct}" "${seed#seed}" "$1" "$3" "$4" "$5" "$(date -Iseconds | cut -c1-19)" \\',
            '    "./results/ds004408_protocol_matched/' + self.args.run_id + '/runs/$2" >> "$STATUS"',
            "}",
            "",
            "run_job() {  # gpu key save_dir checkpoint_dir hydra_dir -- docker command",
            '  local gpu=$1 key=$2 save=$3 ckpt=$4 hydra=$5 attempt pid code started; shift 6',
            '  mkdir -p "$save" "$ckpt" "$hydra"',
            "  for (( attempt = 1; attempt <= RETRIES + 1; attempt++ )); do",
            '    if [[ -f "$save/final_results.json" && -f "$save/test_predictions.csv.gz" ]]; then',
            '      log "[gpu$gpu] SKIP $key (results exist)"; return 0',
            "    fi",
            "    # One launch at a time per GPU, so the memory check sees the previous job.",
            "    {",
            '      flock 9',
            "      local announced=0",
            '      while (( $(free_mib "$gpu") < MIN_FREE_MIB )); do',
            '        (( announced )) || log "[gpu$gpu] waiting for $MIN_FREE_MIB MiB free before $key"',
            "        announced=1; sleep 60",
            "      done",
            '      started=$(date -Iseconds | cut -c1-19)',
            '      log "[gpu$gpu] START $key"',
            '      EEG_GPU=$gpu "$@" > "$save/container.log" 2>&1 9>&- &',
            "      pid=$!",
            '      sleep "$STAGGER"',
            '    } 9> "$LOCK_DIR/ds004408pm_gpu$gpu.lock"',
            '    wait "$pid"; code=$?',
            '    if (( code == 0 )) && [[ -f "$save/final_results.json" && -f "$save/test_predictions.csv.gz" ]]; then',
            '      rm -f "$ckpt/checkpoint_latest.pt"',
            '      status "$gpu" "$key" COMPLETED "$code" "$started"',
            '      log "[gpu$gpu] DONE $key"; return 0',
            "    fi",
            '    status "$gpu" "$key" FAILED "$code" "$started"',
            '    mv -f "$save/container.log" "$save/container.failed$attempt.log"',
            '    log "[gpu$gpu] FAILED $key (exit $code, attempt $attempt of $((RETRIES + 1)))"',
            "  done",
            '  echo "$key" >> "$FAILED_FILE"',
            "}",
            "",
        ]
        sensor_types = sorted({SENSOR_TYPES.get(job.label, "eeg") for job in self.jobs})
        for sensor_type in sensor_types:
            if self.needs_warming(sensor_type):
                out += [
                    f'log "Preparing word alignment and warming the v3 cache ({sensor_type})"',
                    f"EEG_GPU={gpus[0]} {shlex.join(self.prepare_command(gpus[0], sensor_type))} \\",
                    '  || { log "Cache warm-up failed; nothing was queued."; exit 1; }',
                ]
        if not self.args.skip_cache_check:
            summaries = [self.word_aligned_dir(t) / "summary.json" for t in sensor_types]
            out += [
                'log "Verifying the EEG cache"',
                f"EEG_GPU={gpus[0]} {shlex.join(self.check_command(gpus[0], summaries))} \\",
                '  || { log "The EEG cache has damaged or missing files (listed above). Nothing was '
                'queued. Run scripts/check_ds004408_cache.py with --delete in the container, then '
                'generate this script again with --rewarm-cache."; exit 1; }',
            ]
        out.append("")
        for lane_index, (gpu, lane) in enumerate(zip(lane_gpus, lanes)):
            out.append(f"lane{lane_index}() {{")
            for job in lane:
                dirs = " ".join(q(self.rel(path)) for path in self.job_dirs(job))
                command = shlex.join(self.command(job, gpu, make_dirs=False))
                out.append(f"  run_job {gpu} {q(job.key)} {dirs} -- {command}")
            out += ["  :", "}"]
        out += [""] + [f"lane{index} &" for index in range(len(lanes))] + [
            "wait",
            'if [[ -s "$FAILED_FILE" ]]; then',
            '  log "Finished with failures:"; sed "s/^/  /" "$FAILED_FILE"; exit 1',
            "fi",
            f'log "Finished. All {len(pending)} jobs have results."',
        ]
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
        print(f"Wrote {path} ({len(pending)} jobs, {len(lanes)} lanes).")

    def run(self) -> int:
        self.results_root.mkdir(parents=True, exist_ok=True)
        # Keep queuing jobs if the terminal that launched this goes away.
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        gpus = self.args.gpus.split(",")
        self.prepare(gpus[0])
        for job in self.jobs:
            self.queue.put(job)
        (self.results_root / "plan.json").write_text(
            json.dumps([job.__dict__ for job in self.jobs], indent=1), encoding="utf-8"
        )
        threads = [
            threading.Thread(target=self.worker, args=(gpu,), daemon=True)
            for gpu in gpus for _ in range(self.args.jobs_per_gpu)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        print(f"Finished. {len(self.jobs) - len(self.failures)} ok, {len(self.failures)} failed.")
        for key in self.failures:
            print(f"  FAILED {key}")
        return 1 if self.failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--blocks", default="A,B,C,D")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--min-free-mib", type=int, default=19000,
                        help="Free GPU memory required before a job is started.")
    parser.add_argument("--gpu-memory-limit-mib", type=int, default=0,
                        help="Cap each run's GPU memory so runs can share a device (0 = no cap).")
    parser.add_argument("--conditions", default=None,
                        help="Comma-separated conditions to keep (default: all in the blocks). "
                             "Use it to add a condition without re-queuing the others.")
    parser.add_argument("--block-name", default=None,
                        help="With --smoke: name of the block directory (default: smoke).")
    parser.add_argument("--launch-stagger", type=int, default=150,
                        help="Seconds between launches, so memory checks see earlier jobs.")
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=6,
                        help="DataLoader workers per job (does not change the optimisation).")
    parser.add_argument("--retries", type=int, default=1,
                        help="Times a failed job is queued again before it is reported as failed.")
    parser.add_argument("--rewarm-cache", action="store_true",
                        help="Run the cache warm-up even if it was done before; it rebuilds "
                             "missing files (after check_ds004408_cache.py --delete).")
    parser.add_argument("--skip-cache-check", action="store_true",
                        help="Do not read every cache file back before queuing.")
    parser.add_argument("--emit-script", type=Path, default=None,
                        help="Write the pending queue as a bash script to run on a host "
                             "without Python, instead of running it.")
    parser.add_argument("--smoke", action="store_true",
                        help="One epoch at train_pct=0.01 for every condition.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs([block.strip().upper() for block in args.blocks.split(",")], args.smoke)
    if args.smoke and args.block_name:
        for job in jobs:
            job.block = args.block_name
    if args.conditions:
        wanted = {name.strip() for name in args.conditions.split(",")}
        unknown = wanted - set(CONDITIONS)
        if unknown:
            parser.error(f"Unknown conditions: {sorted(unknown)}")
        jobs = [job for job in jobs if job.label in wanted]
    runner = Runner(args, jobs)
    pending = [job for job in jobs if not runner.is_done(job)]
    print(f"{len(jobs) - len(pending)} of {len(jobs)} jobs already have results; pending:")
    print_plan(pending, len(args.gpus.split(",")) * args.jobs_per_gpu)
    if args.dry_run:
        for job in pending:
            print(f"  {job.key}")
        return
    if args.emit_script is not None:
        runner.emit_script(args.emit_script)
        return
    sys.exit(runner.run())


if __name__ == "__main__":
    main()

"""Supervised baseline of d'Ascoli et al. inside the word-decoding protocol.

Replaces the CrissCross training loop of the generic evaluator. Data, split,
vocabulary, T5 targets, loss, retrieval metrics, checkpoint selection and
result files are the ones every other condition uses; only the model and its
optimisation recipe (AdamW 1e-4, cosine schedule, larger word batches) follow
the code released with the paper.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from brainstorm import evaluate_criss_cross_word_classification as base
from brainstorm.eval_metrics_history import append_epoch_metrics_history, resolve_checkpoint_dir
from brainstorm.losses.contrastive import SigLipLoss
from brainstorm.models.dascoli_simpleconv import (
    INVALID_POSITION,
    DascoliConfig,
    DascoliWordDecoder,
)
from brainstorm.optimized_word_finetuning import _empty_eval_metrics
from brainstorm.window_predictions import PREDICTIONS_FILENAME, save_window_predictions


logger = logging.getLogger(__name__)


def sensor_positions_to_2d(sensor_xyz: torch.Tensor, sensor_mask: torch.Tensor) -> torch.Tensor:
    """Flatten 3-D electrode positions to the unit square the merger expects.

    The released code reads 2-D positions from MNE's layout, which for EEG is an
    azimuthal projection of the electrodes scaled to [0, 1]. The same projection
    is applied here to the 3-D positions of the batch. Padded channels get
    INVALID_POSITION so the merger gives them no weight.

    Args:
        sensor_xyz: [B, C, 3]
        sensor_mask: [B, C], 1 for real channels
    Returns:
        [B, C, 2]
    """
    radius = sensor_xyz.norm(dim=-1).clamp_min(1e-8)
    polar = torch.acos((sensor_xyz[..., 2] / radius).clamp(-1.0, 1.0))
    azimuth = torch.atan2(sensor_xyz[..., 1], sensor_xyz[..., 0])
    flat = torch.stack([polar * torch.cos(azimuth), polar * torch.sin(azimuth)], dim=-1)

    invalid = (sensor_mask <= 0).unsqueeze(-1)
    lowest = flat.masked_fill(invalid, math.inf).amin(dim=1, keepdim=True)
    highest = flat.masked_fill(invalid, -math.inf).amax(dim=1, keepdim=True)
    scaled = (flat - lowest) / (highest - lowest).clamp_min(1e-8)
    return scaled.masked_fill(invalid, INVALID_POSITION)


def _subject_index(loaders: List[DataLoader]) -> Dict[str, int]:
    subjects = set()
    for loader in loaders:
        dataset = loader.dataset
        for idx in range(len(dataset)):
            subjects.add(str(base.get_dataset_segment_metadata(dataset, idx).get("subject", "")))
    return {subject: index for index, subject in enumerate(sorted(subjects))}


def _model_config(cfg: DictConfig) -> DascoliConfig:
    model_cfg = cfg.get("baseline", {}).get("model", None)
    if model_cfg is None:
        return DascoliConfig()
    return DascoliConfig(**OmegaConf.to_container(model_cfg, resolve=True))


def _step(
    batch: Dict[str, Any],
    model: DascoliWordDecoder,
    vocab_embeddings_device: torch.Tensor,
    criterion: SigLipLoss,
    device: str,
    subject_to_idx: Dict[str, int],
    n_times: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    meg = batch["meg"].to(device)
    word_labels = batch["word_labels"].to(device)
    positions = sensor_positions_to_2d(
        batch["sensor_xyzdir"][..., :3].to(device), batch["sensor_mask"].to(device)
    )

    windows = []
    for info in batch["subsegment_info"]:
        window = meg[int(info["batch_idx"]), :, int(info["start_sample"]):int(info["end_sample"])]
        if window.shape[-1] < n_times:
            window = torch.nn.functional.pad(window, (0, n_times - window.shape[-1]))
        windows.append(window[:, :n_times])
    sequence_ids = torch.tensor(
        [int(info["batch_idx"]) for info in batch["subsegment_info"]], device=device
    )
    subject_ids = torch.tensor(
        [subject_to_idx[str(meta["subject"])] for meta in batch["window_meta"]], device=device
    )

    word_embeddings = model(
        torch.stack(windows), subject_ids, positions[sequence_ids], sequence_ids
    )
    target_embeddings = vocab_embeddings_device.index_select(0, word_labels)
    loss = criterion(word_embeddings, target_embeddings, reweigh_positives=True)
    return loss, word_embeddings.float(), target_embeddings.float()


def _evaluate_epoch(
    model: DascoliWordDecoder,
    dataloader: DataLoader,
    vocab_embeddings_device: torch.Tensor,
    vocab_embeddings_cpu: torch.Tensor,
    criterion: SigLipLoss,
    device: str,
    subject_to_idx: Dict[str, int],
    n_times: int,
    retrieval_set_sizes: List[int],
    k: int,
    description: str,
    predictions_dir: Optional[Path] = None,
    report_spread: bool = False,
    save_scores: bool = False,
) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    predictions: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    window_meta: List[Dict[str, Any]] = []

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=description):
            if len(batch["word_labels"]) == 0:
                continue
            loss, pred_embs, target_embs = _step(
                batch, model, vocab_embeddings_device, criterion, device, subject_to_idx, n_times
            )
            losses.append(float(loss.item()))
            predictions.append(pred_embs.cpu())
            targets.append(target_embs.cpu())
            labels.append(batch["word_labels"].cpu())
            window_meta.extend(batch.get("window_meta", []))

    if not losses:
        return _empty_eval_metrics(retrieval_set_sizes, k)

    all_predictions = torch.cat(predictions, dim=0)
    all_targets = torch.cat(targets, dim=0)
    all_labels = torch.cat(labels, dim=0)

    metrics: Dict[str, float] = {"loss": sum(losses) / len(losses)}
    for retrieval_size in retrieval_set_sizes:
        metrics.update(
            base.compute_top_k_accuracy_with_retrieval_set(
                all_predictions, all_labels, vocab_embeddings_cpu,
                retrieval_set_size=retrieval_size, k=k,
            )
        )
        metrics[
            f"balanced_top{k}_accuracy_retrieval{retrieval_size}"
        ] = base.compute_balanced_top_k_accuracy_with_retrieval_set(
            all_predictions, all_labels, vocab_embeddings_cpu,
            retrieval_set_size=retrieval_size, k=k,
        )
    metrics.update(base.compute_embedding_metrics(all_predictions, all_targets))
    if report_spread:
        # 1 - mean pairwise cosine of the predictions; 0 when the model returns
        # the same vector for every window (the constant solution of the loss).
        unit = torch.nn.functional.normalize(all_predictions, dim=-1)
        metrics["prediction_spread"] = 1.0 - float(unit.mean(dim=0).pow(2).sum())

    if predictions_dir is not None and len(window_meta) == int(all_labels.shape[0]):
        save_window_predictions(
            predictions_dir, window_meta, all_predictions, all_labels,
            vocab_embeddings_cpu, retrieval_set_sizes, k=k, save_scores=save_scores,
        )
        logger.info(
            f"Per-window test predictions: {Path(predictions_dir) / PREDICTIONS_FILENAME}"
        )
    return metrics


def dascoli_train_and_evaluate(
    criss_cross_model: torch.nn.Module,
    word_mlp: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    vocab_embeddings: torch.Tensor,
    cfg: DictConfig,
    device: str,
    downsample_ratio: int,
) -> Dict[str, float]:
    """Drop-in replacement for the evaluator's ``train_and_evaluate``."""

    # The evaluator builds the CrissCross model before calling this; it is not used.
    criss_cross_model.to("cpu")
    word_mlp.to("cpu")
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()

    baseline_cfg = cfg.get("baseline", {})
    learning_rate = float(baseline_cfg.get("lr", 1e-4))
    weight_decay = float(baseline_cfg.get("weight_decay", 0.0))
    gradient_clip_val = float(baseline_cfg.get("gradient_clip_val", 0.0))
    num_epochs = int(cfg.training.num_epochs)
    patience = baseline_cfg.get("patience", None)
    patience = int(cfg.training.patience if patience is None else patience)
    n_times = int(round(float(cfg.data.subsegment_duration) * float(cfg.data.target_sfreq)))

    subject_to_idx = _subject_index([train_loader, val_loader, test_loader])
    model_config = _model_config(cfg)
    model = DascoliWordDecoder(
        out_channels=int(vocab_embeddings.shape[1]),
        n_subjects=len(subject_to_idx),
        config=model_config,
    ).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())
    logger.info("d'Ascoli et al. supervised baseline:")
    logger.info(f"  Subjects: {len(subject_to_idx)}, window: {n_times} samples")
    logger.info(f"  Parameters: {n_parameters:,}")
    logger.info(f"  Transformer over the sequence: {model_config.use_transformer}")
    logger.info(
        f"  Words per batch: {int(cfg.training.batch_size) * int(cfg.data.words_per_segment)}"
    )

    criterion = SigLipLoss(
        norm_kind=cfg.loss.norm_kind,
        temperature=cfg.loss.temperature,
        bias=cfg.loss.bias,
        reduction=cfg.loss.reduction,
    ).to(device)
    # As in the released code, the temperature and bias of the loss are trained.
    trainable = list(model.parameters()) + [p for p in criterion.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    vocab_embeddings_cpu = vocab_embeddings.detach().float().cpu()
    vocab_embeddings_device = vocab_embeddings_cpu.to(device)

    save_dir = Path(cfg.logging.save_dir)
    checkpoint_dir = resolve_checkpoint_dir(cfg.logging)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = checkpoint_dir / "checkpoint_best.pt"
    (save_dir / "baseline_model.json").write_text(
        json.dumps(
            {
                "model": "dascoli2025_simpleconv_transformer",
                "config": asdict(model_config),
                "n_parameters": n_parameters,
                "n_subjects": len(subject_to_idx),
                "lr": learning_rate,
                "weight_decay": weight_decay,
                "scheduler": f"CosineAnnealingLR(T_max={num_epochs})",
                "patience": patience,
                "sequences_per_batch": int(cfg.training.batch_size),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    retrieval_set_sizes = [int(value) for value in cfg.evaluation.retrieval_set_sizes]
    k = int(cfg.evaluation.k)
    primary_metric_key = f"balanced_top{k}_accuracy_retrieval{retrieval_set_sizes[-1]}"
    best_val = -math.inf
    best_val_epoch = 0
    patience_counter = 0

    for epoch in range(num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
        model.train()
        train_losses: List[float] = []
        for batch_idx, batch in enumerate(tqdm(train_loader, desc="Training")):
            if len(batch["word_labels"]) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, _predictions, _targets = _step(
                batch, model, vocab_embeddings_device, criterion, device, subject_to_idx, n_times
            )
            loss.backward()
            if gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(trainable, gradient_clip_val)
            optimizer.step()
            train_losses.append(float(loss.item()))
            if batch_idx % int(cfg.logging.log_every_n_steps) == 0:
                wandb.log({
                    "train/loss_step": float(loss.item()),
                    "train/step": epoch * len(train_loader) + batch_idx,
                })
        if not train_losses:
            raise RuntimeError("No valid training batches were produced")
        train_loss = sum(train_losses) / len(train_losses)
        learning_rate_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        logger.info(f"  Train loss: {train_loss:.4f}")

        val_metrics = _evaluate_epoch(
            model, val_loader, vocab_embeddings_device, vocab_embeddings_cpu, criterion,
            device, subject_to_idx, n_times, retrieval_set_sizes, k, "Validation",
            report_spread=True,
        )
        val_primary = float(val_metrics.get(primary_metric_key, 0.0))
        improved = val_primary > best_val + float(cfg.training.min_delta)
        logger.info(
            f"  Val loss: {val_metrics['loss']:.4f}, "
            f"prediction spread: {val_metrics.get('prediction_spread', float('nan')):.4f}"
        )
        for retrieval_size in retrieval_set_sizes:
            logger.info(
                f"  [Retrieval {retrieval_size}] Val top-{k}: "
                f"{val_metrics.get(f'top{k}_accuracy_retrieval{retrieval_size}', 0.0):.4f}, "
                f"balanced: "
                f"{val_metrics.get(f'balanced_top{k}_accuracy_retrieval{retrieval_size}', 0.0):.4f}"
            )

        if improved:
            best_val = val_primary
            best_val_epoch = epoch + 1
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "criterion_state_dict": criterion.state_dict(),
                    "val_metrics": val_metrics,
                    "best_val_top10_acc": best_val,
                    "best_val_epoch": best_val_epoch,
                    "subject_to_idx": subject_to_idx,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                },
                best_checkpoint_path,
            )
            logger.info(f"  Saved best model (val balanced: {best_val:.4f})")
        else:
            patience_counter += 1

        wandb.log({
            "epoch": epoch + 1,
            "train/loss": train_loss,
            "val/primary_metric_value": val_primary,
            **{f"val/{name}": value for name, value in val_metrics.items()},
        })
        append_epoch_metrics_history(
            cfg.logging.save_dir,
            {
                "epoch": epoch + 1,
                "primary_metric": primary_metric_key,
                "train/loss": train_loss,
                "val/primary_metric_value": val_primary,
                "val/primary_metric_improved": improved,
                "val/best_primary_metric": best_val,
                "val/best_epoch": best_val_epoch,
                "training/patience_counter": patience_counter,
                "training/early_stopped": patience_counter >= patience,
                "optimizer/lr_group_0": learning_rate_now,
                **{f"val/{name}": value for name, value in val_metrics.items()},
            },
            reset=(epoch == 0),
        )

        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break

    if not best_checkpoint_path.exists():
        raise FileNotFoundError(f"No best checkpoint was created at {best_checkpoint_path}")

    logger.info("\nLoading best validation checkpoint for the only final test evaluation...")
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    criterion.load_state_dict(checkpoint["criterion_state_dict"])

    final_test_metrics = _evaluate_epoch(
        model, test_loader, vocab_embeddings_device, vocab_embeddings_cpu, criterion,
        device, subject_to_idx, n_times, retrieval_set_sizes, k, "Final test",
        predictions_dir=(
            save_dir if bool(cfg.evaluation.get("save_test_predictions", True)) else None
        ),
        save_scores=bool(cfg.evaluation.get("save_test_scores", False)),
    )

    logger.info("\n=== Final Test Results ===")
    logger.info(f"Best validation epoch: {best_val_epoch}")
    for metric_name, value in final_test_metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")
    wandb.log({
        "best_val_epoch": best_val_epoch,
        **{f"test_after_load/{name}": value for name, value in final_test_metrics.items()},
    })
    return final_test_metrics

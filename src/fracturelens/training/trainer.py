"""Two-stage transfer learning trainer for FractureLens EfficientNet-B0.

Stage 1 trains only the binary classification head with the backbone frozen.
Stage 2 reloads the best Stage 1 checkpoint, unfreezes the top ``N`` backbone
feature blocks, and fine-tunes end-to-end with a lower learning rate.

Reuses existing preprocessing, dataset, model, and checkpoint utilities without
duplicating any architecture or transform definitions.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fracturelens.data.dataset import (
    FracAtlasDataset,
    build_weighted_sampler,
    compute_class_weights,
)
from fracturelens.data.preprocessing import build_transforms_from_config
from fracturelens.models.efficientnet import (
    build_model,
    count_parameters,
    freeze_backbone,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    unfreeze_last_n_blocks,
)
from fracturelens.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for training. Install requirements.txt or run in Google Colab."
        ) from exc
    return torch


@dataclass(frozen=True)
class StageConfig:
    """Hyperparameters for a single training stage."""

    name: str
    epochs: int
    learning_rate: float
    freeze_backbone: bool = False
    unfreeze_last_n_blocks: int = 0


@dataclass(frozen=True)
class TrainingConfig:
    """Typed training configuration extracted from ``configs/default.yaml``."""

    seed: int
    device: str
    batch_size: int
    num_workers: int
    mixed_precision: bool
    use_class_weights: bool
    weight_decay: float
    early_stopping_patience: int
    threshold_selection_metric: str
    stage1: StageConfig
    stage2: StageConfig

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> TrainingConfig:
        t_cfg = config["training"]
        eval_cfg = config.get("evaluation", {})
        s1 = t_cfg["stage1_head_only"]
        s2 = t_cfg["stage2_finetune"]
        return cls(
            seed=int(t_cfg["seed"]),
            device=str(t_cfg.get("device", "auto")),
            batch_size=int(t_cfg["batch_size"]),
            num_workers=int(t_cfg.get("num_workers", 2)),
            mixed_precision=bool(t_cfg.get("mixed_precision", True)),
            use_class_weights=bool(t_cfg.get("use_class_weights", True)),
            weight_decay=float(t_cfg.get("weight_decay", 0.01)),
            early_stopping_patience=int(t_cfg.get("early_stopping_patience", 6)),
            threshold_selection_metric=str(eval_cfg.get("threshold_selection_metric", "f1")),
            stage1=StageConfig(
                name="stage1_head_only",
                epochs=int(s1["epochs"]),
                learning_rate=float(s1["learning_rate"]),
                freeze_backbone=bool(s1.get("freeze_backbone", True)),
            ),
            stage2=StageConfig(
                name="stage2_finetune",
                epochs=int(s2["epochs"]),
                learning_rate=float(s2["learning_rate"]),
                unfreeze_last_n_blocks=int(s2.get("unfreeze_last_n_blocks", 3)),
            ),
        )


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int | list[list[int]] | None]:
    """Compute binary classification metrics from true labels and probabilities."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (y_p >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_t)) == 2
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both_classes else None

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_t, y_pred)),
        "precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_t, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm.tolist(),
    }


def select_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
) -> dict[str, float | str]:
    """Select classification threshold on validation predictions only."""
    metric_name = metric.lower()
    if metric_name not in {"f1", "youden", "accuracy"}:
        raise ValueError(f"Unsupported threshold selection metric '{metric}'.")

    best_thr = 0.5
    best_score = -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        m = compute_binary_metrics(y_true, y_prob, threshold=float(thr))
        if metric_name == "f1":
            score = float(m["f1"] or 0.0)
        elif metric_name == "youden":
            score = float(m["recall"] or 0.0) + float(m["specificity"] or 0.0) - 1.0
        else:
            score = float(m["accuracy"] or 0.0)
        if score > best_score:
            best_score = score
            best_thr = float(thr)

    return {
        "metric": metric_name,
        "threshold": round(best_thr, 4),
        "score": round(best_score, 6),
    }


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    test_df: pd.DataFrame | None = None,
    use_weighted_sampler: bool = False,
    device_type: str = "cpu",
) -> dict[str, Any]:
    """Build PyTorch DataLoaders reusing existing FracAtlas dataset and transforms."""
    torch = _import_torch()
    DataLoader = torch.utils.data.DataLoader

    t_cfg = TrainingConfig.from_config(config)
    train_tf = build_transforms_from_config(config, is_train=True)
    eval_tf = build_transforms_from_config(config, is_train=False)

    train_ds = FracAtlasDataset(train_df, transform=train_tf)
    val_ds = FracAtlasDataset(val_df, transform=eval_tf)

    pin_memory = device_type == "cuda"
    sampler = build_weighted_sampler(train_df["label"]) if use_weighted_sampler else None

    loaders: dict[str, Any] = {
        "train": DataLoader(
            train_ds,
            batch_size=t_cfg.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=t_cfg.num_workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=t_cfg.batch_size,
            shuffle=False,
            num_workers=t_cfg.num_workers,
            pin_memory=pin_memory,
        ),
    }
    if test_df is not None:
        test_ds = FracAtlasDataset(test_df, transform=eval_tf)
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=t_cfg.batch_size,
            shuffle=False,
            num_workers=t_cfg.num_workers,
            pin_memory=pin_memory,
        )
    return loaders


def create_loss_function(
    train_labels: Any,
    *,
    use_class_weights: bool,
    device: Any,
) -> tuple[Any, float | None]:
    """Build ``BCEWithLogitsLoss`` with optional class-imbalance ``pos_weight``."""
    torch = _import_torch()
    if not use_class_weights:
        return torch.nn.BCEWithLogitsLoss(), None

    weights = compute_class_weights(train_labels)
    pos_weight_val = float(weights["bce_pos_weight"])
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight), pos_weight_val


def _run_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    *,
    optimizer: Any | None = None,
    use_amp: bool = False,
    scaler: Any | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run one training or evaluation epoch and return ``(mean_loss, y_true, y_prob)``."""
    torch = _import_torch()
    is_train = optimizer is not None
    model.train(is_train)

    amp_enabled = bool(use_amp and device.type == "cuda")
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            targets = labels.float().view(-1, 1).to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = int(images.shape[0])
            total_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size

            probs = torch.sigmoid(logits.detach().float()).cpu().numpy().ravel()
            all_probs.append(probs)
            all_targets.append(targets.detach().cpu().numpy().ravel())

    mean_loss = total_loss / max(total_samples, 1)
    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.float32)
    y_prob = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float32)
    return mean_loss, y_true, y_prob


def predict_dataloader(
    model: Any,
    loader: Any,
    device: Any,
    *,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Run inference over a DataLoader and collect labels, logits, probabilities, and latency."""
    torch = _import_torch()
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")

    all_targets: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    total_samples = 0
    start_time = time.perf_counter()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
            logits_np = logits.detach().float().cpu().numpy().ravel()
            probs_np = (1.0 / (1.0 + np.exp(-logits_np))).astype(np.float64)

            all_logits.append(logits_np)
            all_probs.append(probs_np)
            all_targets.append(labels.detach().cpu().numpy().ravel())
            total_samples += int(images.shape[0])

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - start_time
    mean_latency_ms = (elapsed_sec * 1000.0) / max(total_samples, 1)

    return {
        "y_true": np.concatenate(all_targets) if all_targets else np.array([], dtype=np.float32),
        "y_logit": np.concatenate(all_logits) if all_logits else np.array([], dtype=np.float32),
        "y_prob": np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float64),
        "num_samples": total_samples,
        "elapsed_seconds": round(elapsed_sec, 4),
        "mean_latency_ms_per_image": round(mean_latency_ms, 4),
    }


def _selection_score(val_loss: float, val_metrics: dict[str, Any]) -> tuple[str, float]:
    """Select ROC-AUC when defined, otherwise negative validation loss."""
    roc_auc = val_metrics.get("roc_auc")
    if roc_auc is not None:
        return "val_roc_auc", float(roc_auc)
    return "neg_val_loss", float(-val_loss)


def _train_stage(
    *,
    model: Any,
    stage: StageConfig,
    train_loader: Any,
    val_loader: Any,
    criterion: Any,
    device: Any,
    config: dict[str, Any],
    training_cfg: TrainingConfig,
    checkpoint_path: Path,
    best_global_score: float,
    best_global_ckpt_path: Path,
) -> tuple[list[dict[str, Any]], float, float, Path]:
    torch = _import_torch()
    if stage.epochs <= 0:
        return [], -float("inf"), best_global_score, checkpoint_path

    if stage.freeze_backbone:
        param_counts = freeze_backbone(model)
    else:
        param_counts = unfreeze_last_n_blocks(model, stage.unfreeze_last_n_blocks)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError(f"Stage '{stage.name}' has no trainable parameters.")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=stage.learning_rate,
        weight_decay=training_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(stage.epochs, 1),
    )
    amp_enabled = bool(training_cfg.mixed_precision and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    logger.info(
        "Starting %s | epochs=%d lr=%.2e trainable=%d/%d device=%s amp=%s",
        stage.name,
        stage.epochs,
        stage.learning_rate,
        param_counts["trainable"],
        param_counts["total"],
        device.type,
        amp_enabled,
    )

    history: list[dict[str, Any]] = []
    best_stage_score = -float("inf")
    patience_counter = 0

    for epoch in range(1, stage.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_true, train_prob = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            use_amp=amp_enabled,
            scaler=scaler,
        )
        val_loss, val_true, val_prob = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            use_amp=amp_enabled,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_metrics = compute_binary_metrics(train_true, train_prob, threshold=0.5)
        val_metrics = compute_binary_metrics(val_true, val_prob, threshold=0.5)
        metric_name, score = _selection_score(val_loss, val_metrics)
        epoch_sec = time.perf_counter() - t0

        record: dict[str, Any] = {
            "stage": stage.name,
            "epoch": epoch,
            "lr": current_lr,
            "epoch_seconds": round(epoch_sec, 3),
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_roc_auc": train_metrics["roc_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "train_pr_auc": train_metrics["pr_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1_at_0_5": val_metrics["f1"],
            "selection_metric": metric_name,
            "selection_score": round(score, 6),
        }
        history.append(record)

        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f val_loss=%.4f val_auc=%s val_pr_auc=%s lr=%.2e (%.1fs)",
            stage.name,
            epoch,
            stage.epochs,
            train_loss,
            val_loss,
            f"{val_metrics['roc_auc']:.4f}" if val_metrics["roc_auc"] is not None else "n/a",
            f"{val_metrics['pr_auc']:.4f}" if val_metrics["pr_auc"] is not None else "n/a",
            current_lr,
            epoch_sec,
        )

        if score > best_stage_score:
            best_stage_score = score
            patience_counter = 0
            save_checkpoint(
                model,
                checkpoint_path,
                config,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=score,
                metadata_extra={"stage": stage.name, "selection_metric": metric_name},
            )
            if score > best_global_score:
                best_global_score = score
                save_checkpoint(
                    model,
                    best_global_ckpt_path,
                    config,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_metric=score,
                    metadata_extra={"stage": stage.name, "selection_metric": metric_name},
                )
        else:
            patience_counter += 1
            if patience_counter >= training_cfg.early_stopping_patience:
                logger.info(
                    "Early stopping triggered in %s at epoch %d (patience=%d).",
                    stage.name,
                    epoch,
                    training_cfg.early_stopping_patience,
                )
                break

    return history, best_stage_score, best_global_score, best_global_ckpt_path


def train_two_stage(
    config: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    output_dir: str | Path,
    pretrained_override: bool | None = None,
    device_override: str | None = None,
    use_weighted_sampler: bool = False,
) -> dict[str, Any]:
    """Execute Stage 1 (frozen head) and Stage 2 (partial fine-tuning) training.

    Saves:
        - ``stage1_best.pth``
        - ``stage2_best.pth``
        - ``best_model.pth`` (best checkpoint across both stages)
        - ``training_history.json``
        - ``training_summary.json`` (includes validation-selected threshold)
    """
    training_cfg = TrainingConfig.from_config(config)
    set_global_seed(training_cfg.seed)

    device_spec = device_override if device_override is not None else training_cfg.device
    device = resolve_device(device_spec)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = build_dataloaders(
        train_df=train_df,
        val_df=val_df,
        config=config,
        use_weighted_sampler=use_weighted_sampler,
        device_type=device.type,
    )

    # Avoid double-correcting imbalance if WeightedRandomSampler is explicitly enabled
    apply_pos_weight = training_cfg.use_class_weights and not use_weighted_sampler
    criterion, pos_weight_val = create_loss_function(
        train_df["label"],
        use_class_weights=apply_pos_weight,
        device=device,
    )

    model = build_model(
        config,
        pretrained_override=pretrained_override,
        freeze_backbone_override=True,
        device=str(device),
    )

    stage1_ckpt = out_dir / "stage1_best.pth"
    stage2_ckpt = out_dir / "stage2_best.pth"
    best_ckpt = out_dir / "best_model.pth"

    history_s1, best_s1_score, best_global_score, best_ckpt = _train_stage(
        model=model,
        stage=training_cfg.stage1,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        device=device,
        config=config,
        training_cfg=training_cfg,
        checkpoint_path=stage1_ckpt,
        best_global_score=-float("inf"),
        best_global_ckpt_path=best_ckpt,
    )

    # Start Stage 2 from best Stage 1 checkpoint
    if stage1_ckpt.is_file():
        model, _ = load_checkpoint(stage1_ckpt, device=str(device))

    history_s2, best_s2_score, best_global_score, best_ckpt = _train_stage(
        model=model,
        stage=training_cfg.stage2,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        device=device,
        config=config,
        training_cfg=training_cfg,
        checkpoint_path=stage2_ckpt,
        best_global_score=best_global_score,
        best_global_ckpt_path=best_ckpt,
    )

    full_history = history_s1 + history_s2
    history_path = out_dir / "training_history.json"
    history_path.write_text(json.dumps(full_history, indent=2) + "\n", encoding="utf-8")

    # Select classification threshold on validation set ONLY using best overall checkpoint
    best_model, best_payload = load_checkpoint(best_ckpt, device=str(device))
    val_preds = predict_dataloader(
        best_model,
        loaders["val"],
        device,
        use_amp=training_cfg.mixed_precision,
    )
    threshold_info = select_best_threshold(
        val_preds["y_true"],
        val_preds["y_prob"],
        metric=training_cfg.threshold_selection_metric,
    )
    val_metrics_best_thr = compute_binary_metrics(
        val_preds["y_true"],
        val_preds["y_prob"],
        threshold=float(threshold_info["threshold"]),
    )

    # Update best_model.pth metadata with the validation-selected threshold
    save_checkpoint(
        best_model,
        best_ckpt,
        config,
        epoch=best_payload.get("epoch"),
        best_metric=best_payload.get("best_metric"),
        metadata_extra={
            **(best_payload.get("metadata", {}).get("extra") or {}),
            "selected_threshold": threshold_info,
            "val_metrics_at_selected_threshold": val_metrics_best_thr,
            "pos_weight_used": pos_weight_val,
            "weighted_sampler_used": use_weighted_sampler,
        },
    )

    summary: dict[str, Any] = {
        "device": str(device),
        "seed": training_cfg.seed,
        "training_config": asdict(training_cfg),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "pos_weight_used": pos_weight_val,
        "weighted_sampler_used": use_weighted_sampler,
        "parameter_counts_final": count_parameters(best_model),
        "stage1_best_score": None if best_s1_score == -float("inf") else round(best_s1_score, 6),
        "stage2_best_score": None if best_s2_score == -float("inf") else round(best_s2_score, 6),
        "best_global_score": None
        if best_global_score == -float("inf")
        else round(best_global_score, 6),
        "best_checkpoint_path": str(best_ckpt.resolve()),
        "history_path": str(history_path.resolve()),
        "selected_threshold": threshold_info,
        "val_metrics_at_selected_threshold": val_metrics_best_thr,
    }
    summary_path = out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

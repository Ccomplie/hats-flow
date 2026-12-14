from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from data import adapt_batch, build_loaders
from models import EMAShadow, HATSFlow

PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def select_amp_dtype(dataset_name: str, device: torch.device) -> torch.dtype | None:
    """Use native BF16 on Ampere+ GPUs; FP32 on heavy-tailed datasets or CPU; FP16 on older GPUs."""
    if device.type != "cuda":
        return None
    if torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    if dataset_name.lower() in ("wikipedia", "taxi"):
        return None
    return torch.float16


def build_model(config: dict, loaders: dict, device: torch.device) -> HATSFlow:
    raw = next(iter(loaders["train"]))
    batch = adapt_batch(raw, device)
    return HATSFlow(
        seq_len=config["data"]["seq_len"],
        pred_len=config["data"]["pred_len"],
        num_variates=batch["x_history"].size(-1),
        time_dim=batch["time_history"].size(-1),
        config=config,
    ).to(device)


def save_checkpoint(path: Path, model_state: dict, config: dict, epoch: int, metric: float) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state": model_state,
            "config": config,
            "epoch": epoch,
            "validation_metric": metric,
        },
        tmp,
    )
    tmp.replace(path)


def run_source_stage(
    model: HATSFlow,
    loaders: dict,
    device: torch.device,
    config: dict,
    run_dir: Path,
) -> dict:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.source.parameters():
        p.requires_grad_(True)

    training = config["training"]
    epochs = int(training["source_epochs"])
    lr = float(training["source_learning_rate"])
    grad_clip = float(training["grad_clip_norm"])
    params = list(model.source.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=float(training["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * float(training["min_lr_ratio"])
    )

    best_metric = math.inf
    best_epoch = None
    best_state = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for raw in loaders["train"]:
            batch = adapt_batch(raw, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.source_loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite source training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            optimizer.step()
            bs = batch["x_history"].size(0)
            total += loss.item() * bs
            count += bs
        train_loss = total / count
        scheduler.step()

        model.eval()
        val_total, val_count = 0.0, 0
        with torch.no_grad():
            for raw in loaders["val"]:
                batch = adapt_batch(raw, device)
                val_loss = model.source_loss(batch)
                if not torch.isfinite(val_loss):
                    raise FloatingPointError("nonfinite source validation loss")
                bs = batch["x_history"].size(0)
                val_total += val_loss.item() * bs
                val_count += bs
        validation_loss = val_total / val_count

        if validation_loss < best_metric - float(training["min_delta"]):
            best_metric = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        record = {
            "stage": "source",
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - epoch_started,
        }
        with (run_dir / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"model_state": best_state, "epoch": best_epoch}, run_dir / "source_best.pt")
    return {
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_validation": best_metric,
        "seconds": time.perf_counter() - started,
    }


def run_flow_stage(
    model: HATSFlow,
    loaders: dict,
    device: torch.device,
    config: dict,
    run_dir: Path,
) -> dict:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.velocity_field.parameters():
        p.requires_grad_(True)
    model.source.eval()

    training = config["training"]
    epochs = int(training["flow_epochs"])
    lr = float(training["learning_rate"])
    grad_clip = float(training["grad_clip_norm"])
    patience = int(training["patience"])
    min_delta = float(training["min_delta"])
    ema = EMAShadow(model.velocity_field, decay=float(training["ema_decay"]))
    eval_vf = copy.deepcopy(model.velocity_field).to(device).eval()

    params = list(model.velocity_field.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=float(training["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * float(training["min_lr_ratio"])
    )

    amp_dtype = select_amp_dtype(config["data"]["name"], device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_metric = math.inf
    best_epoch = None
    best_vf_state = None
    stale_epochs = 0
    started = time.perf_counter()
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    val_seed = int(config["seed"]) + int(config["evaluation"]["validation_seed_offset"])

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.velocity_field.train()
        model.source.eval()
        total, count = 0.0, 0
        for raw in loaders["train"]:
            batch = adapt_batch(raw, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.cfm_loss(batch, amp_dtype=amp_dtype)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite cfm training loss")
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                optimizer.step()
            ema.update()
            bs = batch["x_history"].size(0)
            total += loss.item() * bs
            count += bs
        train_loss = total / count
        scheduler.step()

        ema.copy_to(eval_vf)
        eval_vf.eval()
        val_total, val_count = 0.0, 0
        with torch.no_grad(), torch.random.fork_rng(devices=cuda_devices):
            set_seed(val_seed)
            for raw in loaders["val"]:
                batch = adapt_batch(raw, device)
                val_loss = model.cfm_loss(batch, velocity_field=eval_vf, amp_dtype=amp_dtype)
                if not torch.isfinite(val_loss):
                    raise FloatingPointError("nonfinite cfm validation loss")
                bs = batch["x_history"].size(0)
                val_total += val_loss.item() * bs
                val_count += bs
        validation_loss = val_total / val_count

        if validation_loss < best_metric - min_delta:
            best_metric = validation_loss
            best_epoch = epoch
            best_vf_state = copy.deepcopy(eval_vf.state_dict())
            stale_epochs = 0
            merged_state = {
                **{f"source.{k}": v for k, v in model.source.state_dict().items()},
                **{f"velocity_field.{k}": v for k, v in best_vf_state.items()},
            }
            save_checkpoint(run_dir / "best.pt", merged_state, config, epoch, validation_loss)
        else:
            stale_epochs += 1

        record = {
            "stage": "cfm",
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - epoch_started,
        }
        with (run_dir / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

        if stale_epochs >= patience:
            break

    if best_vf_state is not None:
        model.velocity_field.load_state_dict(best_vf_state)
        save_checkpoint(run_dir / "best.pt", model.state_dict(), config, best_epoch or 0, best_metric)

    return {
        "epochs": epoch,
        "best_epoch": best_epoch,
        "best_validation": best_metric,
        "seconds": time.perf_counter() - started,
    }


def train(config: dict, seed: int | None = None, output_dir: str | None = None) -> Path:
    if seed is not None:
        config["seed"] = int(seed)
    run_name = f"{config['name']}_s{config['seed']}"
    config["run_name"] = run_name

    set_seed(config["seed"])
    torch.set_float32_matmul_precision("high")
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")

    output_root = Path(output_dir or config["output_root"])
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    )

    _, loaders = build_loaders(config, PROJECT_ROOT)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(config, loaders, device)
    training = config["training"]

    summary = {
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "velocity_parameter_count": sum(p.numel() for p in model.velocity_field.parameters()),
        "stages": {},
    }

    # Stage 1: Train history-adaptive trajectory Gaussian source
    summary["stages"]["source"] = run_source_stage(model, loaders, device, config, run_dir)

    # Stage 2: Freeze source; train conditional flow velocity field with EMA
    set_seed(config["seed"] + int(training["flow_seed_offset"]))
    summary["stages"]["cfm"] = run_flow_stage(model, loaders, device, config, run_dir)

    if not (run_dir / "best.pt").exists():
        save_checkpoint(run_dir / "best.pt", model.state_dict(), config, 0, math.nan)
    summary["peak_cuda_memory_gb"] = (
        torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
    )
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HATS-Flow (two-stage source + conditional flow).")
    parser.add_argument("--config", required=True, help="Path to dataset YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    args = parser.parse_args()
    run_dir = train(load_config(args.config), seed=args.seed, output_dir=args.output_dir)
    print(f"Saved run to {run_dir}")


if __name__ == "__main__":
    main()

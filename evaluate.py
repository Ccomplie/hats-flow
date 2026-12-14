from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from data import BenchmarkWindowsDataset, adapt_batch, build_loaders
from metrics import MetricAccumulator, OriginalScaleMetrics
from train import PROJECT_ROOT, build_model, load_config, select_amp_dtype, set_seed


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


@torch.no_grad()
def evaluate_mode(
    model,
    loader,
    device: torch.device,
    config: dict,
    use_flow: bool,
    solver: str = "euler",
    nfe: int = 16,
) -> dict:
    evaluation = config["evaluation"]
    accumulator = MetricAccumulator(
        num_bins=evaluation["qice_bins"],
        interval_levels=evaluation["interval_levels"],
        variogram_power=evaluation["variogram_power"],
    )
    has_original_scale = isinstance(loader.dataset, BenchmarkWindowsDataset)
    original_metrics = OriginalScaleMetrics() if has_original_scale else None
    amp_dtype = select_amp_dtype(config["data"]["name"], device)

    model.eval()
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for raw in loader:
        batch = adapt_batch(raw, device)
        target = batch["x_future"]
        samples = model.sample(
            batch,
            num_samples=int(evaluation["num_samples"]),
            use_flow=use_flow,
            solver=solver,
            nfe=nfe if use_flow else None,
            chunk_size=int(evaluation["sample_chunk_size"]),
            amp_dtype=amp_dtype,
        )
        accumulator.update(samples, target)

        if original_metrics is not None:
            raw_target = torch.from_numpy(
                loader.dataset.raw_targets(original_metrics.num_origins, len(target))
            )
            raw_samples = loader.dataset.inverse_tensor(samples.detach().cpu().double())
            original_metrics.update(raw_samples, raw_target)

    result = accumulator.finalize()
    if original_metrics is not None:
        result.update(original_metrics.finalize())
    result.update(
        {
            "seconds": time.perf_counter() - started,
            "num_origins": accumulator.num_origins,
            "num_samples": int(evaluation["num_samples"]),
            "solver": solver if use_flow else "source",
            "nfe": nfe if use_flow else 0,
            "peak_cuda_memory_gb": (
                torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
            ),
        }
    )
    return result


def evaluate(run_dir: Path, split: str = "test") -> dict:
    config = load_config(run_dir / "resolved_config.yaml")
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    _, loaders = build_loaders(config, PROJECT_ROOT)
    model = build_model(config, loaders, device)
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    eval_seed = int(config["seed"]) + int(config["evaluation"]["seed_offset"])
    euler_nfe = int(config["flow"]["nfe"])
    ab2_nfe = int(config["flow"]["ab2_nfe"])
    results = {
        "run_name": config.get("run_name", run_dir.name),
        "dataset": config["data"]["name"],
        "seed": config["seed"],
        "split": split,
        "checkpoint_epoch": checkpoint["epoch"],
        "results": {},
    }

    set_seed(eval_seed)
    source_metrics = evaluate_mode(model, loaders[split], device, config, use_flow=False)
    results["results"]["source"] = source_metrics
    print(json.dumps({"mode": "source", **source_metrics}), flush=True)

    set_seed(eval_seed)
    euler_metrics = evaluate_mode(
        model, loaders[split], device, config, use_flow=True, solver="euler", nfe=euler_nfe
    )
    results["results"]["hats_flow_euler"] = euler_metrics
    print(json.dumps({"mode": f"euler_{euler_nfe}", **euler_metrics}), flush=True)

    set_seed(eval_seed)
    ab2_metrics = evaluate_mode(
        model, loaders[split], device, config, use_flow=True, solver="ab2", nfe=ab2_nfe
    )
    results["results"]["hats_flow_ab2"] = ab2_metrics
    print(json.dumps({"mode": f"ab2_{ab2_nfe}", **ab2_metrics}), flush=True)

    output_name = "metrics.json" if split == "test" else f"metrics_{split}.json"
    write_json(run_dir / output_name, results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained HATS-Flow checkpoint.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Training output directory.")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    args = parser.parse_args()
    evaluate(args.run_dir, split=args.split)


if __name__ == "__main__":
    main()

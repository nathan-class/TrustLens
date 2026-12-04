import json
import os
from datetime import datetime, timezone

import numpy as np
import torch

from models.explain import (
    compute_attribution,
    load_quantus_inputs,
    normalize_attribution,
)


DEFAULT_METHODS = ("integrated_gradients", "gradcam", "lime")


def _require_quantus():
    try:
        import quantus
    except ImportError as exc:
        raise ImportError(
            "The 'quantus' package is required for Quantus evaluation. "
            "Install dependencies with 'pip install -r requirements.txt'."
        ) from exc
    return quantus


def _score_to_float(scores):
    """Reduce a Quantus per-sample score list/array to a finite float or None."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(np.mean(finite))


def _build_eval_cfg(cfg, method):
    """Return a config copy with optional lighter LIME sampling for sensitivity runs."""
    if method != "lime":
        return cfg

    lime_sens_samples = cfg.get("quantus", {}).get("lime_sensitivity_samples")
    if lime_sens_samples is None:
        return cfg

    return {
        **cfg,
        "explainability": {
            **cfg["explainability"],
            "lime_samples": int(lime_sens_samples),
        },
    }


def captum_explain_func(
    model,
    inputs,
    targets,
    method="integrated_gradients",
    cfg=None,
    device=None,
    **kwargs,
):
    """
    Quantus-compatible explain_func wrapping TrustLens's Captum attributions
    and normalization so robustness metrics evaluate normalized (B, 1, H, W) maps.
    """
    if cfg is None:
        raise ValueError("cfg must be passed via explain_func_kwargs")

    if device is None:
        device = next(model.parameters()).device

    eval_cfg = _build_eval_cfg(cfg, method)
    inputs_np = np.asarray(inputs, dtype=np.float32)
    targets_np = np.asarray(targets, dtype=np.int64).ravel()

    normalized_batch = []
    for i in range(inputs_np.shape[0]):
        tensor_i = torch.tensor(
            inputs_np[i : i + 1],
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        raw_attr = compute_attribution(
            model,
            tensor_i,
            int(targets_np[i]),
            method,
            eval_cfg,
        )
        normalized_batch.append(normalize_attribution(raw_attr))

    return np.stack(normalized_batch, axis=0)


def evaluate_quantus(
    model,
    npz_paths,
    cfg,
    device,
    methods=DEFAULT_METHODS,
    save_json=True,
):
    """
    Evaluate saved normalized Captum attributions (*_quantus.npz) with Quantus
    metrics across faithfulness, robustness, and complexity.
    """
    quantus = _require_quantus()

    if isinstance(npz_paths, (str, os.PathLike)):
        npz_paths = [npz_paths]

    model = model.to(device)
    model.eval()

    quantus_cfg = cfg.get("quantus", {})
    nr_runs = int(quantus_cfg.get("faithfulness_runs", 20))
    requested_subset = int(quantus_cfg.get("faithfulness_subset_size", 224))
    nr_samples = int(quantus_cfg.get("sensitivity_samples", 5))

    results = {}
    num_images = 0

    for method in methods:
        x_batch, y_batch, a_batch = load_quantus_inputs(npz_paths, method=method)
        num_images = int(x_batch.shape[0])

        spatial_size = int(x_batch.shape[-2] * x_batch.shape[-1])
        subset_size = min(requested_subset, max(1, spatial_size // 4))

        faithfulness_metric = quantus.FaithfulnessCorrelation(
            nr_runs=nr_runs,
            subset_size=subset_size,
            perturb_baseline="black",
            abs=False,
            normalise=False,
            return_aggregate=False,
            disable_warnings=True,
        )
        sensitivity_metric = quantus.MaxSensitivity(
            nr_samples=nr_samples,
            lower_bound=0.1,
            abs=False,
            normalise=False,
            return_aggregate=False,
            disable_warnings=True,
        )
        sparseness_metric = quantus.Sparseness(
            abs=True,
            normalise=False,
            return_aggregate=False,
            disable_warnings=True,
        )

        fc_scores = faithfulness_metric(
            model=model,
            x_batch=x_batch,
            y_batch=y_batch,
            a_batch=a_batch,
            device=device,
        )
        ms_scores = sensitivity_metric(
            model=model,
            x_batch=x_batch,
            y_batch=y_batch,
            a_batch=a_batch,
            device=device,
            explain_func=captum_explain_func,
            explain_func_kwargs={
                "method": method,
                "cfg": cfg,
                "device": device,
            },
        )
        sp_scores = sparseness_metric(
            model=model,
            x_batch=x_batch,
            y_batch=y_batch,
            a_batch=a_batch,
            device=device,
        )

        results[method] = {
            "faithfulness_correlation": _score_to_float(fc_scores),
            "max_sensitivity": _score_to_float(ms_scores),
            "sparseness": _score_to_float(sp_scores),
        }

    print("\n=== Quantus Evaluation Summary ===")
    for method, metrics in results.items():
        fc = metrics["faithfulness_correlation"]
        ms = metrics["max_sensitivity"]
        sp = metrics["sparseness"]
        fc_str = f"{fc:.4f}" if fc is not None else "n/a"
        ms_str = f"{ms:.4f}" if ms is not None else "n/a"
        sp_str = f"{sp:.4f}" if sp is not None else "n/a"
        print(
            f"  {method:22s} | "
            f"FaithfulnessCorr: {fc_str} | "
            f"MaxSensitivity: {ms_str} | "
            f"Sparseness: {sp_str}"
        )

    report_path = None
    if save_json:
        out_dir = quantus_cfg.get(
            "output_dir",
            cfg["explainability"]["output_dir"],
        )
        os.makedirs(out_dir, exist_ok=True)
        if len(npz_paths) == 1:
            stem = os.path.splitext(os.path.basename(npz_paths[0]))[0]
            filename = f"{stem}_eval.json"
        else:
            filename = "batch_quantus_eval.json"
        report_path = os.path.join(out_dir, filename)

        report_payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "architecture": cfg["model"]["architecture"].lower(),
            "checkpoint_path": cfg["model"]["checkpoint_path"],
            "npz_paths": [str(p) for p in npz_paths],
            "num_images": num_images,
            "metrics": results,
        }
        with open(report_path, "w") as f:
            json.dump(report_payload, f, indent=2)
        print(f"Saved Quantus evaluation report to {report_path}")

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "architecture": cfg["model"]["architecture"].lower(),
        "checkpoint_path": cfg["model"]["checkpoint_path"],
        "npz_paths": [str(p) for p in npz_paths],
        "num_images": num_images,
        "metrics": results,
        "report_path": report_path,
    }

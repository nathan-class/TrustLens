import argparse
import os
import yaml
import torch

from models.explain import resolve_quantus_npz_path
from models.model import build_model, load_checkpoint
from models.quantus_eval import DEFAULT_METHODS, evaluate_quantus


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate normalized Captum explanations with Quantus"
    )
    parser.add_argument(
        "--npz",
        nargs="+",
        default=None,
        help="Path(s) to saved *_quantus.npz files",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to explained fundus image (resolves *_quantus.npz from config)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="models/configs/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_METHODS),
        choices=list(DEFAULT_METHODS),
        help="Explanation methods to evaluate",
    )
    args = parser.parse_args()

    if not args.npz and not args.image:
        parser.error("Provide either --npz or --image")

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.npz:
        npz_paths = args.npz
    else:
        npz_paths = [resolve_quantus_npz_path(args.image, cfg)]

    for path in npz_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Quantus attribution file not found: {path}. "
                "Run models.scripts.run_explain first."
            )

    device = select_device()
    architecture = cfg["model"]["architecture"]

    model = build_model(
        architecture=architecture,
        num_classes=cfg["model"]["num_classes"],
        pretrained=False,
    )
    model = load_checkpoint(
        model,
        cfg["model"]["checkpoint_path"],
        device,
    )

    print(f"Running Quantus evaluation ({architecture}) on {device}")
    evaluate_quantus(
        model=model,
        npz_paths=npz_paths,
        cfg=cfg,
        device=device,
        methods=args.methods,
    )


if __name__ == "__main__":
    main()

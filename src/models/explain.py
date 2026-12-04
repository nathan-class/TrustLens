
import os
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from skimage.segmentation import slic

from captum.attr import (
    IntegratedGradients,
    LayerGradCam,
    Lime,
    LayerAttribution,
)
from captum.attr import visualization as viz
from captum._utils.models.linear_model import SkLearnLinearRegression

from models.dataset import get_transforms
from models.preprocessing.optic_disc import crop_optic_disc


def normalize_attribution(attr, positive_only=True, channel_first=True):
    """
    Collapse a Captum attribution map to a single channel and min-max
    normalize it to [0.0, 1.0] for Quantus evaluation.

    Accepts tensors or arrays of shape (1, C, H, W), (C, H, W),
    (H, W, C) (when channel_first=False), or (H, W), and returns a
    float32 array of shape (1, H, W).
    """
    if isinstance(attr, torch.Tensor):
        arr = attr.detach().cpu().numpy()
    else:
        arr = np.asarray(attr)

    arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(
                f"Expected batch size 1 for single-image normalization, got {arr.shape}"
            )
        arr = arr[0]

    if arr.ndim == 3:
        axis = 0 if channel_first else -1
        arr = np.sum(arr, axis=axis)
    elif arr.ndim != 2:
        raise ValueError(
            f"Expected 2D, 3D, or 4D attribution array, got shape {arr.shape}"
        )

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if positive_only:
        arr = np.maximum(arr, 0.0)

    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val - min_val > 1e-8:
        arr = (arr - min_val) / (max_val - min_val)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)

    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return arr[np.newaxis, :, :]


def load_quantus_inputs(npz_paths, method="integrated_gradients"):
    """
    Load one or more saved *_quantus.npz files into Quantus-ready batches:
      - x_batch: (N, C, H, W) float32
      - y_batch: (N,) int64
      - a_batch: (N, 1, H, W) float32 normalized to [0.0, 1.0]
    """
    if isinstance(npz_paths, (str, os.PathLike)):
        npz_paths = [npz_paths]

    if len(npz_paths) == 0:
        raise ValueError("npz_paths must contain at least one path")

    xs, ys, attrs = [], [], []
    for path in npz_paths:
        with np.load(path) as data:
            if method not in data:
                raise KeyError(
                    f"Method '{method}' not found in {path}. "
                    f"Available keys: {list(data.keys())}"
                )
            xs.append(data["x"].astype(np.float32, copy=False))
            ys.append(data["y"].astype(np.int64, copy=False))
            attrs.append(data[method].astype(np.float32, copy=False))

    x_batch = np.concatenate(xs, axis=0)
    y_batch = np.concatenate(ys, axis=0)
    a_batch = np.stack(attrs, axis=0)
    return x_batch, y_batch, a_batch


def resolve_quantus_npz_path(image_path, cfg):
    """Return the canonical *_quantus.npz output path for an image and config."""
    out_dir = cfg["explainability"]["output_dir"]
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    checkpoint_name = os.path.splitext(
        os.path.basename(cfg["model"]["checkpoint_path"])
    )[0]
    return os.path.join(out_dir, f"{base_name}_{checkpoint_name}_quantus.npz")


def _tensor_to_slic_image(input_tensor):
    """Convert an ImageNet-normalized (1, 3, H, W) tensor to [0, 1] HWC float32 for SLIC."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    hwc = np.transpose(input_tensor.squeeze(0).detach().cpu().numpy(), (1, 2, 0))
    return np.clip(hwc * std + mean, 0.0, 1.0).astype(np.float32)


def compute_attribution(
    model,
    input_tensor,
    target_class,
    method,
    cfg,
    orig_np=None,
):
    """
    Compute raw Captum attribution tensor (1, C, H, W) for a single input tensor.

    Supported methods: 'integrated_gradients', 'gradcam', 'lime'.
    """
    architecture = cfg["model"]["architecture"].lower()
    img_size = input_tensor.shape[-1]
    device = input_tensor.device

    if method == "integrated_gradients":
        ig = IntegratedGradients(model)
        baseline = torch.zeros_like(input_tensor)
        return ig.attribute(
            input_tensor,
            baselines=baseline,
            target=int(target_class),
            n_steps=cfg["explainability"]["ig_steps"],
        )

    if method == "gradcam":
        target_layer = get_gradcam_target_layer(model, architecture)
        gradcam = LayerGradCam(model, target_layer)
        attr_gc = gradcam.attribute(
            input_tensor,
            target=int(target_class),
            relu_attributions=True,
        )
        return LayerAttribution.interpolate(
            attr_gc,
            (img_size, img_size),
            interpolate_mode="bilinear",
        )

    if method == "lime":
        slic_image = orig_np if orig_np is not None else _tensor_to_slic_image(input_tensor)
        segments = slic(
            slic_image,
            n_segments=cfg["explainability"]["lime_segments"],
            compactness=10,
            sigma=1,
            start_label=0,
        )
        feature_mask = (
            torch.tensor(segments, dtype=torch.long)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )
        lime = Lime(
            model,
            interpretable_model=SkLearnLinearRegression(),
        )
        return lime.attribute(
            input_tensor,
            target=int(target_class),
            feature_mask=feature_mask,
            n_samples=cfg["explainability"]["lime_samples"],
            perturbations_per_eval=cfg["explainability"]["lime_batch_size"],
            baselines=0,
        )

    raise ValueError(f"Unsupported attribution method: {method}")


def _plot_attribution_panel(attr_np, orig_np, fig, ax, method, title):
    """Plot a Captum attribution panel, handling sparse or zero attributions safely."""
    positive_sum = np.maximum(np.sum(attr_np, axis=-1), 0.0)
    if float(positive_sum.max()) > 0.0:
        for outlier_perc in (2, 0):
            try:
                viz.visualize_image_attr(
                    attr_np,
                    orig_np,
                    method=method,
                    sign="positive",
                    plt_fig_axis=(fig, ax),
                    use_pyplot=False,
                    title=title,
                    outlier_perc=outlier_perc,
                )
                return
            except AssertionError:
                ax.clear()

    if method == "blended_heat_map":
        ax.imshow(orig_np)
    else:
        ax.imshow(
            np.zeros(orig_np.shape[:2], dtype=np.float32),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
    ax.set_title(f"{title}\n(no positive attributions)")
    ax.axis("off")


def get_gradcam_target_layer(model, architecture):
    """
    Select the appropriate Grad-CAM target layer
    for the chosen model architecture.
    """
    architecture = architecture.lower()

    if architecture == "resnet50":
        return model.layer4[-1]

    elif architecture == "densenet121":
        return model.features.norm5

    else:
        raise ValueError(
            f"Unsupported architecture for Grad-CAM: {architecture}"
        )


def explain_image(model, image_path, cfg, device):
    model = model.to(device)
    model.eval()

    architecture = cfg["model"]["architecture"].lower()
    img_size = cfg["data"]["image_size"]

    _, eval_tf = get_transforms(img_size)

    # 1. Load the original retinal image
    with Image.open(image_path) as image:
        raw_img = image.convert("RGB")

    # 2. Apply optic-disc-centered cropping
    # Uses the same automatic locator as dataset.py.
    # Does not require segmentation masks.
    crop_enabled = cfg["data"].get("crop_optic_disc", True)
    crop_fraction = cfg["data"].get("crop_fraction", 0.45)

    if crop_enabled:
        raw_img = crop_optic_disc(
            raw_img,
            crop_fraction=crop_fraction,
        )

    # 3. Resize the cropped image to the model input size
    raw_img = raw_img.resize((img_size, img_size))

    # Keep the image for Captum visualizations
    orig_np = np.array(raw_img)

    # Apply evaluation transforms and normalization
    input_tensor = eval_tf(raw_img).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    # 4. Classification inference
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)

        threshold = cfg["model"].get(
            "prediction_threshold", 0.5
        )

        pred_class = int(
            probs[0, 1].item() >= threshold
        )

        confidence = probs[0, pred_class].item()

    class_names = ["Non-Glaucoma", "Glaucoma"]

    print(f"Model: {architecture}")
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Optic-disc cropping: {crop_enabled}")

    print(
        f"Prediction: {class_names[pred_class]} "
        f"({confidence:.2%})"
    )

    # 5. Compute Captum attributions (IG, Grad-CAM, LIME)
    attr_ig = compute_attribution(
        model, input_tensor, pred_class, "integrated_gradients", cfg
    )
    attr_ig_np = np.transpose(
        attr_ig.squeeze(0).detach().cpu().numpy(),
        (1, 2, 0),
    )

    upsampled_gc = compute_attribution(
        model, input_tensor, pred_class, "gradcam", cfg
    )
    attr_gc_np = np.transpose(
        upsampled_gc.squeeze(0).detach().cpu().numpy(),
        (1, 2, 0),
    )

    attr_lime = compute_attribution(
        model, input_tensor, pred_class, "lime", cfg, orig_np=orig_np
    )
    attr_lime_np = np.transpose(
        attr_lime.squeeze(0).detach().cpu().numpy(),
        (1, 2, 0),
    )

    # 6. Normalize Captum attributions to single-channel [0, 1] maps for Quantus
    normalized_attrs = {
        "integrated_gradients": normalize_attribution(attr_ig),
        "gradcam": normalize_attribution(upsampled_gc),
        "lime": normalize_attribution(attr_lime),
    }

    input_np = input_tensor.detach().cpu().numpy().astype(np.float32)
    label_np = np.array([pred_class], dtype=np.int64)

    # 7. Save normalized Quantus bundle and side-by-side comparison plot
    out_dir = cfg["explainability"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    base_name = os.path.splitext(
        os.path.basename(image_path)
    )[0]

    checkpoint_name = os.path.splitext(
        os.path.basename(cfg["model"]["checkpoint_path"])
    )[0]

    save_path = os.path.join(
        out_dir,
        f"{base_name}_{checkpoint_name}_captum.png",
    )

    attr_save_path = resolve_quantus_npz_path(image_path, cfg)

    np.savez_compressed(
        attr_save_path,
        x=input_np,
        y=label_np,
        orig_image=orig_np,
        integrated_gradients=normalized_attrs["integrated_gradients"],
        gradcam=normalized_attrs["gradcam"],
        lime=normalized_attrs["lime"],
        confidence=np.float32(confidence),
        architecture=np.array(architecture),
        image_path=np.array(str(image_path)),
    )

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(orig_np)
    axes[0].set_title(
        f"{'Optic Disc Crop' if crop_enabled else 'Original'} "
        f"({architecture})\n"
        f"Pred: {class_names[pred_class]} ({confidence:.1%})"
    )
    axes[0].axis("off")

    _plot_attribution_panel(
        attr_ig_np,
        orig_np,
        fig,
        axes[1],
        method="heat_map",
        title="Integrated Gradients",
    )

    _plot_attribution_panel(
        attr_gc_np,
        orig_np,
        fig,
        axes[2],
        method="blended_heat_map",
        title=f"Grad-CAM ({architecture})",
    )

    _plot_attribution_panel(
        attr_lime_np,
        orig_np,
        fig,
        axes[3],
        method="blended_heat_map",
        title="LIME (Superpixels)",
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved explanation heatmap to {save_path}")
    print(f"Saved Quantus-normalized attributions to {attr_save_path}")

    return {
        "heatmap_path": save_path,
        "attributions_path": attr_save_path,
        "pred_class": pred_class,
        "confidence": confidence,
        "input_array": input_np,
        "orig_image": orig_np,
        "attributions": normalized_attrs,
    }

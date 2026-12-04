
import os
import yaml
import torch
import numpy as np
import pytest

from PIL import Image, ImageDraw
from models.dataset import REFUGEDataset, get_transforms
from models.model import build_model, load_checkpoint
from models.train import train_and_evaluate
from models.explain import (
    explain_image,
    load_quantus_inputs,
    normalize_attribution,
    resolve_quantus_npz_path,
)
from models.quantus_eval import captum_explain_func, evaluate_quantus


def _create_dummy_refuge(base_dir):
    """Creates a tiny 4-image synthetic REFUGE folder with textured retinal features."""
    rng = np.random.default_rng(42)
    for split in ("train", "val"):
        for cls_name in ("Glaucoma", "Non-Glaucoma"):
            folder = os.path.join(base_dir, split, cls_name)
            os.makedirs(folder, exist_ok=True)
            for i in range(2):
                # Textured background + bright simulated optic disc
                arr = rng.integers(40, 180, size=(224, 224, 3), dtype=np.uint8)
                img = Image.fromarray(arr)
                draw = ImageDraw.Draw(img)
                draw.ellipse((40, 80, 100, 140), fill=(245, 240, 210))
                img.save(os.path.join(folder, f"sample_{i}.jpg"))


@pytest.mark.parametrize("architecture", ["resnet50", "densenet121"])
def test_dataset_and_model_forward(tmp_path, architecture):
    _create_dummy_refuge(tmp_path)
    _, eval_tf = get_transforms(224)
    ds = REFUGEDataset(os.path.join(tmp_path, "train"), transform=eval_tf)
    assert len(ds) == 4

    model = build_model(
        architecture=architecture,
        num_classes=2,
        pretrained=False,
    )

    model.eval()
    sample_img, label, _ = ds[0]

    with torch.no_grad():
        logits = model(sample_img.unsqueeze(0))

    assert logits.shape == (1, 2)


@pytest.mark.parametrize("architecture", ["resnet50", "densenet121"])
def test_train_and_captum_explain_end_to_end(tmp_path, architecture):
    _create_dummy_refuge(tmp_path)

    with open("models/configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Override config to use temp directories and fast CI settings
    ckpt_path = os.path.join(
        tmp_path, "checkpoints", f"test_{architecture}.pth"
    )
    heatmap_dir = os.path.join(tmp_path, "heatmaps")

    cfg["data"]["train_dir"] = os.path.join(tmp_path, "train")
    cfg["data"]["val_dir"] = os.path.join(tmp_path, "val")
    cfg["data"]["image_size"] = 224
    cfg["data"]["batch_size"] = 2
    cfg["data"]["num_workers"] = 0

    # Select the architecture being tested
    cfg["model"]["architecture"] = architecture
    cfg["model"]["pretrained"] = False
    cfg["model"]["checkpoint_path"] = ckpt_path

    cfg["training"]["epochs"] = 1
    cfg["explainability"]["output_dir"] = heatmap_dir
    cfg["explainability"]["ig_steps"] = 5
    cfg["explainability"]["lime_segments"] = 10
    cfg["explainability"]["lime_samples"] = 15
    cfg["explainability"]["lime_batch_size"] = 5

    quantus_dir = os.path.join(tmp_path, "quantus")
    cfg["quantus"] = {
        "output_dir": quantus_dir,
        "faithfulness_runs": 2,
        "faithfulness_subset_size": 32,
        "sensitivity_samples": 2,
        "lime_sensitivity_samples": 10,
    }

    device = torch.device("cpu")
    train_tf, eval_tf = get_transforms(224)

    train_loader = torch.utils.data.DataLoader(
        REFUGEDataset(cfg["data"]["train_dir"], transform=train_tf),
        batch_size=2,
    )
    val_loader = torch.utils.data.DataLoader(
        REFUGEDataset(cfg["data"]["val_dir"], transform=eval_tf),
        batch_size=2,
    )

    # 1. Test 1-epoch training and checkpoint creation
    model = build_model(
        architecture=architecture,
        num_classes=2,
        pretrained=False,
    )

    train_and_evaluate(model, train_loader, val_loader, cfg, device)
    assert os.path.exists(ckpt_path)

    # 2. Test loading checkpoint and running IG, Grad-CAM, and LIME
    loaded_model = build_model(
        architecture=architecture,
        num_classes=2,
        pretrained=False,
    )

    loaded_model = load_checkpoint(loaded_model, ckpt_path, device)

    test_img = os.path.join(
        tmp_path, "val", "Glaucoma", "sample_0.jpg"
    )

    result = explain_image(loaded_model, test_img, cfg, device)

    expected_png = os.path.join(
        heatmap_dir, f"sample_0_test_{architecture}_captum.png"
    )
    expected_npz = os.path.join(
        heatmap_dir, f"sample_0_test_{architecture}_quantus.npz"
    )
    assert os.path.exists(expected_png)
    assert os.path.exists(expected_npz)
    assert result["heatmap_path"] == expected_png
    assert result["attributions_path"] == expected_npz

    for method in ("integrated_gradients", "gradcam", "lime"):
        attr = result["attributions"][method]
        assert attr.shape == (1, 224, 224)
        assert attr.dtype == np.float32
        assert np.all(np.isfinite(attr))
        assert attr.min() >= 0.0
        assert attr.max() <= 1.0

    x_batch, y_batch, a_batch = load_quantus_inputs(
        [expected_npz], method="integrated_gradients"
    )
    assert x_batch.shape == (1, 3, 224, 224)
    assert y_batch.shape == (1,)
    assert a_batch.shape == (1, 1, 224, 224)
    assert resolve_quantus_npz_path(test_img, cfg) == expected_npz

    # 3. Test Quantus explain_func wrapper and full Quantus evaluation
    wrapped_attr = captum_explain_func(
        loaded_model,
        x_batch,
        y_batch,
        method="gradcam",
        cfg=cfg,
        device=device,
    )
    assert wrapped_attr.shape == (1, 1, 224, 224)
    assert wrapped_attr.dtype == np.float32
    assert wrapped_attr.min() >= 0.0 and wrapped_attr.max() <= 1.0

    quantus_report = evaluate_quantus(
        loaded_model,
        [expected_npz],
        cfg,
        device,
    )
    assert os.path.exists(quantus_report["report_path"])
    for method in ("integrated_gradients", "gradcam", "lime"):
        assert method in quantus_report["metrics"]
        for metric_key in (
            "faithfulness_correlation",
            "max_sensitivity",
            "sparseness",
        ):
            assert metric_key in quantus_report["metrics"][method]


def test_normalize_attribution_variants():
    # 3-channel CHW tensor with negative values
    attr_3ch = torch.tensor(
        [[[[-2.0, 1.0], [0.5, 3.0]],
          [[0.5, 1.0], [0.5, 1.0]],
          [[0.5, 2.0], [0.0, 2.0]]]],
        dtype=torch.float32,
    )
    norm_3ch = normalize_attribution(attr_3ch)
    assert norm_3ch.shape == (1, 2, 2)
    assert norm_3ch.dtype == np.float32
    # Channel sums: [[-1.0, 4.0], [1.0, 6.0]] -> positive: [[0.0, 4.0], [1.0, 6.0]]
    np.testing.assert_allclose(
        norm_3ch[0],
        np.array([[0.0, 4.0 / 6.0], [1.0 / 6.0, 1.0]], dtype=np.float32),
        atol=1e-6,
    )

    # 1-channel Grad-CAM style tensor
    attr_1ch = torch.tensor([[[[1.0, 3.0], [5.0, 1.0]]]], dtype=torch.float32)
    norm_1ch = normalize_attribution(attr_1ch)
    assert norm_1ch.shape == (1, 2, 2)
    np.testing.assert_allclose(
        norm_1ch[0],
        np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float32),
        atol=1e-6,
    )

    # HWC numpy array
    attr_hwc = np.transpose(attr_3ch.squeeze(0).numpy(), (1, 2, 0))
    norm_hwc = normalize_attribution(attr_hwc, channel_first=False)
    np.testing.assert_allclose(norm_hwc, norm_3ch, atol=1e-6)

    # All-negative / constant map should safely return zeros without NaNs
    all_neg = torch.full((1, 3, 4, 4), -5.0)
    norm_zero = normalize_attribution(all_neg)
    assert norm_zero.shape == (1, 4, 4)
    assert np.all(norm_zero == 0.0)


def test_both_model_architectures():
    for architecture in ["resnet50", "densenet121"]:
        model = build_model(
            architecture=architecture,
            num_classes=2,
            pretrained=False,
        )

        model.eval()

        dummy_input = torch.randn(1, 3, 224, 224)

        with torch.no_grad():
            output = model(dummy_input)

        assert output.shape == (1, 2)

        print(f"{architecture} passed forward-pass test")
        
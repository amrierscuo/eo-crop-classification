"""Run one official U-TAE semantic checkpoint on a real PASTIS100 patch.

This is a technical smoke test, not a reported benchmark. It uses Fold 1's
published checkpoint and one patch from that checkpoint's official test fold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "utae-paps"
DATA_ROOT = PROJECT_ROOT / "data" / "direction1" / "pastis100" / "PASTIS-R"
WEIGHT_ROOT = PROJECT_ROOT / "models" / "direction1" / "upstream" / "utae-paps" / "UATE_zenodo"
OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "UTAE_SEMANTIC_SMOKE.json"


def relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def main() -> int:
    sys.path.insert(0, str(UPSTREAM_ROOT))
    from src.backbones.utae import UTAE
    from src.dataset import PASTIS_Dataset

    config = json.loads((WEIGHT_ROOT / "conf.json").read_text(encoding="utf-8"))
    dataset = PASTIS_Dataset(
        folder=str(DATA_ROOT),
        norm=True,
        target="semantic",
        folds=[5],
        reference_date=config["ref_date"],
    )
    (image, dates), target = dataset[0]

    model = UTAE(
        input_dim=10,
        encoder_widths=config["encoder_widths"],
        decoder_widths=config["decoder_widths"],
        out_conv=config["out_conv"],
        str_conv_k=config["str_conv_k"],
        str_conv_s=config["str_conv_s"],
        str_conv_p=config["str_conv_p"],
        agg_mode=config["agg_mode"],
        encoder_norm=config["encoder_norm"],
        n_head=config["n_head"],
        d_model=config["d_model"],
        d_k=config["d_k"],
        encoder=False,
        return_maps=False,
        pad_value=config["pad_value"],
        padding_mode=config["padding_mode"],
    )
    checkpoint = WEIGHT_ROOT / "Fold_1" / "model.pth.tar"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    incompatibility = model.load_state_dict(payload["state_dict"], strict=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    with torch.inference_mode():
        logits = model(
            image.unsqueeze(0).to(device),
            batch_positions=dates.unsqueeze(0).to(device),
        ).cpu()
    prediction = logits.argmax(dim=1).squeeze(0)
    valid = target != 19
    diagnostic_accuracy = float((prediction[valid] == target[valid]).float().mean())

    errors: list[str] = []
    if logits.shape != (1, 20, 128, 128):
        errors.append(f"Unexpected output shape: {list(logits.shape)}")
    if not torch.isfinite(logits).all():
        errors.append("Non-finite logits")

    record = {
        "audit_version": 1,
        "status": "verified" if not errors else "invalid",
        "scope": "technical smoke only; not a benchmark result",
        "upstream": relative(UPSTREAM_ROOT),
        "checkpoint": relative(checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "state_dict": {
            "missing_keys": list(incompatibility.missing_keys),
            "unexpected_keys": list(incompatibility.unexpected_keys),
        },
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "sample": {
            "official_test_fold": 5,
            "patch_id": int(dataset.id_patches[0]),
            "image_shape": list(image.shape),
            "date_count": len(dates),
            "target_shape": list(target.shape),
        },
        "output": {
            "logit_shape": list(logits.shape),
            "finite": bool(torch.isfinite(logits).all()),
            "predicted_classes": [int(value) for value in torch.unique(prediction)],
            "single_patch_valid_pixel_accuracy": diagnostic_accuracy,
        },
        "errors": errors,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "output": str(OUTPUT), "device": str(device)}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

from pathlib import Path

import torch

from model.model import ForensicAdaptiveHTRNetV3


ROOT = Path(__file__).resolve().parent

CHECKPOINT_DIR = (
    ROOT
    / "model"
    / "checkpoints"
)

BEST = (
    CHECKPOINT_DIR
    / "best_forensic_htr_adaptive_model_v3.pth"
)

LATEST = (
    CHECKPOINT_DIR
    / "latest_forensic_htr_adaptive_model_v3.pth"
)

checkpoint_path = (
    BEST
    if BEST.exists()
    else LATEST
)

if not checkpoint_path.exists():
    raise FileNotFoundError(
        "\nNo V3 checkpoint found.\n"
        "Copy best_forensic_htr_adaptive_model_v3.pth into:\n"
        f"{CHECKPOINT_DIR}\n"
    )

print(
    "Checkpoint:",
    checkpoint_path,
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False,
)

print(
    "Model name:",
    checkpoint.get(
        "model_name"
    ),
)

print(
    "Best epoch:",
    checkpoint.get(
        "best_epoch",
        checkpoint.get(
            "epoch"
        ),
    ),
)

print(
    "Validation CER:",
    checkpoint.get(
        "best_val_cer"
    ),
)

print(
    "Validation WER:",
    checkpoint.get(
        "best_val_wer"
    ),
)

model = ForensicAdaptiveHTRNetV3(
    num_classes=int(
        checkpoint[
            "num_classes"
        ]
    )
)

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model.eval()

height = int(
    checkpoint.get(
        "img_height",
        64,
    )
)

dummy = torch.randn(
    1,
    1,
    height,
    800,
)

length = torch.tensor(
    [200],
    dtype=torch.long,
)

with torch.no_grad():
    output = model(
        dummy,
        length,
    )

print(
    "Forward-pass shape:",
    tuple(
        output.shape
    ),
)

print(
    "MODEL VERIFICATION PASSED"
)

from pathlib import Path

import torch

from pi3.models.pi3 import Pi3
from pi3.utils.paths import WEIGHTS_DIR


DEFAULT_CHECKPOINT = WEIGHTS_DIR / "pytorch_model.bin"


def load_model(checkpoint, device):
    """Load a complete WAT3R state dict. Refuse partial or random initialization."""
    path = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(f"Missing WAT3R checkpoint: {path}. See README.md for setup.")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    model = Pi3()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)

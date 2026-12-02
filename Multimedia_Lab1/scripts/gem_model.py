"""Single-scale VGG16-GeM descriptors for Multimedia Lab 1.

Based on the retrieval implementation by Filip Radenović, Giorgos Tolias,
and Ondřej Chum. Fine-Tuning CNN Image Retrieval with No Human Annotation,
IEEE TPAMI, 2019.

https://github.com/filipradenovic/cnnimageretrieval-pytorch
https://cmp.felk.cvut.cz/cnnimageretrieval/data/networks/retrieval-SfM-120k/retrievalSfM120k-vgg16-gem-b4dcdc6.pth
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from numpy.core.multiarray import _reconstruct
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F

from .download_resources import CHECKPOINT


CHECKPOINT_PATH = CHECKPOINT.path
DESCRIPTOR_DIM = 512
MAX_IMAGE_SIDE = 1024
EPSILON = 1e-6


class GeM(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.full((1,), 3.0))

    def forward(self, features: Tensor) -> Tensor:
        powered = features.clamp_min(EPSILON).pow(self.p)
        pooled = F.avg_pool2d(powered, features.shape[-2:])
        return pooled.pow(1.0 / self.p)


def vgg16_features() -> nn.Sequential:
    # The retrieval backbone ends at the last ReLU of the fifth VGG16 block.
    blocks = ((64, 64), (128, 128), (256, 256, 256), (512, 512, 512), (512, 512, 512))
    layers = []
    input_channels = 3
    for index, block in enumerate(blocks):
        for channels in block:
            layers.extend(
                (nn.Conv2d(input_channels, channels, kernel_size=3, padding=1), nn.ReLU(inplace=True))
            )
            input_channels = channels
        if index < len(blocks) - 1:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class VGG16GeM(nn.Module):
    def __init__(self, mean: list[float], std: list[float]):
        super().__init__()
        self.features = vgg16_features()
        self.pool = GeM()
        self.mean = tuple(mean)
        self.std = tuple(std)

    def forward(self, images: Tensor) -> Tensor:
        """Return one 512-dimensional descriptor per normalized RGB image."""
        pooled = self.pool(self.features(images))
        lengths = pooled.norm(p=2, dim=1, keepdim=True)
        return (pooled / (lengths + EPSILON)).flatten(1)

    def preprocess_image(self, path: str | Path) -> Tensor:
        """Convert a file to the RGB input tensor used for a single forward pass."""
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        width, height = rgb.size
        pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        chw = pixels.reshape(height, width, 3).permute(2, 0, 1).contiguous()
        tensor = chw.to(torch.float32).div_(255)
        mean = tensor.new_tensor(self.mean).view(3, 1, 1)
        std = tensor.new_tensor(self.std).view(3, 1, 1)
        return tensor.sub_(mean).div_(std)

    @torch.inference_mode()
    def describe_image(self, path: str | Path) -> Tensor:
        image = self.preprocess_image(path).unsqueeze(0)
        image = image.to(device=self.pool.p.device, dtype=self.pool.p.dtype)
        return self(image)[0]


def _legacy_dtype(spec, align=False, copy=False):
    # Older NumPy pickles represent the align flag with an integer.
    return np.dtype(spec, align=bool(align), copy=bool(copy))


def read_checkpoint(path: str | Path) -> dict:
    # The original checkpoint includes optional NumPy whitening arrays in its metadata.
    numpy_globals = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        (_legacy_dtype, "numpy.dtype"),
        np.ndarray,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(numpy_globals):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_model(checkpoint_path: str | Path = CHECKPOINT_PATH) -> VGG16GeM:
    checkpoint = read_checkpoint(checkpoint_path)
    metadata = checkpoint["meta"]
    configuration = (metadata["architecture"], metadata["pooling"], metadata["outputdim"])
    if configuration != ("vgg16", "gem", DESCRIPTOR_DIM):
        raise ValueError(f"Expected the authors' 512-dimensional VGG16-GeM checkpoint, got {configuration}.")
    if any(metadata.get(option, False) for option in ("local_whitening", "regional", "whitening")):
        raise ValueError("Expected global GeM pooling with whitening disabled.")

    model = VGG16GeM(metadata["mean"], metadata["std"])
    weights = checkpoint["state_dict"]
    model.load_state_dict(weights, strict=True)
    exponent = model.pool.p.item()
    if not math.isfinite(exponent) or exponent <= 0 or not torch.equal(model.pool.p, weights["pool.p"]):
        raise ValueError("The GeM pooling parameter must match the finite positive value in the checkpoint.")
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Verify VGG16-GeM descriptors on sample images.")
    parser.add_argument("images", nargs="+", type=Path, help="Image files to verify.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH, help="Authors' checkpoint file.")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    print(f"Loaded {args.checkpoint.name}")
    print(f"Strict load matched {len(model.state_dict())} tensors with 0 missing and 0 unexpected keys.")
    print(f"Pretrained GeM p = {model.pool.p.item():.16f}")
    print(f"RGB mean {model.mean} and standard deviation {model.std}")

    for path in args.images:
        descriptor = model.describe_image(path)
        finite = torch.isfinite(descriptor).all().item()
        norm = descriptor.norm().item()
        if descriptor.shape != (DESCRIPTOR_DIM,) or not finite or abs(norm - 1.0) > 1e-5:
            raise ValueError(f"Descriptor verification failed for {path.name}.")
        print(f"{path.name}  dimension={descriptor.numel()}  L2 norm={norm:.9f}  finite={finite}")


if __name__ == "__main__":
    main()

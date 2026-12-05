import os
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import psnr

def compute_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """
    Average the three channel PSNRs as in the training evaluation.
    Both inputs have shape [C, H, W] and values in [0, 1].
    """
    return psnr(img1, img2)

def calculate_folder_psnr(folder1, folder2, device="cuda"):
    files1 = sorted(os.listdir(folder1))
    files2 = sorted(os.listdir(folder2))

    assert len(files1) == len(files2), "The folders contain different numbers of images."

    transform = transforms.ToTensor()  # Convert to [C, H, W] with values in [0, 1].

    psnr_values = []
    for f1, f2 in zip(files1, files2):
        path1 = os.path.join(folder1, f1)
        path2 = os.path.join(folder2, f2)

        img1 = transform(Image.open(path1).convert("RGB")).to(device)
        img2 = transform(Image.open(path2).convert("RGB")).to(device)

        if img1.shape != img2.shape:
            raise ValueError(f"Image dimensions differ: {f1}, {f2}")

        score = compute_psnr(img1, img2)
        psnr_values.append(score)
        print(f"{f1} vs {f2}: PSNR = {score:.2f} dB")

    avg_psnr = sum(psnr_values) / len(psnr_values)
    print(f"\nMean PSNR: {avg_psnr:.2f} dB")
    return psnr_values, avg_psnr

# Usage example
if __name__ == "__main__":
    folder_a = ""  # Directory containing the rendered images.
    folder_b = ""  # Directory containing the corresponding ground-truth images.
    if not folder_a or not folder_b:
        raise SystemExit("Set folder_a and folder_b before running this example.")
    calculate_folder_psnr(folder_a, folder_b)

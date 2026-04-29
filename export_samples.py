"""
export_samples.py
-----------------
Export the first N test samples from MNIST as a binary file for infer.c.

Format:
  [4B uint32 N]
  For each sample:
    [28*28 float32 pixel values, normalised]
    [4B uint32 label]
"""

import sys, struct
import torch
from torchvision import datasets, transforms

def export(n=10, out_path="sample_images.bin"):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    ds = datasets.MNIST("./data", train=False, download=True, transform=tfm)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", n))
        for i in range(n):
            img, label = ds[i]
            arr = img.numpy().flatten().tolist()
            f.write(struct.pack(f"<{len(arr)}f", *arr))
            f.write(struct.pack("<I", label))

    print(f"[export_samples] Wrote {n} samples → {out_path}")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    out = sys.argv[2] if len(sys.argv) > 2 else "sample_images.bin"
    export(n, out)

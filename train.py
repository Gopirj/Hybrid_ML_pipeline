"""
train.py
--------
Hybrid Python/C training pipeline for MNIST classification.

Architecture:
  Input (1×28×28)
  → CustomConv2d [C] (1→16, 3×3, pad=1)  → BN → ReLU → MaxPool(2)   [14×14]
  → CustomConv2d [C] (16→32, 3×3, pad=1) → BN → ReLU → MaxPool(2)   [7×7]
  → Flatten
  → Linear(32*7*7 → 256) → BN1d → ReLU → Dropout(0.3)
  → Linear(256 → 10)

Convolution forward/backward is delegated to conv2d.c via ctypes.
Everything else (BN, Linear, optimizer, loss) uses PyTorch.
"""

import os, sys, ctypes, subprocess, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ── 0.  Compile conv2d.c → shared library ───────────────────────────────────

LIB_SRC  = os.path.join(os.path.dirname(__file__), "conv2d.c")
LIB_OUT  = os.path.join(os.path.dirname(__file__), "libconv2d.so")

def compile_lib():
    cmd = ["gcc", "-O3", "-march=native", "-ffast-math",
           "-shared", "-fPIC", "-o", LIB_OUT, LIB_SRC]
    print(f"[build] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print("[build] libconv2d.so ready")

if not os.path.exists(LIB_OUT) or \
   os.path.getmtime(LIB_SRC) > os.path.getmtime(LIB_OUT):
    compile_lib()

_lib = ctypes.CDLL(LIB_OUT)

# Prototype: conv2d_forward
_lib.conv2d_forward.restype  = None
_lib.conv2d_forward.argtypes = [
    ctypes.POINTER(ctypes.c_float),   # input
    ctypes.POINTER(ctypes.c_float),   # weight
    ctypes.POINTER(ctypes.c_float),   # bias  (may be NULL)
    ctypes.POINTER(ctypes.c_float),   # output
    ctypes.c_int, ctypes.c_int,       # N, C_in
    ctypes.c_int, ctypes.c_int,       # H,  W
    ctypes.c_int, ctypes.c_int,       # C_out, KH
    ctypes.c_int, ctypes.c_int,       # KW, stride
    ctypes.c_int,                     # padding
]

# Prototype: conv2d_backward
_lib.conv2d_backward.restype  = None
_lib.conv2d_backward.argtypes = [
    ctypes.POINTER(ctypes.c_float),   # grad_output
    ctypes.POINTER(ctypes.c_float),   # input
    ctypes.POINTER(ctypes.c_float),   # weight
    ctypes.POINTER(ctypes.c_float),   # grad_input
    ctypes.POINTER(ctypes.c_float),   # grad_weight
    ctypes.POINTER(ctypes.c_float),   # grad_bias (may be NULL)
    ctypes.c_int, ctypes.c_int,       # N, C_in
    ctypes.c_int, ctypes.c_int,       # H,  W
    ctypes.c_int, ctypes.c_int,       # C_out, KH
    ctypes.c_int, ctypes.c_int,       # KW, stride
    ctypes.c_int,                     # padding
]

def _ptr(t: torch.Tensor):
    """Return a ctypes float* pointing at the tensor's contiguous storage."""
    assert t.is_contiguous() and t.dtype == torch.float32
    return t.data_ptr(), ctypes.cast(t.data_ptr(),
                                     ctypes.POINTER(ctypes.c_float))

# ── 1.  Custom autograd Function ────────────────────────────────────────────

class CConv2dFunction(torch.autograd.Function):
    """Wraps the C conv2d_forward / conv2d_backward routines."""

    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding):
        x      = x.contiguous().float()
        weight = weight.contiguous().float()

        N, C_in, H, W   = x.shape
        C_out, _, KH, KW = weight.shape
        H_out = (H + 2 * padding - KH) // stride + 1
        W_out = (W + 2 * padding - KW) // stride + 1

        output = torch.zeros(N, C_out, H_out, W_out,
                             dtype=torch.float32, device='cpu')

        bias_c = bias.contiguous().float() if bias is not None else None
        bias_ptr = ctypes.cast(bias_c.data_ptr(),
                               ctypes.POINTER(ctypes.c_float)) \
                   if bias_c is not None else None

        _, x_ptr = _ptr(x)
        _, w_ptr = _ptr(weight)
        _, o_ptr = _ptr(output)

        _lib.conv2d_forward(
            x_ptr, w_ptr, bias_ptr, o_ptr,
            N, C_in, H, W,
            C_out, KH, KW,
            stride, padding
        )

        ctx.save_for_backward(x, weight)
        ctx.stride  = stride
        ctx.padding = padding
        ctx.has_bias = bias is not None
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight  = ctx.saved_tensors
        stride     = ctx.stride
        padding    = ctx.padding

        grad_output = grad_output.contiguous().float()

        N, C_in, H, W    = x.shape
        C_out, _, KH, KW = weight.shape

        grad_input  = torch.zeros_like(x)
        grad_weight = torch.zeros_like(weight)
        grad_bias   = torch.zeros(C_out, dtype=torch.float32) \
                      if ctx.has_bias else None

        _, go_ptr  = _ptr(grad_output)
        _, x_ptr   = _ptr(x)
        _, w_ptr   = _ptr(weight)
        _, gi_ptr  = _ptr(grad_input)
        _, gw_ptr  = _ptr(grad_weight)
        gb_ptr = ctypes.cast(grad_bias.data_ptr(),
                             ctypes.POINTER(ctypes.c_float)) \
                 if grad_bias is not None else None

        _lib.conv2d_backward(
            go_ptr, x_ptr, w_ptr,
            gi_ptr, gw_ptr, gb_ptr,
            N, C_in, H, W,
            C_out, KH, KW,
            stride, padding
        )

        return grad_input, grad_weight, grad_bias, None, None


# ── 2.  nn.Module that uses CConv2dFunction ──────────────────────────────────

class CustomConv2d(nn.Module):
    """Drop-in replacement for nn.Conv2d backed by conv2d.c"""

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, bias=True):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.kernel_size  = kernel_size
        self.stride       = stride
        self.padding      = padding

        # Kaiming uniform initialisation (same as PyTorch default)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_uniform_(self.weight, a=0.01)

        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        # CPU-only; move if needed
        if x.device.type != 'cpu':
            x = x.cpu()
        return CConv2dFunction.apply(
            x, self.weight, self.bias, self.stride, self.padding)


# ── 3.  Full network ─────────────────────────────────────────────────────────

class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1
        self.conv1 = CustomConv2d(1, 16, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(16)
        # Block 2
        self.conv2 = CustomConv2d(16, 32, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(32)
        # Classifier
        self.fc1   = nn.Linear(32 * 7 * 7, 256)
        self.bn3   = nn.BatchNorm1d(256)
        self.drop  = nn.Dropout(0.3)
        self.fc2   = nn.Linear(256, 10)

    def forward(self, x):
        # Convolutions run on CPU (C library); BN/pool/fc run wherever x lives
        x = x.cpu()
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)                       # 28→14
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)                       # 14→7
        x = x.flatten(1)
        x = F.relu(self.bn3(self.fc1(x)))
        x = self.drop(x)
        x = self.fc2(x)
        return x


# ── 4.  Data ─────────────────────────────────────────────────────────────────

def get_loaders(batch_size=128):
    tfm_train = transforms.Compose([
        transforms.RandomCrop(28, padding=2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    tfm_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST("./data", train=True,  download=True, transform=tfm_train)
    test_ds  = datasets.MNIST("./data", train=False, download=True, transform=tfm_test)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=2, pin_memory=False)
    test_dl  = DataLoader(test_ds,  batch_size=256,        shuffle=False,
                          num_workers=2, pin_memory=False)
    return train_dl, test_dl


# ── 5.  Training helpers ──────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += out.argmax(1).eq(labels).sum().item()
        total      += imgs.size(0)

        if (batch_idx + 1) % 100 == 0:
            print(f"  Epoch {epoch:02d} | step {batch_idx+1:4d}/{len(loader)} "
                  f"| loss {total_loss/total:.4f} | acc {100.*correct/total:.2f}%")

    return total_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out   = model(imgs)
        loss  = criterion(out, labels)
        total_loss += loss.item() * imgs.size(0)
        correct    += out.argmax(1).eq(labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, 100. * correct / total


# ── 6.  Main ──────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cpu")   # C library is CPU-only
    print(f"[info] using device: {device}")

    train_dl, test_dl = get_loaders(batch_size=128)

    model     = MnistCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc  = 0.0
    num_epochs = 15

    print("=" * 65)
    print(" Hybrid Python/C MNIST Training Pipeline")
    print(" Conv2d forward/backward: conv2d.c via ctypes")
    print("=" * 65)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_dl, optimizer,
                                      criterion, device, epoch)
        te_loss, te_acc = evaluate(model, test_dl, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch {epoch:02d}/{num_epochs} | "
              f"Train loss {tr_loss:.4f} acc {tr_acc:.2f}% | "
              f"Test loss {te_loss:.4f} acc {te_acc:.2f}% | "
              f"LR {scheduler.get_last_lr()[0]:.5f} | "
              f"Time {elapsed:.1f}s")

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), "best_model.pt")
            print(f"  ✓ New best saved  ({best_acc:.2f}%)")

    print(f"\n[done] Best test accuracy: {best_acc:.2f}%")
    if best_acc >= 90.0:
        print("[PASS] ≥ 90% target achieved ✓")
    else:
        print("[FAIL] did not reach 90% – try more epochs or tune LR")

    # ── 7.  Run 10 sample predictions and log them ────────────────────────
    print("\n" + "=" * 65)
    print(" Sample predictions (10 test images)")
    print("=" * 65)

    model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
    model.eval()

    test_ds = datasets.MNIST("./data", train=False,
                             transform=transforms.Compose([
                                 transforms.ToTensor(),
                                 transforms.Normalize((0.1307,), (0.3081,))]))

    sample_indices = list(range(10))
    with torch.no_grad():
        for idx in sample_indices:
            img, label = test_ds[idx]
            out   = model(img.unsqueeze(0))
            pred  = out.argmax(1).item()
            conf  = F.softmax(out, dim=1)[0, pred].item()
            status = "✓" if pred == label else "✗"
            print(f"  Sample {idx:2d}: true={label}  pred={pred}  "
                  f"conf={conf*100:.1f}%  {status}")

    print("=" * 65)
    print("[python] logits for C inference verification:")
    with torch.no_grad():
        for idx in sample_indices:
            img, label = test_ds[idx]
            out   = model(img.unsqueeze(0))
            pred  = out.argmax(1).item()
            logits = out[0].tolist()
            print(f"  idx={idx} label={label} pred={pred} "
                  f"logits=[{', '.join(f'{v:.4f}' for v in logits)}]")


if __name__ == "__main__":
    main()

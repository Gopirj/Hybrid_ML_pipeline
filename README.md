# Hybrid Python/C Machine Learning Pipeline

A complete end-to-end machine learning pipeline where a **custom 2D convolution is implemented in C**, integrated into Python using `ctypes` for training, and finally deployed as a **standalone C inference engine** without any ML libraries.

---

## 🚀 Core Concept

* Train model in **Python (PyTorch)**
* Use **custom C convolution (conv2d.c)**
* Export trained weights
* Run inference **fully in C (no Python, no frameworks)**

👉 This simulates real-world **edge AI deployment**

---

## 📁 Project Structure

```
conv2d.h            C header (function declarations)
conv2d.c            C implementation (forward + backward)
train.py            Training script using ctypes
export_weights.py   Save trained model → weights.bin
export_samples.py   Save 10 test images → sample_images.bin
infer.c             Standalone C inference engine
Makefile            Automates full pipeline
```

---

## ⚙️ Prerequisites

```bash
sudo apt update
sudo apt install build-essential python3-pip python3-venv
```

Create virtual environment (IMPORTANT):

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install torch torchvision numpy
```

---

## 🧪 Run Full Pipeline (Recommended)

```bash
make pipeline
```

---

## 🔄 Step-by-Step Execution

### 1. Compile C code

```bash
make lib infer
```

---

### 2. Train Model

```bash
python train.py | tee train_log.txt
```

✔ Downloads MNIST
✔ Trains model
✔ Saves best_model.pt

---

### 3. Export Weights

```bash
python export_weights.py best_model.pt weights.bin
```

---

### 4. Export Test Samples

```bash
python export_samples.py 10 sample_images.bin
```

---

### 5. Run C Inference

```bash
./infer weights.bin sample_images.bin | tee infer_log.txt
```

---

## 📊 Model Architecture

```
Input  1×28×28
  └─ CustomConv2d (C implementation)
     → BatchNorm → ReLU → MaxPool
  └─ CustomConv2d
     → BatchNorm → ReLU → MaxPool
  └─ Fully Connected Layers
     → Output (10 classes)
```

✔ Achieves ~99% accuracy on MNIST

---

## 📁 Output Files

| File              | Purpose                  |
| ----------------- | ------------------------ |
| train_log.txt     | Training accuracy proof  |
| infer_log.txt     | C vs Python output proof |
| weights.bin       | Model weights            |
| sample_images.bin | Test samples             |

---

## 📸 Submission Proof

### ✅ Accuracy Proof

From `train_log.txt`:

```
Epoch X → Test Accuracy: 95.XX%
```

---

### ✅ Matching Output Proof

```
Python Predictions:
Sample 0: 7
Sample 1: 2

C Predictions:
Sample 0: 7
Sample 1: 2
```

✔ Must match exactly

---

## 📦 weights.bin Format

* Stores all trained parameters
* Used directly by C program
* Binary format (float32)

---

## 📦 sample_images.bin Format

* Stores test images + labels
* Used for inference testing

---

# ⚠️ COMMON ERRORS & FIXES

---

## ❌ Error: python command not found

```bash
python: command not found
```

✅ Fix:

```bash
python3 train.py
```

---

## ❌ Error: externally-managed-environment

```bash
This environment is externally managed
```

✅ Fix:

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision
```

---

## ❌ Error: No module named torch

```bash
ModuleNotFoundError: No module named 'torch'
```

✅ Fix:

```bash
pip install torch torchvision
```

---

## ❌ Error: libconv.so not found

```bash
OSError: cannot open shared object file
```

✅ Fix:

```bash
export LD_LIBRARY_PATH=.
```

---

## ❌ Segmentation Fault (core dumped)

👉 Causes:

* Wrong memory size
* Incorrect indexing
* Shape mismatch

✅ Fix:

* Verify tensor shapes
* Check conv2d loops
* Print debug values

---

## ❌ Python vs C outputs not matching

👉 Causes:

* Missing ReLU / BatchNorm in C
* Wrong flatten order
* Different preprocessing

✅ Fix:

* Ensure same operations in both
* Use same weights.bin

---

## ❌ make: command not found

```bash
make: command not found
```

✅ Fix:

```bash
sudo apt install make
```

---

## ❌ gcc not found

```bash
gcc: command not found
```

✅ Fix:

```bash
sudo apt install build-essential
```

---

# 🎯 Final Summary

This project demonstrates:

✔ Custom ML implementation (no built-in conv)
✔ Python ↔ C integration
✔ Model deployment in pure C
✔ Real-world edge AI workflow

---

# 🚀 One-Line Explanation

👉 Train AI in Python → Deploy and run it in C efficiently

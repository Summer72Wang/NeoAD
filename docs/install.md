# NeoAD Installation Guide

This document describes how to build the **`neoad`** environment for running all **NeoAD** components.

Tested configuration:

* **Python** 3.9.23
* **PyTorch**: 2.0.1+cu118
* **PyTorch CUDA** (build): 11.8
* **CUDA available**: True
* **mmcv-full**: 1.6.1
* **mmdet**: 2.26.0
* **mmseg**: 0.29.1
* **mmdet3d**: 1.0.0rc6

---

## 1. Create Conda Environment

```bash
conda create -n neoad python=3.9 -y
conda activate neoad
```

---

## 2. Upgrade pip

```bash
python -m pip install --upgrade pip
```

---

## 3. Install PyTorch 2.0.1 (CUDA 11.8)

```bash
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
```

---

## 4. Install mmcv-full 1.6.1 (Torch 2.0.1 + cu118)

```bash
pip install mmcv-full==1.6.1 \
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
```

---

## 5. Install Remaining Dependencies from `requirements.txt`

```bash
pip install -r requirements.txt
```

---

## 6. Sanity Check Versions

```bash
python - << 'PY'
import sys, torch, mmcv, mmdet, mmseg, mmdet3d

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("PyTorch CUDA (build):", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("mmcv-full:", mmcv.__version__)
print("mmdet:", mmdet.__version__)
print("mmseg:", mmseg.__version__)
print("mmdet3d:", mmdet3d.__version__)
PY
```


# Cosmos-Reason1 Environment (Python 3.10)

Cosmos-Reason1 runs in a separate conda environment from NeoAD because it uses **Python 3.10** and its own PyTorch/CUDA stack.  
The original environment was:

- **Env name**: `cosmos-reason1`
- **Python**: 3.10.8  
- **PyTorch**: 2.8.0+cu128  

---

## 1. Create Conda Environment

```bash
conda create -n cosmos-reason1 python=3.10.8 -y
conda activate cosmos-reason1
```

---

## 2. Upgrade pip

```bash
python -m pip install --upgrade pip
```

---

## 3. Install Dependencies from `requirements_cosmos.txt`

```bash
pip install -r requirements_cosmos.txt
```

---

### 4. Install `cosmos_reason1_utils` (Editable)

If you want to import Cosmos utilities from outside the `cosmos-reason1` folder (e.g., from NeoAD scripts), install the helper package in editable mode:

```bash
cd cosmos-reason1/cosmos_reason1_utils
pip install -e .
```

> If you only run the provided Cosmos scripts (e.g., `scripts/inference.py`) **from inside** the `cosmos-reason1` repo, this step is optional but recommended for cleaner imports.

---

### 5. Optional: Install Qwen2-VL Utilities (Only if Needed)

In most cases, you do **not** need to install Qwen2-VL as a package; it is used as a local dependency by the Cosmos scripts.
Only do this if you specifically want to import Qwen utilities in your own code:

```bash
cd cosmos-reason1/Qwen2-VL/qwen-vl-utils
pip install -e .
```

If you just use the standard Cosmos inference scripts, you can skip this step.

---
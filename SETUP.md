# Environment Setup & Dependencies

## Python Dependencies Explanation

| Package | Version | Purpose |
|---------|---------|---------|
| **torch** | >=2.0.0 | Core deep learning framework; efficient tensor operations & GPU support |
| **torchvision** | >=0.15.0 | Vision utilities; image transforms, pretrained models, ResNet backbones |
| **ultralytics** | >=8.0.0 | YOLOv8 implementation; object detection with pretrained weights |
| **clip** | via OpenAI | Vision-language model; image & text encoders with alignment |
| **Pillow** | >=9.0.0 | Image I/O and preprocessing (resize, crop, convert formats) |
| **numpy** | >=1.21.0 | Numerical operations; array handling for vision tasks |
| **matplotlib** | >=3.5.0 | Visualization; display images, bounding boxes, results |
| **scikit-image** | >=0.19.0 | Image processing; rescaling, normalization, morphology |
| **opencv-python** | >=4.6.0 | Video I/O & advanced image ops (optional; minimal usage) |
| **pytest** | >=7.0.0 | Unit testing framework (dev only) |

## Installation Steps

### 1. Create Virtual Environment
```bash
cd /Users/gowtham/Desktop/vision\ ground\ proj
python3.9 -m venv venv
source venv/bin/activate
```

### 2. Upgrade pip
```bash
pip install --upgrade pip setuptools wheel
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## Verification

Run the verification script to confirm all components work:
```bash
python scripts/verify_env.py
```

Expected output:
- ✓ PyTorch version and CUDA availability
- ✓ YOLOv8 model loading
- ✓ CLIP model loading
- ✓ Image loading and preprocessing
- ✓ Basic forward pass

## Notes

- **YOLOv8**: Automatically downloads pretrained weights on first use (~80MB)
- **CLIP**: Downloads pretrained weights on first use (~400MB)
- **GPU**: Scripts auto-detect GPU; CPU falls back automatically
- **Python 3.9+**: Required for modern PyTorch and type hints

#!/usr/bin/env python3
"""
Environment Verification Script

Validates that all required dependencies are installed and functional.
Run this after setting up the virtual environment.
"""

import sys
from pathlib import Path

# Color codes for output
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"


def print_success(msg: str):
    print(f"{GREEN}✓ {msg}{RESET}")


def print_error(msg: str):
    print(f"{RED}✗ {msg}{RESET}")


def print_warning(msg: str):
    print(f"{YELLOW}⚠ {msg}{RESET}")


def check_python_version():
    """Check Python 3.9+"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print_error(f"Python 3.9+ required, found {version.major}.{version.minor}")
        return False
    print_success(f"Python {version.major}.{version.minor}.{version.micro}")
    return True


def check_torch():
    """Check PyTorch installation and CUDA availability"""
    try:
        import torch
        print_success(f"PyTorch {torch.__version__}")
        
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print_success(f"CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print_warning("CUDA not available, will use CPU")
        
        return True
    except ImportError as e:
        print_error(f"PyTorch import failed: {e}")
        return False


def check_torchvision():
    """Check torchvision installation"""
    try:
        import torchvision
        print_success(f"torchvision {torchvision.__version__}")
        return True
    except ImportError as e:
        print_error(f"torchvision import failed: {e}")
        return False


def check_yolov8():
    """Check YOLOv8 installation and model loading"""
    try:
        from ultralytics import YOLO
        print_success("YOLOv8 (ultralytics) imported")
        
        # Try to load a small model
        print("  Loading YOLOv8n model (first time may download weights)...")
        model = YOLO("yolov8n.pt")
        print_success("YOLOv8n model loaded successfully")
        return True
    except Exception as e:
        print_error(f"YOLOv8 check failed: {e}")
        return False


def check_clip():
    """Check CLIP installation and model loading"""
    try:
        import clip
        import torch
        print_success("CLIP imported")
        
        # Try to load a model
        print("  Loading CLIP ViT-B/32 model (first time may download weights)...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device)
        print_success("CLIP ViT-B/32 model loaded successfully")
        return True
    except ImportError:
        # Fallback to open-clip
        try:
            import open_clip
            print_success("open_clip imported (using open-clip instead)")
            return True
        except ImportError as e:
            print_error(f"CLIP import failed: {e}")
            return False
    except Exception as e:
        print_error(f"CLIP model loading failed: {e}")
        return False


def check_image_libraries():
    """Check image processing libraries"""
    try:
        from PIL import Image
        print_success(f"Pillow (PIL) imported")
        
        import cv2
        print_success(f"OpenCV {cv2.__version__} imported")
        
        import skimage
        print_success(f"scikit-image imported")
        
        return True
    except ImportError as e:
        print_error(f"Image library import failed: {e}")
        return False


def check_numpy_matplotlib():
    """Check numpy and matplotlib"""
    try:
        import numpy as np
        print_success(f"NumPy {np.__version__}")
        
        import matplotlib
        print_success(f"Matplotlib {matplotlib.__version__}")
        
        return True
    except ImportError as e:
        print_error(f"NumPy/Matplotlib import failed: {e}")
        return False


def test_basic_forward_pass():
    """Test basic tensor operations"""
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Create a random tensor and perform operations
        x = torch.randn(2, 3, 224, 224, device=device)
        y = torch.relu(x)
        z = y.mean()
        
        print_success(f"Basic tensor operations work (device: {device})")
        return True
    except Exception as e:
        print_error(f"Tensor operation failed: {e}")
        return False


def main():
    """Run all checks"""
    print(f"\n{'='*60}")
    print(f"Vision-Language Grounding Environment Verification")
    print(f"{'='*60}\n")
    
    checks = [
        ("Python Version", check_python_version),
        ("PyTorch", check_torch),
        ("torchvision", check_torchvision),
        ("YOLOv8", check_yolov8),
        ("CLIP", check_clip),
        ("Image Libraries", check_image_libraries),
        ("NumPy & Matplotlib", check_numpy_matplotlib),
        ("Tensor Operations", test_basic_forward_pass),
    ]
    
    results = []
    for name, check_fn in checks:
        print(f"\n[{name}]")
        try:
            result = check_fn()
            results.append((name, result))
        except Exception as e:
            print_error(f"Unexpected error: {e}")
            results.append((name, False))
    
    # Summary
    print(f"\n{'='*60}")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    if passed == total:
        print_success(f"All checks passed! ({passed}/{total})")
        print(f"{'='*60}\n")
        return 0
    else:
        print_error(f"Some checks failed: {passed}/{total} passed")
        print(f"{'='*60}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())

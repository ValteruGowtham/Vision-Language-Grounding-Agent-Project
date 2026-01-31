#!/usr/bin/env python3
"""
Download sample images for testing

Downloads COCO sample images for testing YOLO and CLIP.
"""

import urllib.request
from pathlib import Path


SAMPLE_IMAGES = [
    # Pexels free images (license-free)
    ("https://images.pexels.com/photos/1108099/pexels-photo-1108099.jpeg?w=640", "dogs.jpg"),
    ("https://images.pexels.com/photos/1545743/pexels-photo-1545743.jpeg?w=640", "street.jpg"),
]


def download_samples(output_dir: str = "data/raw/images"):
    """Download sample images for testing"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Downloading sample images...")
    
    for url, filename in SAMPLE_IMAGES:
        dest = output_path / filename
        if dest.exists():
            print(f"  Already exists: {filename}")
            continue
        
        try:
            print(f"  Downloading: {filename}...")
            urllib.request.urlretrieve(url, dest)
            print(f"  Saved: {dest}")
        except Exception as e:
            print(f"  Failed to download {filename}: {e}")
    
    print("Done!")
    return list(output_path.glob("*.jpg"))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "data" / "raw" / "images"
    
    images = download_samples(str(output_dir))
    print(f"\nAvailable images: {[str(p) for p in images]}")

#!/usr/bin/env python3
"""
Dataset Validation and Splitting Utilities

This module provides:
1. Schema validation for annotations
2. Train/val/test splitting by image
3. Dataset statistics
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class BBox:
    """Bounding box representation"""
    x: float
    y: float
    width: float
    height: float
    
    def to_xyxy(self) -> Tuple[float, float, float, float]:
        """Convert to (x1, y1, x2, y2) format"""
        return (self.x, self.y, self.x + self.width, self.y + self.height)
    
    def to_xywh(self) -> Tuple[float, float, float, float]:
        """Return (x, y, width, height) format"""
        return (self.x, self.y, self.width, self.height)
    
    def to_normalized(self, img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """Normalize to [0, 1] range"""
        return (
            self.x / img_width,
            self.y / img_height,
            self.width / img_width,
            self.height / img_height
        )
    
    def is_valid(self, img_width: int, img_height: int) -> bool:
        """Check if bbox is within image bounds"""
        if self.width <= 0 or self.height <= 0:
            return False
        if self.x < 0 or self.y < 0:
            return False
        if self.x + self.width > img_width or self.y + self.height > img_height:
            return False
        return True


@dataclass
class Annotation:
    """Single grounding annotation"""
    id: str
    image_id: str
    query: str
    bbox: BBox
    category: Optional[str] = None
    difficulty: Optional[str] = None


@dataclass
class ImageInfo:
    """Image metadata"""
    id: str
    file_name: str
    width: int
    height: int


class GroundingDataset:
    """
    Vision-Language Grounding Dataset
    
    Handles loading, validation, and splitting of annotations.
    """
    
    def __init__(self, annotations_path: str):
        self.annotations_path = Path(annotations_path)
        self.data_root = self.annotations_path.parent
        
        self.images: Dict[str, ImageInfo] = {}
        self.annotations: List[Annotation] = []
        self.info: Dict = {}
        
        self._load()
    
    def _load(self):
        """Load annotations from JSON file"""
        with open(self.annotations_path, 'r') as f:
            data = json.load(f)
        
        # Load metadata
        self.info = data.get('info', {})
        
        # Load images
        for img in data.get('images', []):
            self.images[img['id']] = ImageInfo(
                id=img['id'],
                file_name=img['file_name'],
                width=img['width'],
                height=img['height']
            )
        
        # Load annotations
        for ann in data.get('annotations', []):
            bbox = BBox(
                x=ann['bbox']['x'],
                y=ann['bbox']['y'],
                width=ann['bbox']['width'],
                height=ann['bbox']['height']
            )
            self.annotations.append(Annotation(
                id=ann['id'],
                image_id=ann['image_id'],
                query=ann['query'],
                bbox=bbox,
                category=ann.get('category'),
                difficulty=ann.get('difficulty')
            ))
    
    def validate(self) -> List[str]:
        """
        Validate dataset integrity
        
        Returns:
            List of error messages (empty if valid)
        """
        errors = []
        seen_ids = set()
        
        for ann in self.annotations:
            # Check for duplicate IDs
            if ann.id in seen_ids:
                errors.append(f"Duplicate annotation ID: {ann.id}")
            seen_ids.add(ann.id)
            
            # Check image exists in metadata
            if ann.image_id not in self.images:
                errors.append(f"Annotation {ann.id} references unknown image: {ann.image_id}")
                continue
            
            img = self.images[ann.image_id]
            
            # Check image file exists
            img_path = self.data_root / img.file_name
            if not img_path.exists():
                errors.append(f"Image file not found: {img_path}")
            
            # Check bbox validity
            if not ann.bbox.is_valid(img.width, img.height):
                errors.append(
                    f"Invalid bbox in {ann.id}: {ann.bbox.to_xywh()} "
                    f"for image size ({img.width}, {img.height})"
                )
            
            # Check query is non-empty
            if not ann.query or not ann.query.strip():
                errors.append(f"Empty query in annotation: {ann.id}")
        
        return errors
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        categories = {}
        difficulties = {}
        queries_per_image = {}
        
        for ann in self.annotations:
            # Category distribution
            cat = ann.category or "unknown"
            categories[cat] = categories.get(cat, 0) + 1
            
            # Difficulty distribution
            diff = ann.difficulty or "unspecified"
            difficulties[diff] = difficulties.get(diff, 0) + 1
            
            # Queries per image
            queries_per_image[ann.image_id] = queries_per_image.get(ann.image_id, 0) + 1
        
        return {
            "num_images": len(self.images),
            "num_annotations": len(self.annotations),
            "avg_annotations_per_image": len(self.annotations) / max(len(self.images), 1),
            "categories": categories,
            "difficulties": difficulties
        }
    
    def split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        stratify_by: Optional[str] = None
    ) -> Tuple[List[Annotation], List[Annotation], List[Annotation]]:
        """
        Split dataset by image (not annotation)
        
        Args:
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            test_ratio: Fraction for testing
            seed: Random seed for reproducibility
            stratify_by: Field to stratify by ("category" or None)
        
        Returns:
            (train_annotations, val_annotations, test_annotations)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        random.seed(seed)
        
        # Group annotations by image
        image_to_anns: Dict[str, List[Annotation]] = {}
        for ann in self.annotations:
            if ann.image_id not in image_to_anns:
                image_to_anns[ann.image_id] = []
            image_to_anns[ann.image_id].append(ann)
        
        # Get list of image IDs and shuffle
        image_ids = list(image_to_anns.keys())
        random.shuffle(image_ids)
        
        # Calculate split points
        n = len(image_ids)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        # Split image IDs
        train_img_ids = set(image_ids[:train_end])
        val_img_ids = set(image_ids[train_end:val_end])
        test_img_ids = set(image_ids[val_end:])
        
        # Collect annotations for each split
        train_anns = [a for a in self.annotations if a.image_id in train_img_ids]
        val_anns = [a for a in self.annotations if a.image_id in val_img_ids]
        test_anns = [a for a in self.annotations if a.image_id in test_img_ids]
        
        return train_anns, val_anns, test_anns
    
    def export_split(
        self,
        output_dir: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42
    ):
        """Export train/val/test splits to separate JSON files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        train_anns, val_anns, test_anns = self.split(
            train_ratio, val_ratio, test_ratio, seed
        )
        
        def anns_to_dict(anns: List[Annotation]) -> List[Dict]:
            result = []
            for ann in anns:
                img = self.images[ann.image_id]
                result.append({
                    "id": ann.id,
                    "image_id": ann.image_id,
                    "image_path": img.file_name,
                    "image_width": img.width,
                    "image_height": img.height,
                    "query": ann.query,
                    "bbox": {
                        "x": ann.bbox.x,
                        "y": ann.bbox.y,
                        "width": ann.bbox.width,
                        "height": ann.bbox.height
                    },
                    "category": ann.category,
                    "difficulty": ann.difficulty
                })
            return result
        
        # Write splits
        for name, anns in [("train", train_anns), ("val", val_anns), ("test", test_anns)]:
            with open(output_path / f"{name}.json", 'w') as f:
                json.dump(anns_to_dict(anns), f, indent=2)
            print(f"Wrote {len(anns)} annotations to {name}.json")


def create_sample_dataset(output_path: str, num_images: int = 10):
    """
    Create a sample dataset for testing
    
    This generates synthetic annotations (no real images).
    Replace with real data for actual training.
    """
    
    categories = ["person", "car", "dog", "cat", "chair", "laptop", "cup", "book"]
    locations = ["on the left", "on the right", "in the center", "in the corner", "near the window"]
    colors = ["red", "blue", "black", "white", "brown", "green"]
    
    images = []
    annotations = []
    
    for i in range(num_images):
        img_id = f"img_{i+1:03d}"
        width = random.choice([640, 800, 1024, 1280])
        height = random.choice([480, 600, 768, 720])
        
        images.append({
            "id": img_id,
            "file_name": f"images/{i+1:06d}.jpg",
            "width": width,
            "height": height
        })
        
        # 1-3 annotations per image
        num_anns = random.randint(1, 3)
        for j in range(num_anns):
            ann_id = f"ann_{i+1:03d}_{j+1:02d}"
            cat = random.choice(categories)
            color = random.choice(colors)
            loc = random.choice(locations)
            
            # Generate random valid bbox
            bw = random.randint(50, min(300, width // 2))
            bh = random.randint(50, min(300, height // 2))
            bx = random.randint(0, width - bw)
            by = random.randint(0, height - bh)
            
            query = f"the {color} {cat} {loc}"
            
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "query": query,
                "bbox": {"x": bx, "y": by, "width": bw, "height": bh},
                "category": cat,
                "difficulty": random.choice(["easy", "medium", "hard"])
            })
    
    dataset = {
        "info": {
            "description": "Sample Vision-Language Grounding Dataset",
            "version": "1.0",
            "date_created": "2026-01-31",
            "num_images": len(images),
            "num_annotations": len(annotations)
        },
        "images": images,
        "annotations": annotations
    }
    
    with open(output_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Created sample dataset: {len(images)} images, {len(annotations)} annotations")
    return dataset


if __name__ == "__main__":
    # Demo: create sample and validate
    sample_path = Path(__file__).parent.parent / "data" / "sample_annotations.json"
    
    print("=" * 60)
    print("Dataset Utilities Demo")
    print("=" * 60)
    
    # Create sample dataset
    print("\n[1] Creating sample dataset...")
    create_sample_dataset(str(sample_path), num_images=20)
    
    # Load and validate
    print("\n[2] Loading and validating...")
    dataset = GroundingDataset(str(sample_path))
    
    # Note: validation will fail for missing images (expected in this demo)
    errors = dataset.validate()
    if errors:
        print(f"Validation found {len(errors)} issues (expected: image files don't exist)")
        for e in errors[:3]:
            print(f"  - {e}")
        if len(errors) > 3:
            print(f"  ... and {len(errors) - 3} more")
    
    # Show statistics
    print("\n[3] Dataset statistics:")
    stats = dataset.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Split dataset
    print("\n[4] Splitting dataset (70/15/15)...")
    train, val, test = dataset.split()
    print(f"  Train: {len(train)} annotations")
    print(f"  Val:   {len(val)} annotations")
    print(f"  Test:  {len(test)} annotations")
    
    # Export splits
    print("\n[5] Exporting splits...")
    processed_dir = Path(__file__).parent.parent / "data" / "processed"
    dataset.export_split(str(processed_dir))
    
    print("\n" + "=" * 60)
    print("Done! Check data/processed/ for split files.")
    print("=" * 60)

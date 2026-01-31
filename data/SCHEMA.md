# Dataset Schema for Vision-Language Grounding

## Overview

This document defines the data format for the vision-language grounding task.
The goal: given an image and a natural language query, predict the bounding box
of the object described by the query.

---

## 1. Dataset Schema

### Sample Structure

Each data sample represents **one grounding query** for an image:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | ✓ | Unique identifier for this annotation |
| `image_id` | string | ✓ | Unique identifier for the image |
| `image_path` | string | ✓ | Relative path to image file |
| `query` | string | ✓ | Natural language description of target object |
| `bbox` | object | ✓ | Ground truth bounding box |
| `bbox.x` | float | ✓ | Top-left x coordinate (pixels) |
| `bbox.y` | float | ✓ | Top-left y coordinate (pixels) |
| `bbox.width` | float | ✓ | Box width (pixels) |
| `bbox.height` | float | ✓ | Box height (pixels) |
| `image_width` | int | ✓ | Original image width |
| `image_height` | int | ✓ | Original image height |
| `category` | string | ○ | Object category (optional, for analysis) |
| `difficulty` | string | ○ | "easy" / "medium" / "hard" (optional) |

### Key Design Decisions

1. **One query per sample**: Simplifies training; an image can have multiple samples
2. **Absolute pixel coordinates**: Avoids normalization confusion; normalize at load time
3. **Natural language queries**: Varied phrasing (not just "the dog" but "brown dog on the left")
4. **Relative image paths**: Portable across machines

---

## 2. JSON Annotation Format

### File: `annotations.json`

```json
{
  "info": {
    "description": "Vision-Language Grounding Dataset",
    "version": "1.0",
    "date_created": "2026-01-31",
    "num_images": 100,
    "num_annotations": 250
  },
  "images": [
    {
      "id": "img_001",
      "file_name": "images/000001.jpg",
      "width": 640,
      "height": 480
    }
  ],
  "annotations": [
    {
      "id": "ann_001",
      "image_id": "img_001",
      "query": "the red car on the left side",
      "bbox": {
        "x": 50.0,
        "y": 120.0,
        "width": 200.0,
        "height": 150.0
      },
      "category": "car",
      "difficulty": "easy"
    }
  ]
}
```

### Alternative: Flat Format (Simpler)

For smaller datasets, a flat JSON array works well:

```json
[
  {
    "id": "ann_001",
    "image_id": "img_001",
    "image_path": "images/000001.jpg",
    "image_width": 640,
    "image_height": 480,
    "query": "the red car on the left side",
    "bbox": {"x": 50.0, "y": 120.0, "width": 200.0, "height": 150.0},
    "category": "car"
  }
]
```

---

## 3. Train/Test Split Strategy

### Recommended Split (for 100-300 images)

| Split | Percentage | Purpose |
|-------|------------|---------|
| Train | 70% | Model training |
| Val | 15% | Hyperparameter tuning, early stopping |
| Test | 15% | Final evaluation (never seen during training) |

### Split Rules

1. **Split by image, not annotation**: All annotations for one image go to same split
2. **Stratify by category**: Ensure each split has similar category distribution
3. **Reproducible**: Use fixed random seed for deterministic splits
4. **No overlap**: An image cannot appear in multiple splits

### Example Split (for 200 images)

```
Train: 140 images (~350 annotations)
Val:    30 images (~75 annotations)
Test:   30 images (~75 annotations)
```

---

## 4. Query Guidelines

### Good Queries (Natural & Diverse)

- "the black dog sitting near the couch"
- "a person wearing a red jacket"
- "the laptop on the wooden table"
- "leftmost chair in the room"
- "the cat behind the plant"

### Bad Queries (Avoid)

- "dog" (too simple, no context)
- "object at coordinates 50,120" (not natural language)
- "the thing" (too vague)

### Query Complexity Levels

| Difficulty | Example | Notes |
|------------|---------|-------|
| Easy | "the red car" | Single object, distinctive color |
| Medium | "the person on the left" | Requires spatial reasoning |
| Hard | "the cup next to the laptop behind the monitor" | Multiple spatial relations |

---

## 5. Directory Structure

```
data/
├── raw/
│   ├── images/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
│   └── annotations.json
├── processed/
│   ├── train.json
│   ├── val.json
│   └── test.json
└── README.md
```

---

## 6. Validation Checklist

Before training, verify:

- [ ] All image paths in annotations exist
- [ ] All bounding boxes are within image bounds
- [ ] No duplicate annotation IDs
- [ ] All required fields are present
- [ ] Queries are non-empty strings
- [ ] Bounding box dimensions are positive

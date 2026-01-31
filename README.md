# Vision-Language Grounding Project

A minimal, correct implementation of vision-language grounding using YOLOv8 and CLIP.

## Project Structure

```
vision_ground_proj/
├── data/                    # Datasets and annotations
│   ├── raw/                 # Original data
│   └── processed/           # Preprocessed data
├── src/                     # Core source code
│   ├── __init__.py
│   ├── models.py            # YOLO + CLIP models
│   ├── data_loader.py       # Data loading utilities
│   ├── trainer.py           # Training loop
│   └── utils.py             # Helpers (metrics, visualization)
├── scripts/                 # Standalone scripts
│   ├── verify_env.py        # Environment verification
│   ├── train.py             # Training entry point
│   └── inference.py         # Inference demo
├── notebooks/               # Jupyter notebooks (optional)
├── tests/                   # Unit tests
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── .gitignore              # Git ignore rules
```

## Installation

See SETUP.md for detailed environment setup and verification.

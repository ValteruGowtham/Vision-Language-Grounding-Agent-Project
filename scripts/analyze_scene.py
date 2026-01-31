#!/usr/bin/env python3
"""
Scene Analysis Script

Runs YOLO detection and converts to symbolic scene representation.

Usage:
    python scripts/analyze_scene.py image.jpg
    python scripts/analyze_scene.py image.jpg --output scene.json
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import YOLODetector
from scene import SceneBuilder


def main():
    parser = argparse.ArgumentParser(description="Analyze image and build scene representation")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--output", "-o", help="Output JSON file")
    parser.add_argument("--model", "-m", default="n", choices=["n", "s", "m", "l", "x"],
                        help="YOLO model size")
    parser.add_argument("--confidence", "-c", type=float, default=0.3,
                        help="Detection confidence threshold")
    parser.add_argument("--no-relations", action="store_true",
                        help="Skip computing spatial relations")
    parser.add_argument("--describe", "-d", action="store_true",
                        help="Print natural language description")
    
    args = parser.parse_args()
    
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    
    # Run detection
    print(f"Loading YOLO-{args.model}...")
    detector = YOLODetector(model_size=args.model, confidence_threshold=args.confidence)
    
    print(f"Processing: {args.image}")
    detection_result = detector.detect(args.image)
    print(f"Found {detection_result.num_detections} objects in {detection_result.inference_time_ms:.1f}ms")
    
    # Build scene representation
    builder = SceneBuilder(compute_relations=not args.no_relations)
    scene = builder.build_from_detections(detection_result)
    
    # Output
    if args.describe:
        print("\n" + scene.describe())
    
    if args.output:
        with open(args.output, "w") as f:
            f.write(scene.to_json())
        print(f"\nScene saved to: {args.output}")
    else:
        print("\n" + scene.to_json())


if __name__ == "__main__":
    main()

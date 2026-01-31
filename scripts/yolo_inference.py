#!/usr/bin/env python3
"""
YOLOv8 Inference Script

Run object detection on images and output structured JSON results.

Usage:
    python scripts/yolo_inference.py image.jpg
    python scripts/yolo_inference.py image.jpg --output results.json
    python scripts/yolo_inference.py images/*.jpg --confidence 0.5
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import YOLODetector


def main():
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 object detection on images"
    )
    parser.add_argument(
        "images", 
        nargs="+", 
        help="Image path(s) to process"
    )
    parser.add_argument(
        "--model", "-m",
        choices=["n", "s", "m", "l", "x"],
        default="n",
        help="Model size: n(ano), s(mall), m(edium), l(arge), x(large)"
    )
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.25,
        help="Confidence threshold (0-1)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output JSON file (default: print to stdout)"
    )
    parser.add_argument(
        "--classes",
        type=str,
        help="Filter to specific classes (comma-separated, e.g., 'person,car,dog')"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    # Initialize detector
    if not args.quiet:
        print(f"Loading YOLOv8-{args.model}...")
    
    detector = YOLODetector(
        model_size=args.model,
        confidence_threshold=args.confidence
    )
    
    # Process images
    all_results = []
    
    for image_path in args.images:
        if not Path(image_path).exists():
            print(f"Warning: Image not found: {image_path}", file=sys.stderr)
            continue
        
        if not args.quiet:
            print(f"Processing: {image_path}")
        
        result = detector.detect(image_path)
        
        # Filter by class names if specified
        if args.classes:
            class_filter = [c.strip() for c in args.classes.split(",")]
            result.detections = detector.filter_by_class(result, class_filter)
            result.num_detections = len(result.detections)
        
        all_results.append(result.to_dict())
        
        if not args.quiet:
            print(f"  Found {result.num_detections} objects in {result.inference_time_ms:.1f}ms")
    
    # Output results
    if len(all_results) == 1:
        output = all_results[0]
    else:
        output = {"results": all_results, "total_images": len(all_results)}
    
    json_output = json.dumps(output, indent=2)
    
    if args.output:
        with open(args.output, "w") as f:
            f.write(json_output)
        if not args.quiet:
            print(f"\nResults saved to: {args.output}")
    else:
        print("\n" + json_output)


if __name__ == "__main__":
    main()

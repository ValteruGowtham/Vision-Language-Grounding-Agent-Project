#!/usr/bin/env python3
"""
CLIP Grounding Script

Combines YOLO detection with CLIP matching to ground natural language queries.

Usage:
    python scripts/clip_ground.py image.jpg "the red car on the left"
    python scripts/clip_ground.py image.jpg "a person wearing blue" --output result.json
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import YOLODetector
from scene import SceneBuilder
from clip_encoder import CLIPEncoder, ground_query_in_scene


def main():
    parser = argparse.ArgumentParser(
        description="Ground natural language queries in images using YOLO + CLIP"
    )
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("query", help="Natural language query")
    parser.add_argument("--output", "-o", help="Output JSON file")
    parser.add_argument("--yolo-model", "-y", default="n", choices=["n", "s", "m", "l", "x"],
                        help="YOLO model size")
    parser.add_argument("--clip-model", "-c", default="ViT-B/32",
                        help="CLIP model name")
    parser.add_argument("--confidence", type=float, default=0.25,
                        help="YOLO confidence threshold")
    parser.add_argument("--top-k", "-k", type=int, default=5,
                        help="Show top K matches")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show detailed output")
    
    args = parser.parse_args()
    
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    
    # Load models
    print("Loading models...")
    yolo = YOLODetector(model_size=args.yolo_model, confidence_threshold=args.confidence)
    clip_enc = CLIPEncoder(model_name=args.clip_model)
    
    # Run detection
    print(f"\nProcessing: {args.image}")
    detections = yolo.detect(args.image)
    print(f"YOLO found {detections.num_detections} objects")
    
    if detections.num_detections == 0:
        print("No objects detected. Cannot ground query.")
        sys.exit(0)
    
    # Build scene
    builder = SceneBuilder()
    scene = builder.build_from_detections(detections)
    
    if args.verbose:
        print("\nDetected objects:")
        for obj in scene.objects:
            print(f"  [{obj.id}] {obj.class_name} ({obj.confidence:.0%}) "
                  f"@ {obj.spatial.horizontal_region.value}-{obj.spatial.vertical_region.value}")
    
    # Ground query
    print(f"\nGrounding query: \"{args.query}\"")
    result = ground_query_in_scene(clip_enc, args.query, args.image, scene)
    
    # Display results
    print("\n" + "=" * 50)
    print("GROUNDING RESULTS")
    print("=" * 50)
    
    if result.best_match:
        bm = result.best_match
        print(f"\n✓ Best Match: {bm.class_name}")
        print(f"  Similarity: {bm.similarity:.4f}")
        print(f"  Bounding Box: ({bm.bbox[0]:.0f}, {bm.bbox[1]:.0f}) → "
              f"({bm.bbox[2]:.0f}, {bm.bbox[3]:.0f})")
        
        # Get scene object for more details
        matched_obj = scene.objects[bm.object_id]
        print(f"  Position: {matched_obj.spatial.horizontal_region.value}-"
              f"{matched_obj.spatial.vertical_region.value}")
        print(f"  Size: {matched_obj.spatial.relative_size.value}")
    
    print(f"\nAll matches (top {min(args.top_k, len(result.all_matches))}):")
    for match in result.all_matches[:args.top_k]:
        bar = "█" * int(match.similarity * 20)
        print(f"  {match.rank}. {match.class_name:12} {match.similarity:+.3f} {bar}")
    
    # Save results
    if args.output:
        output_data = {
            "query": args.query,
            "image": args.image,
            "grounding_result": result.to_dict(),
            "scene": scene.to_dict()
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()

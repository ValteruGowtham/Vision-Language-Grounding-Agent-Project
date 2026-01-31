#!/usr/bin/env python3
"""
Full Grounding Pipeline with Spatial Reasoning

Combines YOLO detection + CLIP matching + Spatial reasoning.

Usage:
    python scripts/full_ground.py image.jpg "the cup on the left table"
    python scripts/full_ground.py image.jpg "the large dog near the person" --output result.json
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import YOLODetector
from scene import SceneBuilder
from clip_encoder import CLIPEncoder
from spatial_reasoning import SpatialReasoner


def main():
    parser = argparse.ArgumentParser(
        description="Ground queries using YOLO + CLIP + Spatial Reasoning"
    )
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("query", help="Natural language query")
    parser.add_argument("--output", "-o", help="Output JSON file")
    parser.add_argument("--yolo-model", "-y", default="n", choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--clip-model", "-c", default="ViT-B/32")
    parser.add_argument("--clip-weight", type=float, default=0.6,
                        help="Weight for CLIP score (0-1)")
    parser.add_argument("--spatial-weight", type=float, default=0.4,
                        help="Weight for spatial score (0-1)")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--verbose", "-v", action="store_true")
    
    args = parser.parse_args()
    
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    
    # Load models
    print("Loading models...")
    yolo = YOLODetector(model_size=args.yolo_model, confidence_threshold=args.confidence)
    clip_enc = CLIPEncoder(model_name=args.clip_model)
    reasoner = SpatialReasoner(
        clip_weight=args.clip_weight,
        spatial_weight=args.spatial_weight
    )
    
    # Step 1: Detect objects
    print(f"\n[1] Running YOLO detection on: {args.image}")
    detections = yolo.detect(args.image)
    print(f"    Found {detections.num_detections} objects")
    
    if detections.num_detections == 0:
        print("No objects detected. Cannot ground query.")
        sys.exit(0)
    
    # Step 2: Build scene representation
    print("\n[2] Building scene representation...")
    builder = SceneBuilder()
    scene = builder.build_from_detections(detections)
    
    if args.verbose:
        print("    Objects:")
        for obj in scene.objects:
            print(f"      [{obj.id}] {obj.class_name} "
                  f"({obj.spatial.horizontal_region.value}, "
                  f"{obj.spatial.vertical_region.value}, "
                  f"{obj.spatial.relative_size.value})")
    
    # Step 3: Encode regions with CLIP
    print("\n[3] Computing CLIP embeddings...")
    
    # Encode text query
    text_emb = clip_enc.encode_text(args.query)
    
    # Encode all object regions
    bboxes = [(o.bbox.x1, o.bbox.y1, o.bbox.x2, o.bbox.y2) for o in scene.objects]
    object_ids = [o.id for o in scene.objects]
    class_names = [o.class_name for o in scene.objects]
    
    image_embs = clip_enc.encode_regions(
        args.image, bboxes, object_ids, class_names, padding=0.1
    )
    
    # Compute CLIP similarities
    clip_results = clip_enc.compute_similarity(text_emb, image_embs)
    clip_scores = {r.object_id: r.similarity for r in clip_results}
    
    if args.verbose:
        print("    CLIP scores:")
        for r in clip_results:
            print(f"      [{r.object_id}] {r.class_name}: {r.similarity:.3f}")
    
    # Step 4: Apply spatial reasoning
    print(f"\n[4] Applying spatial reasoning...")
    print(f"    Query: \"{args.query}\"")
    
    result = reasoner.ground(args.query, scene, clip_scores)
    
    print(f"    Parsed constraints: {result['parsed']}")
    
    # Step 5: Display results
    print("\n" + "=" * 50)
    print("GROUNDING RESULT")
    print("=" * 50)
    
    if result["best_match"]:
        bm = result["best_match"]
        matched_obj = scene.objects[bm["object_id"]]
        
        print(f"\n✓ Best Match: {bm['class_name']} (object #{bm['object_id']})")
        print(f"  Combined Score: {bm['combined_score']:.4f}")
        print(f"    - CLIP Score:    {bm['clip_score']:.4f}")
        print(f"    - Spatial Score: {bm['spatial_score']:.4f}")
        print(f"  Position: {matched_obj.spatial.horizontal_region.value}-"
              f"{matched_obj.spatial.vertical_region.value}")
        print(f"  Size: {matched_obj.spatial.relative_size.value}")
        print(f"  Bounding Box: ({matched_obj.bbox.x1:.0f}, {matched_obj.bbox.y1:.0f}) → "
              f"({matched_obj.bbox.x2:.0f}, {matched_obj.bbox.y2:.0f})")
        
        if bm["constraint_details"]:
            print(f"  Constraint Satisfaction:")
            for k, v in bm["constraint_details"].items():
                status = "✓" if v > 0.5 else "○" if v > 0 else "✗"
                print(f"    {status} {k}: {v:.3f}")
        
        print(f"\nAll candidates ({result['num_candidates']}):")
        for cand in result["all_candidates"]:
            bar = "█" * int(cand["combined_score"] * 20)
            print(f"  {cand['object_id']}. {cand['class_name']:12} "
                  f"{cand['combined_score']:.3f} {bar}")
    else:
        print("\n✗ No match found")
    
    # Save results
    if args.output:
        output_data = {
            "query": args.query,
            "image": args.image,
            "result": result,
            "scene": scene.to_dict()
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()

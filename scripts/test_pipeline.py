#!/usr/bin/env python3
"""
Pipeline Test Script

Tests the end-to-end grounding pipeline with multiple instruction types.

Usage:
    python scripts/test_pipeline.py
    python scripts/test_pipeline.py --image path/to/image.jpg
    python scripts/test_pipeline.py --verbose
"""

import argparse
import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline import GroundingPipeline, PipelineConfig, setup_logging


# =============================================================================
# Test Cases
# =============================================================================

# Three instruction types to test:
# 1. Simple object reference (class only)
# 2. Positional reference (absolute position)
# 3. Relational reference (relative to another object)

TEST_QUERIES = {
    "simple": [
        # Type 1: Simple object references
        "a person",
        "the car",
        "a dog",
    ],
    "positional": [
        # Type 2: Absolute position references
        "the object on the left",
        "something in the center",
        "the person on the right side",
    ],
    "relational": [
        # Type 3: Relational references
        "the cup on the table",
        "the person near the car",
        "the dog next to the person",
    ],
    "complex": [
        # Bonus: Complex multi-constraint queries
        "the large object on the left",
        "the small cup near the laptop",
        "the person on the right side of the image",
    ]
}


def create_synthetic_scene():
    """
    Create a synthetic scene for testing when no image is provided
    
    Returns detections that simulate a real scene.
    """
    print("\n" + "=" * 60)
    print("Creating synthetic test scene...")
    print("=" * 60)
    
    # Synthetic detections simulating a living room scene
    detections = [
        # Left side
        {"class_name": "couch", "class_id": 57, "confidence": 0.92,
         "bbox": {"x1": 20, "y1": 200, "x2": 300, "y2": 450}},
        {"class_name": "person", "class_id": 0, "confidence": 0.89,
         "bbox": {"x1": 80, "y1": 100, "x2": 200, "y2": 400}},
        
        # Center
        {"class_name": "table", "class_id": 60, "confidence": 0.88,
         "bbox": {"x1": 300, "y1": 350, "x2": 500, "y2": 480}},
        {"class_name": "cup", "class_id": 41, "confidence": 0.75,
         "bbox": {"x1": 350, "y1": 300, "x2": 400, "y2": 360}},
        {"class_name": "laptop", "class_id": 63, "confidence": 0.91,
         "bbox": {"x1": 420, "y1": 320, "x2": 520, "y2": 400}},
        
        # Right side
        {"class_name": "chair", "class_id": 56, "confidence": 0.85,
         "bbox": {"x1": 550, "y1": 250, "x2": 700, "y2": 480}},
        {"class_name": "dog", "class_id": 16, "confidence": 0.78,
         "bbox": {"x1": 600, "y1": 400, "x2": 720, "y2": 500}},
        {"class_name": "person", "class_id": 0, "confidence": 0.82,
         "bbox": {"x1": 650, "y1": 80, "x2": 780, "y2": 380}},
    ]
    
    print(f"Created {len(detections)} synthetic objects:")
    for d in detections:
        print(f"  - {d['class_name']} ({d['confidence']:.0%})")
    
    return detections, 800, 600  # detections, width, height


def test_with_synthetic_scene(verbose: bool = False):
    """
    Test pipeline with synthetic scene (no real image/models needed)
    
    This tests the scene building, parsing, and reasoning logic.
    """
    from scene import SceneBuilder
    from spatial_reasoning import SpatialReasoner, QueryParser
    
    # Create synthetic scene
    detections, img_width, img_height = create_synthetic_scene()
    
    # Build scene
    builder = SceneBuilder()
    scene = builder.build_from_dict(detections, img_width, img_height)
    
    print("\n" + "-" * 60)
    print("Scene Objects with Spatial Attributes:")
    print("-" * 60)
    for obj in scene.objects:
        print(f"  [{obj.id}] {obj.class_name:10} | "
              f"{obj.spatial.horizontal_region.value:6}-{obj.spatial.vertical_region.value:6} | "
              f"{obj.spatial.relative_size.value:6}")
    
    # Test query parsing
    parser = QueryParser()
    reasoner = SpatialReasoner(clip_weight=0.5, spatial_weight=0.5)
    
    print("\n" + "=" * 60)
    print("TESTING QUERY TYPES")
    print("=" * 60)
    
    # Simulate CLIP scores (would come from real CLIP in production)
    # Higher scores for objects that match the query semantically
    clip_score_templates = {
        "person": {0: 0.10, 1: 0.42, 2: 0.08, 3: 0.15, 4: 0.12, 5: 0.09, 6: 0.11, 7: 0.38},
        "car": {0: 0.08, 1: 0.05, 2: 0.12, 3: 0.06, 4: 0.15, 5: 0.10, 6: 0.04, 7: 0.05},
        "dog": {0: 0.05, 1: 0.08, 2: 0.04, 3: 0.06, 4: 0.05, 5: 0.07, 6: 0.45, 7: 0.06},
        "cup": {0: 0.06, 1: 0.05, 2: 0.08, 3: 0.42, 4: 0.15, 5: 0.07, 6: 0.04, 7: 0.05},
        "table": {0: 0.10, 1: 0.05, 2: 0.40, 3: 0.12, 4: 0.15, 5: 0.08, 6: 0.04, 7: 0.05},
        "laptop": {0: 0.06, 1: 0.05, 2: 0.08, 3: 0.12, 4: 0.45, 5: 0.07, 6: 0.04, 7: 0.05},
        "chair": {0: 0.10, 1: 0.08, 2: 0.12, 3: 0.06, 4: 0.08, 5: 0.38, 6: 0.04, 7: 0.07},
        "couch": {0: 0.42, 1: 0.08, 2: 0.10, 3: 0.06, 4: 0.08, 5: 0.12, 6: 0.04, 7: 0.07},
        "default": {0: 0.12, 1: 0.15, 2: 0.14, 3: 0.13, 4: 0.12, 5: 0.11, 6: 0.10, 7: 0.13},
    }
    
    def get_clip_scores(query: str) -> dict:
        """Simulate CLIP scores based on query keywords"""
        for keyword, scores in clip_score_templates.items():
            if keyword in query.lower():
                return scores
        return clip_score_templates["default"]
    
    # Test each query type
    all_results = []
    
    for query_type, queries in TEST_QUERIES.items():
        print(f"\n{'─' * 60}")
        print(f"TYPE: {query_type.upper()}")
        print(f"{'─' * 60}")
        
        for query in queries:
            # Parse query
            parsed = parser.parse(query)
            
            # Get simulated CLIP scores
            clip_scores = get_clip_scores(query)
            
            # Run reasoning
            result = reasoner.ground(query, scene, clip_scores)
            
            # Display result
            print(f"\nQuery: \"{query}\"")
            if verbose:
                print(f"  Parsed: target={parsed.target_description}, "
                      f"pos={parsed.absolute_position}, "
                      f"rel={parsed.relative_constraints}")
            
            if result["best_match"]:
                bm = result["best_match"]
                obj = scene.objects[bm["object_id"]]
                print(f"  ✓ Best: [{bm['object_id']}] {bm['class_name']} "
                      f"(combined={bm['combined_score']:.3f})")
                print(f"    Position: {obj.spatial.horizontal_region.value}-"
                      f"{obj.spatial.vertical_region.value}")
                if verbose and bm["constraint_details"]:
                    print(f"    Constraints: {bm['constraint_details']}")
            else:
                print(f"  ✗ No match found")
            
            all_results.append({
                "type": query_type,
                "query": query,
                "result": result
            })
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    success_count = sum(1 for r in all_results if r["result"]["best_match"])
    total_count = len(all_results)
    
    print(f"Total queries tested: {total_count}")
    print(f"Successful groundings: {success_count}")
    print(f"Success rate: {success_count/total_count:.0%}")
    
    # By type
    for query_type in TEST_QUERIES:
        type_results = [r for r in all_results if r["type"] == query_type]
        type_success = sum(1 for r in type_results if r["result"]["best_match"])
        print(f"  {query_type:12}: {type_success}/{len(type_results)}")
    
    return all_results


def test_with_real_image(image_path: str, verbose: bool = False):
    """
    Test pipeline with a real image
    
    Requires models to be loaded.
    """
    print("\n" + "=" * 60)
    print(f"Testing with real image: {image_path}")
    print("=" * 60)
    
    # Check image exists
    if not Path(image_path).exists():
        print(f"Error: Image not found: {image_path}")
        return None
    
    # Setup pipeline
    logger = setup_logging(verbose=verbose)
    config = PipelineConfig(
        yolo_model_size="n",
        clip_model_name="ViT-B/32",
        clip_weight=0.6,
        spatial_weight=0.4
    )
    
    pipeline = GroundingPipeline(config=config, logger=logger)
    
    # Select test queries based on what might be in the image
    test_queries = [
        # Simple
        "a person",
        "an object",
        # Positional
        "the object on the left",
        "something on the right side",
        # Relational
        "the largest object",
        "the object in the center",
    ]
    
    print("\n" + "-" * 60)
    print("Running batch queries...")
    print("-" * 60)
    
    results = pipeline.run_batch(image_path, test_queries)
    
    # Display results
    for result in results:
        print(f"\nQuery: \"{result.query}\"")
        if result.success and result.best_match:
            bm = result.best_match
            print(f"  ✓ Best: {bm['class_name']} (score={bm['combined_score']:.3f})")
        else:
            print(f"  ✗ No match")
        print(f"  Duration: {result.total_duration_ms:.1f}ms")
    
    # Summary
    success_count = sum(1 for r in results if r.success and r.best_match)
    print(f"\nSuccess: {success_count}/{len(results)}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Test the grounding pipeline")
    parser.add_argument("--image", "-i", help="Path to test image (uses synthetic if not provided)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--output", "-o", help="Save results to JSON file")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("VISION-LANGUAGE GROUNDING PIPELINE TEST")
    print("=" * 60)
    
    if args.image:
        results = test_with_real_image(args.image, args.verbose)
    else:
        results = test_with_synthetic_scene(args.verbose)
    
    # Save results if requested
    if args.output and results:
        output_data = []
        for r in results:
            if hasattr(r, 'to_dict'):
                output_data.append(r.to_dict())
            else:
                output_data.append(r)
        
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

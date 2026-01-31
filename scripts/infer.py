#!/usr/bin/env python3
"""
Main Inference Script

The primary entry point for running the vision-language grounding pipeline.

Usage:
    python scripts/infer.py image.jpg "the red cup on the left table"
    python scripts/infer.py image.jpg "the person near the car" --verbose
    python scripts/infer.py image.jpg "find the dog" --output result.json
    
Examples:
    # Simple query
    python scripts/infer.py photo.jpg "a person"
    
    # Positional query
    python scripts/infer.py photo.jpg "the object on the left"
    
    # Relational query  
    python scripts/infer.py photo.jpg "the cup on the table"
    
    # Complex query
    python scripts/infer.py photo.jpg "the large dog near the person on the right"
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline import GroundingPipeline, PipelineConfig, setup_logging


def format_result(result, scene=None):
    """Format result for display"""
    lines = []
    lines.append("=" * 60)
    lines.append("GROUNDING RESULT")
    lines.append("=" * 60)
    
    lines.append(f"\nQuery: \"{result.query}\"")
    lines.append(f"Image: {result.image_path}")
    lines.append(f"Status: {'✓ Success' if result.success else '✗ Failed'}")
    lines.append(f"Total time: {result.total_duration_ms:.1f}ms")
    
    # Stage timing
    lines.append("\nStage Timing:")
    for stage_name, stage_result in result.stages.items():
        status = "✓" if stage_result.success else "✗"
        lines.append(f"  {status} {stage_name:12}: {stage_result.duration_ms:6.1f}ms")
    
    # Best match
    if result.best_match:
        bm = result.best_match
        lines.append("\n" + "-" * 40)
        lines.append("BEST MATCH")
        lines.append("-" * 40)
        lines.append(f"Object:      {bm['class_name']} (ID: {bm['object_id']})")
        lines.append(f"Combined:    {bm['combined_score']:.4f}")
        lines.append(f"  CLIP:      {bm['clip_score']:.4f}")
        lines.append(f"  Spatial:   {bm['spatial_score']:.4f}")
        
        bbox = bm.get('bbox', {})
        if bbox:
            lines.append(f"Bounding Box: ({bbox.get('x1', 0):.0f}, {bbox.get('y1', 0):.0f}) → "
                        f"({bbox.get('x2', 0):.0f}, {bbox.get('y2', 0):.0f})")
        
        if bm.get('constraint_details'):
            lines.append("\nConstraint Satisfaction:")
            for k, v in bm['constraint_details'].items():
                status = "✓" if v > 0.5 else "○" if v > 0 else "✗"
                lines.append(f"  {status} {k}: {v:.3f}")
    else:
        lines.append("\n✗ No match found")
    
    # All candidates
    if result.all_candidates:
        lines.append("\n" + "-" * 40)
        lines.append(f"ALL CANDIDATES ({len(result.all_candidates)})")
        lines.append("-" * 40)
        for i, cand in enumerate(result.all_candidates[:10]):  # Top 10
            bar_len = int(cand['combined_score'] * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            lines.append(f"  {i+1}. {cand['class_name']:12} {cand['combined_score']:.3f} {bar}")
    
    lines.append("\n" + "=" * 60)
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Ground natural language queries in images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s photo.jpg "a person"
  %(prog)s photo.jpg "the car on the left" --verbose
  %(prog)s photo.jpg "cup near the laptop" --output result.json
        """
    )
    
    # Required arguments
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("query", help="Natural language query")
    
    # Model options
    parser.add_argument("--yolo-model", "-y", default="n",
                        choices=["n", "s", "m", "l", "x"],
                        help="YOLO model size (default: n)")
    parser.add_argument("--clip-model", "-c", default="ViT-B/32",
                        help="CLIP model name (default: ViT-B/32)")
    
    # Weights
    parser.add_argument("--clip-weight", type=float, default=0.6,
                        help="Weight for CLIP similarity (0-1, default: 0.6)")
    parser.add_argument("--spatial-weight", type=float, default=0.4,
                        help="Weight for spatial constraints (0-1, default: 0.4)")
    
    # Detection options
    parser.add_argument("--confidence", type=float, default=0.25,
                        help="YOLO confidence threshold (default: 0.25)")
    
    # Output options
    parser.add_argument("--output", "-o", help="Save result to JSON file")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose logging")
    parser.add_argument("--debug", "-d", action="store_true",
                        help="Include debug info in output")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Minimal output (just the result)")
    parser.add_argument("--json", action="store_true",
                        help="Output as JSON instead of formatted text")
    
    args = parser.parse_args()
    
    # Validate image exists
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    
    # Setup logging
    if args.quiet:
        import logging
        logger = setup_logging(level=logging.WARNING)
    else:
        logger = setup_logging(verbose=args.verbose)
    
    # Configure pipeline
    config = PipelineConfig(
        yolo_model_size=args.yolo_model,
        yolo_confidence=args.confidence,
        clip_model_name=args.clip_model,
        clip_weight=args.clip_weight,
        spatial_weight=args.spatial_weight
    )
    
    # Create and run pipeline
    pipeline = GroundingPipeline(config=config, logger=logger)
    result = pipeline.run(args.image, args.query, return_debug=args.debug)
    
    # Output
    if args.json:
        print(result.to_json(include_debug=args.debug))
    else:
        print(format_result(result))
    
    # Save to file
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result.to_dict(include_debug=args.debug), f, indent=2)
        if not args.quiet:
            print(f"Result saved to: {args.output}")
    
    # Exit code based on success
    sys.exit(0 if result.success and result.best_match else 1)


if __name__ == "__main__":
    main()

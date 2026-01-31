#!/usr/bin/env python3
"""
Dataset Preparation Script

Usage:
    python scripts/prepare_data.py --generate-sample
    python scripts/prepare_data.py --validate data/annotations.json
    python scripts/prepare_data.py --split data/annotations.json --output data/processed
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_loader import GroundingDataset, create_sample_dataset


def main():
    parser = argparse.ArgumentParser(description="Dataset Preparation Utilities")
    parser.add_argument("--generate-sample", action="store_true",
                        help="Generate a sample dataset for testing")
    parser.add_argument("--validate", type=str, metavar="PATH",
                        help="Validate an annotations file")
    parser.add_argument("--split", type=str, metavar="PATH",
                        help="Split a dataset into train/val/test")
    parser.add_argument("--output", type=str, default="data/processed",
                        help="Output directory for splits")
    parser.add_argument("--num-images", type=int, default=100,
                        help="Number of images for sample generation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting")
    
    args = parser.parse_args()
    
    project_root = Path(__file__).parent.parent
    
    if args.generate_sample:
        output_path = project_root / "data" / "sample_annotations.json"
        print(f"Generating sample dataset with {args.num_images} images...")
        create_sample_dataset(str(output_path), num_images=args.num_images)
        print(f"Saved to: {output_path}")
        
        # Also validate and split
        dataset = GroundingDataset(str(output_path))
        stats = dataset.get_statistics()
        print(f"\nStatistics:")
        print(f"  Images: {stats['num_images']}")
        print(f"  Annotations: {stats['num_annotations']}")
        print(f"  Avg per image: {stats['avg_annotations_per_image']:.1f}")
        
        # Split
        processed_dir = project_root / "data" / "processed"
        dataset.export_split(str(processed_dir), seed=args.seed)
        
    elif args.validate:
        print(f"Validating: {args.validate}")
        dataset = GroundingDataset(args.validate)
        errors = dataset.validate()
        
        if errors:
            print(f"\n❌ Found {len(errors)} validation errors:")
            for e in errors[:10]:
                print(f"  - {e}")
            if len(errors) > 10:
                print(f"  ... and {len(errors) - 10} more")
            sys.exit(1)
        else:
            print("✅ Dataset is valid!")
            stats = dataset.get_statistics()
            print(f"\nStatistics:")
            for k, v in stats.items():
                print(f"  {k}: {v}")
                
    elif args.split:
        print(f"Splitting: {args.split}")
        dataset = GroundingDataset(args.split)
        
        output_dir = project_root / args.output
        dataset.export_split(str(output_dir), seed=args.seed)
        print(f"\nSplits saved to: {output_dir}")
        
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

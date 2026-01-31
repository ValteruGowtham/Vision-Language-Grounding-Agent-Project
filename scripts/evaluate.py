#!/usr/bin/env python3
"""
Evaluate Grounding Pipeline on a Dataset

Usage:
    python scripts/evaluate.py --dataset data/test.json --output results/eval_report.json
    python scripts/evaluate.py --dataset data/test.json --verbose
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
import json
from typing import List, Dict, Any, Optional, Tuple

from evaluation import (
    GroundingEvaluator,
    EvaluationReport,
    compute_iou,
    analyze_failure_cases
)


def load_dataset(dataset_path: str) -> List[Dict]:
    """Load evaluation dataset from JSON"""
    with open(dataset_path, 'r') as f:
        data = json.load(f)
    
    # Handle both list and dict formats
    if isinstance(data, dict):
        if "samples" in data:
            return data["samples"]
        elif "images" in data:
            return data["images"]
    return data


def create_sample_eval_dataset() -> List[Dict]:
    """
    Create sample evaluation dataset
    
    Format:
    {
        "id": "sample_001",
        "image_path": "images/sample.jpg",
        "query": "the red car on the left",
        "ground_truth": {
            "bbox": [x1, y1, x2, y2],
            "class": "car"
        }
    }
    """
    return [
        {
            "id": "eval_001",
            "image_path": "images/street_001.jpg",
            "query": "the red car",
            "ground_truth": {
                "bbox": [150, 200, 350, 320],
                "class": "car"
            }
        },
        {
            "id": "eval_002",
            "image_path": "images/street_001.jpg",
            "query": "the person on the left",
            "ground_truth": {
                "bbox": [50, 100, 120, 350],
                "class": "person"
            }
        },
        {
            "id": "eval_003",
            "image_path": "images/office_001.jpg",
            "query": "the laptop on the desk",
            "ground_truth": {
                "bbox": [300, 250, 500, 380],
                "class": "laptop"
            }
        },
        {
            "id": "eval_004",
            "image_path": "images/living_room.jpg",
            "query": "the cup near the books",
            "ground_truth": {
                "bbox": [420, 180, 470, 240],
                "class": "cup"
            }
        },
        {
            "id": "eval_005",
            "image_path": "images/kitchen.jpg",
            "query": "the dog under the table",
            "ground_truth": {
                "bbox": [200, 350, 350, 450],
                "class": "dog"
            }
        },
    ]


def simulate_predictions(dataset: List[Dict]) -> List[Dict]:
    """
    Simulate pipeline predictions for demo purposes
    
    In real usage, you would run the GroundingPipeline here
    """
    import random
    random.seed(42)
    
    predictions = []
    
    for sample in dataset:
        gt_box = sample["ground_truth"]["bbox"]
        gt_class = sample["ground_truth"]["class"]
        
        # Simulate different outcomes
        outcome = random.choice([
            "perfect", "good", "partial", 
            "wrong_instance", "wrong_class", "no_prediction"
        ])
        
        if outcome == "perfect":
            # Very close to ground truth
            pred_box = [
                gt_box[0] + random.randint(-5, 5),
                gt_box[1] + random.randint(-5, 5),
                gt_box[2] + random.randint(-5, 5),
                gt_box[3] + random.randint(-5, 5)
            ]
            pred_class = gt_class
            
        elif outcome == "good":
            # Reasonable overlap
            pred_box = [
                gt_box[0] + random.randint(-20, 20),
                gt_box[1] + random.randint(-20, 20),
                gt_box[2] + random.randint(-20, 20),
                gt_box[3] + random.randint(-20, 20)
            ]
            pred_class = gt_class
            
        elif outcome == "partial":
            # Some overlap
            offset = random.randint(30, 60)
            pred_box = [
                gt_box[0] + offset,
                gt_box[1] + offset,
                gt_box[2] + offset,
                gt_box[3] + offset
            ]
            pred_class = gt_class
            
        elif outcome == "wrong_instance":
            # Completely different location
            pred_box = [
                gt_box[0] + 300,
                gt_box[1] + 100,
                gt_box[2] + 300,
                gt_box[3] + 100
            ]
            pred_class = gt_class
            
        elif outcome == "wrong_class":
            # Different object entirely
            pred_box = [100, 100, 200, 200]
            pred_class = random.choice(["bottle", "chair", "book"])
            
        else:  # no_prediction
            pred_box = None
            pred_class = None
        
        predictions.append({
            "id": sample["id"],
            "query": sample["query"],
            "prediction": {
                "bbox": pred_box,
                "class": pred_class,
                "confidence": random.uniform(0.5, 0.95) if pred_box else 0.0
            }
        })
    
    return predictions


def evaluate_predictions(
    dataset: List[Dict],
    predictions: List[Dict],
    dataset_name: str = "evaluation"
) -> EvaluationReport:
    """
    Evaluate predictions against ground truth
    
    Args:
        dataset: List of samples with ground truth
        predictions: List of predictions matching sample IDs
        dataset_name: Name for the report
    
    Returns:
        EvaluationReport with metrics
    """
    # Create lookup for predictions
    pred_lookup = {p["id"]: p for p in predictions}
    
    evaluator = GroundingEvaluator()
    
    for sample in dataset:
        sample_id = sample["id"]
        query = sample["query"]
        gt = sample["ground_truth"]
        gt_box = tuple(gt["bbox"])
        gt_class = gt.get("class")
        
        # Get prediction
        pred = pred_lookup.get(sample_id, {}).get("prediction", {})
        pred_box = pred.get("bbox")
        if pred_box:
            pred_box = tuple(pred_box)
        pred_class = pred.get("class")
        pred_conf = pred.get("confidence", 0.0)
        
        # Add to evaluator
        evaluator.add_prediction(
            sample_id=sample_id,
            query=query,
            pred_box=pred_box,
            gt_box=gt_box,
            pred_class=pred_class,
            gt_class=gt_class,
            pred_confidence=pred_conf
        )
    
    return evaluator.compute_report(dataset_name)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate grounding pipeline on dataset"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        help="Path to evaluation dataset JSON"
    )
    parser.add_argument(
        "--predictions", "-p",
        type=str,
        help="Path to predictions JSON (if pre-computed)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Path to save evaluation report"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print detailed output"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with demo dataset and simulated predictions"
    )
    parser.add_argument(
        "--analyze-failures",
        action="store_true",
        help="Include detailed failure analysis"
    )
    
    args = parser.parse_args()
    
    # Load or create dataset
    if args.demo:
        print("Running demo evaluation with simulated data...")
        dataset = create_sample_eval_dataset()
        predictions = simulate_predictions(dataset)
    elif args.dataset:
        print(f"Loading dataset from {args.dataset}...")
        dataset = load_dataset(args.dataset)
        
        if args.predictions:
            print(f"Loading predictions from {args.predictions}...")
            with open(args.predictions, 'r') as f:
                predictions = json.load(f)
        else:
            print("No predictions provided, simulating...")
            predictions = simulate_predictions(dataset)
    else:
        print("No dataset provided, running demo...")
        args.demo = True
        dataset = create_sample_eval_dataset()
        predictions = simulate_predictions(dataset)
    
    # Run evaluation
    print(f"\nEvaluating {len(dataset)} samples...")
    report = evaluate_predictions(dataset, predictions, "grounding_eval")
    
    # Print summary
    print(report.summary())
    
    # Failure analysis
    if args.analyze_failures or args.verbose:
        evaluator = GroundingEvaluator()
        evaluator.results = report.results
        print(analyze_failure_cases(evaluator, num_cases=3))
    
    # Save report
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report.to_dict(include_results=True), f, indent=2)
        
        print(f"\nReport saved to {output_path}")
    
    # Print detailed results if verbose
    if args.verbose:
        print("\nDETAILED RESULTS:")
        print("-" * 60)
        for r in report.results:
            status = "✓" if r.acc_50 else "✗"
            print(f"{status} [{r.sample_id}] IoU={r.iou:.3f} | {r.query}")
            if not r.acc_50 and r.failure_reason:
                print(f"     Reason: {r.failure_reason}")
    
    return report


if __name__ == "__main__":
    main()

"""
Evaluation Framework for Vision-Language Grounding

Metrics for Visual Grounding
=============================

1. **IoU (Intersection over Union)**
   - Measures overlap between predicted and ground truth boxes
   - IoU = Area(Intersection) / Area(Union)
   - Range: [0, 1], higher is better

2. **Accuracy@K (Acc@K)**
   - Percentage of predictions with IoU ≥ threshold K
   - Common thresholds: 0.25, 0.5, 0.75
   - Acc@0.5 is the most widely used metric

3. **Mean IoU (mIoU)**
   - Average IoU across all predictions
   - More nuanced than accuracy (partial credit)

4. **Pointing Accuracy**
   - Is the predicted center inside the ground truth box?
   - Binary metric, simpler than IoU

5. **Top-K Accuracy**
   - Is the correct object in the top K predictions?
   - Useful when multiple candidates exist

Why These Metrics Matter
========================

- **IoU@0.5**: Standard threshold, allows some localization error
- **IoU@0.75**: Strict threshold, tests precise localization
- **mIoU**: Rewards partial matches, smoother optimization signal
- **Pointing**: Minimum bar - did we find the right region?
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import json
import math
from collections import defaultdict


# =============================================================================
# IoU Computation
# =============================================================================

def compute_iou(
    box1: Tuple[float, float, float, float],
    box2: Tuple[float, float, float, float]
) -> float:
    """
    Compute Intersection over Union between two bounding boxes
    
    Args:
        box1: (x1, y1, x2, y2) - top-left and bottom-right corners
        box2: (x1, y1, x2, y2) - top-left and bottom-right corners
    
    Returns:
        IoU score in [0, 1]
    
    Example:
        >>> compute_iou((0, 0, 100, 100), (50, 50, 150, 150))
        0.142857...  # 2500 / 17500
    """
    # Unpack boxes
    x1_a, y1_a, x2_a, y2_a = box1
    x1_b, y1_b, x2_b, y2_b = box2
    
    # Validate boxes
    if x2_a <= x1_a or y2_a <= y1_a:
        return 0.0
    if x2_b <= x1_b or y2_b <= y1_b:
        return 0.0
    
    # Compute intersection
    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)
    
    # Check for no intersection
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Compute areas
    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)
    
    # Compute union
    union_area = area_a + area_b - inter_area
    
    if union_area <= 0:
        return 0.0
    
    return inter_area / union_area


def compute_giou(
    box1: Tuple[float, float, float, float],
    box2: Tuple[float, float, float, float]
) -> float:
    """
    Compute Generalized IoU (handles non-overlapping boxes better)
    
    GIoU = IoU - (Area(C) - Union) / Area(C)
    where C is the smallest enclosing box
    
    Range: [-1, 1], higher is better
    """
    x1_a, y1_a, x2_a, y2_a = box1
    x1_b, y1_b, x2_b, y2_b = box2
    
    # Standard IoU
    iou = compute_iou(box1, box2)
    
    # Smallest enclosing box
    c_x1 = min(x1_a, x1_b)
    c_y1 = min(y1_a, y1_b)
    c_x2 = max(x2_a, x2_b)
    c_y2 = max(y2_a, y2_b)
    
    c_area = (c_x2 - c_x1) * (c_y2 - c_y1)
    
    if c_area <= 0:
        return iou
    
    # Areas
    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)
    
    # Intersection
    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)
    
    if inter_x2 > inter_x1 and inter_y2 > inter_y1:
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    else:
        inter_area = 0
    
    union_area = area_a + area_b - inter_area
    
    giou = iou - (c_area - union_area) / c_area
    
    return giou


def point_in_box(
    point: Tuple[float, float],
    box: Tuple[float, float, float, float]
) -> bool:
    """
    Check if a point is inside a bounding box
    
    Args:
        point: (x, y) coordinates
        box: (x1, y1, x2, y2) bounding box
    
    Returns:
        True if point is inside box
    """
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def box_center(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Get center point of a bounding box"""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


# =============================================================================
# Evaluation Result Data Classes
# =============================================================================

@dataclass
class SingleEvalResult:
    """Evaluation result for a single prediction"""
    sample_id: str
    query: str
    
    # Boxes
    pred_box: Optional[Tuple[float, float, float, float]]
    gt_box: Tuple[float, float, float, float]
    
    # Metrics
    iou: float
    giou: float
    pointing_correct: bool  # Predicted center in GT box
    
    # Thresholded accuracy
    acc_25: bool  # IoU >= 0.25
    acc_50: bool  # IoU >= 0.5
    acc_75: bool  # IoU >= 0.75
    
    # Metadata
    pred_class: Optional[str] = None
    gt_class: Optional[str] = None
    pred_confidence: float = 0.0
    
    # Failure analysis
    failure_reason: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "sample_id": self.sample_id,
            "query": self.query,
            "pred_box": self.pred_box,
            "gt_box": self.gt_box,
            "iou": round(self.iou, 4),
            "giou": round(self.giou, 4),
            "pointing_correct": self.pointing_correct,
            "acc@0.25": self.acc_25,
            "acc@0.50": self.acc_50,
            "acc@0.75": self.acc_75,
            "pred_class": self.pred_class,
            "gt_class": self.gt_class,
            "failure_reason": self.failure_reason
        }


@dataclass
class EvaluationReport:
    """Aggregated evaluation report"""
    
    # Dataset info
    dataset_name: str
    num_samples: int
    num_evaluated: int
    num_failed: int  # No prediction made
    
    # Aggregate metrics
    mean_iou: float
    mean_giou: float
    pointing_accuracy: float
    
    # Accuracy at thresholds
    acc_25: float  # % with IoU >= 0.25
    acc_50: float  # % with IoU >= 0.5
    acc_75: float  # % with IoU >= 0.75
    
    # Per-category breakdown (optional)
    per_category: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Individual results
    results: List[SingleEvalResult] = field(default_factory=list)
    
    # Failure analysis
    failure_counts: Dict[str, int] = field(default_factory=dict)
    
    def to_dict(self, include_results: bool = False) -> Dict:
        d = {
            "dataset": self.dataset_name,
            "samples": {
                "total": self.num_samples,
                "evaluated": self.num_evaluated,
                "failed": self.num_failed
            },
            "metrics": {
                "mean_iou": round(self.mean_iou, 4),
                "mean_giou": round(self.mean_giou, 4),
                "pointing_accuracy": round(self.pointing_accuracy, 4),
                "acc@0.25": round(self.acc_25, 4),
                "acc@0.50": round(self.acc_50, 4),
                "acc@0.75": round(self.acc_75, 4)
            },
            "per_category": self.per_category,
            "failure_analysis": self.failure_counts
        }
        
        if include_results:
            d["results"] = [r.to_dict() for r in self.results]
        
        return d
    
    def to_json(self, include_results: bool = False, indent: int = 2) -> str:
        return json.dumps(self.to_dict(include_results), indent=indent)
    
    def summary(self) -> str:
        """Generate human-readable summary"""
        lines = [
            "=" * 60,
            f"EVALUATION REPORT: {self.dataset_name}",
            "=" * 60,
            "",
            f"Samples: {self.num_evaluated}/{self.num_samples} evaluated "
            f"({self.num_failed} failed)",
            "",
            "METRICS:",
            f"  Mean IoU:           {self.mean_iou:.4f}",
            f"  Mean GIoU:          {self.mean_giou:.4f}",
            f"  Pointing Accuracy:  {self.pointing_accuracy:.2%}",
            "",
            "ACCURACY @ THRESHOLDS:",
            f"  Acc@0.25:           {self.acc_25:.2%}",
            f"  Acc@0.50:           {self.acc_50:.2%}",
            f"  Acc@0.75:           {self.acc_75:.2%}",
        ]
        
        if self.per_category:
            lines.append("")
            lines.append("PER-CATEGORY BREAKDOWN:")
            for cat, metrics in sorted(self.per_category.items()):
                lines.append(f"  {cat:15}: IoU={metrics['mean_iou']:.3f}, "
                           f"Acc@0.5={metrics['acc_50']:.2%} "
                           f"(n={metrics['count']})")
        
        if self.failure_counts:
            lines.append("")
            lines.append("FAILURE ANALYSIS:")
            for reason, count in sorted(self.failure_counts.items(), 
                                        key=lambda x: -x[1]):
                pct = count / max(self.num_samples, 1) * 100
                lines.append(f"  {reason:30}: {count:4} ({pct:.1f}%)")
        
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)


# =============================================================================
# Evaluator Class
# =============================================================================

class GroundingEvaluator:
    """
    Evaluator for vision-language grounding predictions
    
    Usage:
        evaluator = GroundingEvaluator()
        
        # Add predictions
        for sample in dataset:
            evaluator.add_prediction(
                sample_id=sample['id'],
                query=sample['query'],
                pred_box=prediction['bbox'],
                gt_box=sample['gt_bbox'],
                pred_class=prediction['class'],
                gt_class=sample['gt_class']
            )
        
        # Get report
        report = evaluator.compute_report("my_dataset")
        print(report.summary())
    """
    
    # Failure reason categories
    FAILURE_NO_PREDICTION = "no_prediction"
    FAILURE_WRONG_OBJECT = "wrong_object_class"
    FAILURE_WRONG_INSTANCE = "wrong_instance"
    FAILURE_LOCALIZATION = "poor_localization"
    FAILURE_SPATIAL = "spatial_reasoning_error"
    
    def __init__(self):
        self.results: List[SingleEvalResult] = []
        self._reset()
    
    def _reset(self):
        """Reset evaluator state"""
        self.results = []
    
    def add_prediction(
        self,
        sample_id: str,
        query: str,
        pred_box: Optional[Tuple[float, float, float, float]],
        gt_box: Tuple[float, float, float, float],
        pred_class: Optional[str] = None,
        gt_class: Optional[str] = None,
        pred_confidence: float = 0.0
    ) -> SingleEvalResult:
        """
        Add a single prediction for evaluation
        
        Args:
            sample_id: Unique identifier for this sample
            query: The natural language query
            pred_box: Predicted bounding box (x1, y1, x2, y2) or None if no prediction
            gt_box: Ground truth bounding box (x1, y1, x2, y2)
            pred_class: Predicted object class
            gt_class: Ground truth object class
            pred_confidence: Model confidence in prediction
        
        Returns:
            SingleEvalResult with computed metrics
        """
        # Handle no prediction
        if pred_box is None:
            result = SingleEvalResult(
                sample_id=sample_id,
                query=query,
                pred_box=None,
                gt_box=gt_box,
                iou=0.0,
                giou=-1.0,
                pointing_correct=False,
                acc_25=False,
                acc_50=False,
                acc_75=False,
                pred_class=pred_class,
                gt_class=gt_class,
                pred_confidence=pred_confidence,
                failure_reason=self.FAILURE_NO_PREDICTION
            )
            self.results.append(result)
            return result
        
        # Compute metrics
        iou = compute_iou(pred_box, gt_box)
        giou = compute_giou(pred_box, gt_box)
        
        # Pointing accuracy
        pred_center = box_center(pred_box)
        pointing_correct = point_in_box(pred_center, gt_box)
        
        # Thresholded accuracy
        acc_25 = iou >= 0.25
        acc_50 = iou >= 0.5
        acc_75 = iou >= 0.75
        
        # Determine failure reason
        failure_reason = None
        if not acc_50:
            failure_reason = self._analyze_failure(
                pred_box, gt_box, pred_class, gt_class, iou
            )
        
        result = SingleEvalResult(
            sample_id=sample_id,
            query=query,
            pred_box=pred_box,
            gt_box=gt_box,
            iou=iou,
            giou=giou,
            pointing_correct=pointing_correct,
            acc_25=acc_25,
            acc_50=acc_50,
            acc_75=acc_75,
            pred_class=pred_class,
            gt_class=gt_class,
            pred_confidence=pred_confidence,
            failure_reason=failure_reason
        )
        
        self.results.append(result)
        return result
    
    def _analyze_failure(
        self,
        pred_box: Tuple[float, float, float, float],
        gt_box: Tuple[float, float, float, float],
        pred_class: Optional[str],
        gt_class: Optional[str],
        iou: float
    ) -> str:
        """Analyze why a prediction failed"""
        
        # Wrong object class entirely
        if pred_class and gt_class:
            if pred_class.lower() != gt_class.lower():
                return self.FAILURE_WRONG_OBJECT
        
        # Some overlap but not enough - likely wrong instance or poor localization
        if iou > 0:
            if iou < 0.25:
                return self.FAILURE_WRONG_INSTANCE
            else:
                return self.FAILURE_LOCALIZATION
        
        # No overlap at all - likely spatial reasoning error
        return self.FAILURE_SPATIAL
    
    def compute_report(self, dataset_name: str = "dataset") -> EvaluationReport:
        """
        Compute aggregated evaluation report
        
        Args:
            dataset_name: Name for the dataset
        
        Returns:
            EvaluationReport with all metrics
        """
        num_samples = len(self.results)
        
        if num_samples == 0:
            return EvaluationReport(
                dataset_name=dataset_name,
                num_samples=0,
                num_evaluated=0,
                num_failed=0,
                mean_iou=0.0,
                mean_giou=0.0,
                pointing_accuracy=0.0,
                acc_25=0.0,
                acc_50=0.0,
                acc_75=0.0
            )
        
        # Count failures (no prediction)
        num_failed = sum(1 for r in self.results if r.pred_box is None)
        num_evaluated = num_samples - num_failed
        
        # Compute aggregate metrics
        ious = [r.iou for r in self.results]
        gious = [r.giou for r in self.results if r.pred_box is not None]
        
        mean_iou = sum(ious) / num_samples
        mean_giou = sum(gious) / len(gious) if gious else 0.0
        
        pointing_correct = sum(1 for r in self.results if r.pointing_correct)
        pointing_accuracy = pointing_correct / num_samples
        
        acc_25 = sum(1 for r in self.results if r.acc_25) / num_samples
        acc_50 = sum(1 for r in self.results if r.acc_50) / num_samples
        acc_75 = sum(1 for r in self.results if r.acc_75) / num_samples
        
        # Per-category breakdown
        per_category = defaultdict(lambda: {
            "ious": [], "acc_50": [], "count": 0
        })
        
        for r in self.results:
            cat = r.gt_class or "unknown"
            per_category[cat]["ious"].append(r.iou)
            per_category[cat]["acc_50"].append(r.acc_50)
            per_category[cat]["count"] += 1
        
        per_category_stats = {}
        for cat, stats in per_category.items():
            per_category_stats[cat] = {
                "mean_iou": sum(stats["ious"]) / len(stats["ious"]),
                "acc_50": sum(stats["acc_50"]) / len(stats["acc_50"]),
                "count": stats["count"]
            }
        
        # Failure analysis
        failure_counts = defaultdict(int)
        for r in self.results:
            if r.failure_reason:
                failure_counts[r.failure_reason] += 1
        
        return EvaluationReport(
            dataset_name=dataset_name,
            num_samples=num_samples,
            num_evaluated=num_evaluated,
            num_failed=num_failed,
            mean_iou=mean_iou,
            mean_giou=mean_giou,
            pointing_accuracy=pointing_accuracy,
            acc_25=acc_25,
            acc_50=acc_50,
            acc_75=acc_75,
            per_category=dict(per_category_stats),
            results=self.results,
            failure_counts=dict(failure_counts)
        )
    
    def get_failures(
        self,
        threshold: float = 0.5,
        reason: Optional[str] = None
    ) -> List[SingleEvalResult]:
        """
        Get failed predictions for analysis
        
        Args:
            threshold: IoU threshold for failure
            reason: Filter by specific failure reason
        
        Returns:
            List of failed predictions
        """
        failures = [r for r in self.results if r.iou < threshold]
        
        if reason:
            failures = [f for f in failures if f.failure_reason == reason]
        
        return failures


# =============================================================================
# Failure Case Analysis
# =============================================================================

"""
FAILURE CASE ANALYSIS
=====================

Analyzing failures helps understand model limitations and guide improvements.

Failure Type 1: WRONG OBJECT CLASS
----------------------------------
Example:
  Query: "the red cup on the table"
  Predicted: bottle (IoU with cup = 0.0)
  Ground Truth: cup
  
Cause: CLIP similarity gave higher score to bottle than cup
       - Red bottle was more visually prominent
       - Query parsing didn't enforce "cup" constraint strongly
       
Fix: Increase weight of class-matching constraints
     Or use two-stage: first filter by class, then rank by CLIP


Failure Type 2: WRONG INSTANCE  
------------------------------
Example:
  Query: "the person on the left"
  Predicted: person (IoU = 0.12) - the person on the RIGHT
  Ground Truth: person on the left
  
Cause: Spatial reasoning failed
       - "left" constraint not satisfied but CLIP score was high
       - Combined score favored wrong person
       
Fix: Increase spatial_weight when spatial keywords detected
     Or use hard constraints (filter, don't just weight)


Failure Type 3: POOR LOCALIZATION
---------------------------------
Example:
  Query: "the dog near the car"
  Predicted: dog (IoU = 0.38) - correct object, imprecise box
  Ground Truth: dog
  
Cause: YOLO detection box was inaccurate
       - Correct object was identified
       - Bounding box didn't match ground truth well
       
Fix: Use better detector or refine boxes
     Accept as partial success (Acc@0.25 would pass)


Failure Type 4: SPATIAL REASONING ERROR
---------------------------------------
Example:
  Query: "the cup on the table"
  Predicted: cup (IoU = 0.0) - cup NOT on any table
  Ground Truth: cup that IS on table
  
Cause: "on" relation not correctly evaluated
       - Multiple cups existed
       - Wrong cup selected because spatial relation failed
       
Fix: Improve spatial predicate (on = above + overlapping)
     Or require minimum spatial score to accept match
"""


def analyze_failure_cases(
    evaluator: GroundingEvaluator,
    num_cases: int = 3
) -> str:
    """
    Generate detailed analysis of failure cases
    
    Args:
        evaluator: Evaluator with results
        num_cases: Number of cases to analyze per failure type
    
    Returns:
        Formatted analysis string
    """
    lines = [
        "=" * 60,
        "FAILURE CASE ANALYSIS",
        "=" * 60,
    ]
    
    # Get failures by type
    failure_types = [
        (GroundingEvaluator.FAILURE_WRONG_OBJECT, "Wrong Object Class"),
        (GroundingEvaluator.FAILURE_WRONG_INSTANCE, "Wrong Instance"),
        (GroundingEvaluator.FAILURE_LOCALIZATION, "Poor Localization"),
        (GroundingEvaluator.FAILURE_SPATIAL, "Spatial Reasoning Error"),
        (GroundingEvaluator.FAILURE_NO_PREDICTION, "No Prediction"),
    ]
    
    for failure_code, failure_name in failure_types:
        failures = evaluator.get_failures(threshold=0.5, reason=failure_code)
        
        if not failures:
            continue
        
        lines.append(f"\n{'─' * 60}")
        lines.append(f"TYPE: {failure_name} ({len(failures)} cases)")
        lines.append(f"{'─' * 60}")
        
        for i, f in enumerate(failures[:num_cases]):
            lines.append(f"\nCase {i+1}:")
            lines.append(f"  Query: \"{f.query}\"")
            lines.append(f"  Ground Truth: {f.gt_class} @ {_format_box(f.gt_box)}")
            
            if f.pred_box:
                lines.append(f"  Prediction:   {f.pred_class} @ {_format_box(f.pred_box)}")
                lines.append(f"  IoU: {f.iou:.4f}")
            else:
                lines.append(f"  Prediction:   None")
            
            # Add specific analysis
            if failure_code == GroundingEvaluator.FAILURE_WRONG_OBJECT:
                lines.append(f"  Analysis: Model predicted '{f.pred_class}' instead of '{f.gt_class}'")
                lines.append(f"            CLIP similarity may favor visually similar objects")
            elif failure_code == GroundingEvaluator.FAILURE_WRONG_INSTANCE:
                lines.append(f"  Analysis: Correct class but wrong instance selected")
                lines.append(f"            Spatial constraints may not have been satisfied")
            elif failure_code == GroundingEvaluator.FAILURE_LOCALIZATION:
                lines.append(f"  Analysis: Correct object but poor bounding box overlap")
                lines.append(f"            Detection quality limits grounding accuracy")
            elif failure_code == GroundingEvaluator.FAILURE_SPATIAL:
                lines.append(f"  Analysis: No overlap with ground truth")
                lines.append(f"            Spatial reasoning completely failed")
    
    lines.append("\n" + "=" * 60)
    
    return "\n".join(lines)


def _format_box(box: Tuple[float, float, float, float]) -> str:
    """Format box for display"""
    return f"({box[0]:.0f},{box[1]:.0f})-({box[2]:.0f},{box[3]:.0f})"


# =============================================================================
# Demo
# =============================================================================

def demo_evaluation():
    """Demonstrate evaluation framework with synthetic data"""
    print("=" * 60)
    print("Evaluation Framework Demo")
    print("=" * 60)
    
    # Create evaluator
    evaluator = GroundingEvaluator()
    
    # Simulate predictions (mix of successes and failures)
    test_cases = [
        # Successes
        {
            "id": "001", "query": "the red car",
            "pred": (100, 100, 300, 250), "gt": (95, 105, 305, 245),
            "pred_class": "car", "gt_class": "car"
        },  # High IoU
        {
            "id": "002", "query": "a person on the left",
            "pred": (50, 50, 150, 350), "gt": (55, 45, 155, 355),
            "pred_class": "person", "gt_class": "person"
        },  # High IoU
        {
            "id": "003", "query": "the dog",
            "pred": (400, 300, 550, 450), "gt": (390, 290, 560, 460),
            "pred_class": "dog", "gt_class": "dog"
        },  # High IoU
        
        # Failure: Wrong object
        {
            "id": "004", "query": "the cup on the table",
            "pred": (200, 150, 280, 220), "gt": (500, 300, 560, 360),
            "pred_class": "bottle", "gt_class": "cup"
        },
        
        # Failure: Wrong instance
        {
            "id": "005", "query": "the person on the right",
            "pred": (50, 100, 150, 400), "gt": (600, 100, 700, 400),
            "pred_class": "person", "gt_class": "person"
        },
        
        # Failure: Poor localization
        {
            "id": "006", "query": "the laptop",
            "pred": (300, 200, 450, 350), "gt": (320, 220, 500, 380),
            "pred_class": "laptop", "gt_class": "laptop"
        },  # Moderate IoU
        
        # Failure: No prediction
        {
            "id": "007", "query": "the cat under the bed",
            "pred": None, "gt": (100, 400, 200, 480),
            "pred_class": None, "gt_class": "cat"
        },
        
        # Failure: Spatial error
        {
            "id": "008", "query": "the chair near the window",
            "pred": (50, 300, 150, 500), "gt": (600, 300, 700, 500),
            "pred_class": "chair", "gt_class": "chair"
        },
    ]
    
    # Add predictions
    for tc in test_cases:
        evaluator.add_prediction(
            sample_id=tc["id"],
            query=tc["query"],
            pred_box=tc["pred"],
            gt_box=tc["gt"],
            pred_class=tc["pred_class"],
            gt_class=tc["gt_class"]
        )
    
    # Generate report
    report = evaluator.compute_report("demo_dataset")
    print(report.summary())
    
    # Analyze failures
    print(analyze_failure_cases(evaluator, num_cases=1))
    
    return report


if __name__ == "__main__":
    demo_evaluation()

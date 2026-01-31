"""
Spatial Reasoning Module

Combines geometric rules with CLIP semantic matching for vision-language grounding.

This module implements:
1. Geometric predicates (left_of, above, contains, etc.)
2. Query parsing to extract spatial constraints
3. Score fusion: CLIP similarity + spatial constraint satisfaction
4. Complex query resolution ("the cup on the left table")

Design: Rule-Based & Deterministic
==================================

Why rule-based (not learned)?
- Interpretable: Can explain WHY a match was chosen
- Debuggable: Easy to fix edge cases
- No training data needed
- Consistent: Same input → same output

Limitations (see end of file for failure cases)
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set, Callable
from enum import Enum
import math

# Import from our modules
from scene import (
    SceneRepresentation, SceneObject, BoundingBox,
    HorizontalRegion, VerticalRegion, SpatialRelation
)


# =============================================================================
# Spatial Predicates (Geometric Rules)
# =============================================================================

class SpatialPredicate:
    """
    Collection of geometric predicates for spatial reasoning
    
    All methods return a score in [0, 1] indicating how strongly
    the spatial relation holds. 1.0 = definitely true, 0.0 = definitely false.
    """
    
    @staticmethod
    def left_of(obj1: SceneObject, obj2: SceneObject, margin: float = 0.05) -> float:
        """
        Is obj1 to the left of obj2?
        
        Score based on how much obj1's center is left of obj2's center,
        normalized by image width.
        
        Args:
            obj1: Subject object
            obj2: Reference object
            margin: Minimum normalized distance to be considered "left"
        
        Returns:
            Score [0, 1] - higher means more clearly left
        """
        # Normalized horizontal difference
        diff = obj2.spatial.norm_center_x - obj1.spatial.norm_center_x
        
        if diff <= margin:
            return 0.0
        
        # Scale: at 0.5 difference (half image), score = 1.0
        return min(1.0, diff / 0.5)
    
    @staticmethod
    def right_of(obj1: SceneObject, obj2: SceneObject, margin: float = 0.05) -> float:
        """Is obj1 to the right of obj2?"""
        return SpatialPredicate.left_of(obj2, obj1, margin)
    
    @staticmethod
    def above(obj1: SceneObject, obj2: SceneObject, margin: float = 0.05) -> float:
        """
        Is obj1 above obj2?
        
        Note: In image coordinates, y=0 is TOP, so "above" means smaller y.
        """
        diff = obj2.spatial.norm_center_y - obj1.spatial.norm_center_y
        
        if diff <= margin:
            return 0.0
        
        return min(1.0, diff / 0.5)
    
    @staticmethod
    def below(obj1: SceneObject, obj2: SceneObject, margin: float = 0.05) -> float:
        """Is obj1 below obj2?"""
        return SpatialPredicate.above(obj2, obj1, margin)
    
    @staticmethod
    def near(obj1: SceneObject, obj2: SceneObject, threshold: float = 0.3) -> float:
        """
        Are obj1 and obj2 near each other?
        
        Based on normalized Euclidean distance between centers.
        """
        dx = obj1.spatial.norm_center_x - obj2.spatial.norm_center_x
        dy = obj1.spatial.norm_center_y - obj2.spatial.norm_center_y
        dist = math.sqrt(dx * dx + dy * dy)
        
        if dist >= threshold:
            return 0.0
        
        # Linear falloff: closer = higher score
        return 1.0 - (dist / threshold)
    
    @staticmethod
    def far_from(obj1: SceneObject, obj2: SceneObject, threshold: float = 0.3) -> float:
        """Are obj1 and obj2 far from each other?"""
        return 1.0 - SpatialPredicate.near(obj1, obj2, threshold)
    
    @staticmethod
    def overlaps(obj1: SceneObject, obj2: SceneObject, min_iou: float = 0.1) -> float:
        """
        Do obj1 and obj2 overlap?
        
        Returns IoU as the overlap score.
        """
        iou = obj1.bbox.iou(obj2.bbox)
        if iou < min_iou:
            return 0.0
        return min(1.0, iou / 0.5)  # Normalize: 50% IoU = score 1.0
    
    @staticmethod
    def contains(container: SceneObject, contained: SceneObject, threshold: float = 0.7) -> float:
        """
        Does container contain the contained object?
        
        Based on what fraction of 'contained' is inside 'container'.
        """
        b1, b2 = container.bbox, contained.bbox
        
        # Intersection
        inter_x1 = max(b1.x1, b2.x1)
        inter_y1 = max(b1.y1, b2.y1)
        inter_x2 = min(b1.x2, b2.x2)
        inter_y2 = min(b1.y2, b2.y2)
        
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0
        
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        contained_area = b2.area
        
        if contained_area <= 0:
            return 0.0
        
        coverage = inter_area / contained_area
        
        if coverage < threshold:
            return 0.0
        
        return min(1.0, (coverage - threshold) / (1.0 - threshold))
    
    @staticmethod
    def inside(obj1: SceneObject, obj2: SceneObject, threshold: float = 0.7) -> float:
        """Is obj1 inside obj2?"""
        return SpatialPredicate.contains(obj2, obj1, threshold)
    
    @staticmethod
    def larger_than(obj1: SceneObject, obj2: SceneObject, ratio: float = 1.2) -> float:
        """Is obj1 larger than obj2?"""
        if obj2.bbox.area <= 0:
            return 1.0
        
        size_ratio = obj1.bbox.area / obj2.bbox.area
        
        if size_ratio < ratio:
            return 0.0
        
        # Score increases with size difference
        return min(1.0, (size_ratio - ratio) / ratio)
    
    @staticmethod
    def smaller_than(obj1: SceneObject, obj2: SceneObject, ratio: float = 1.2) -> float:
        """Is obj1 smaller than obj2?"""
        return SpatialPredicate.larger_than(obj2, obj1, ratio)
    
    @staticmethod
    def same_row(obj1: SceneObject, obj2: SceneObject, tolerance: float = 0.15) -> float:
        """Are obj1 and obj2 in roughly the same horizontal row?"""
        y_diff = abs(obj1.spatial.norm_center_y - obj2.spatial.norm_center_y)
        
        if y_diff > tolerance:
            return 0.0
        
        return 1.0 - (y_diff / tolerance)
    
    @staticmethod
    def same_column(obj1: SceneObject, obj2: SceneObject, tolerance: float = 0.15) -> float:
        """Are obj1 and obj2 in roughly the same vertical column?"""
        x_diff = abs(obj1.spatial.norm_center_x - obj2.spatial.norm_center_x)
        
        if x_diff > tolerance:
            return 0.0
        
        return 1.0 - (x_diff / tolerance)
    
    @staticmethod
    def in_region(obj: SceneObject, horizontal: Optional[str] = None, 
                  vertical: Optional[str] = None) -> float:
        """
        Is the object in the specified region?
        
        Args:
            obj: Object to check
            horizontal: "left", "center", "right", or None
            vertical: "top", "middle", "bottom", or None
        
        Returns:
            1.0 if in region, 0.0 otherwise (could be softened)
        """
        score = 1.0
        
        if horizontal is not None:
            if obj.spatial.horizontal_region.value != horizontal:
                # Partial credit for adjacent regions
                if horizontal == "left" and obj.spatial.norm_center_x < 0.5:
                    score *= 0.5
                elif horizontal == "right" and obj.spatial.norm_center_x > 0.5:
                    score *= 0.5
                else:
                    score = 0.0
        
        if vertical is not None and score > 0:
            if obj.spatial.vertical_region.value != vertical:
                if vertical == "top" and obj.spatial.norm_center_y < 0.5:
                    score *= 0.5
                elif vertical == "bottom" and obj.spatial.norm_center_y > 0.5:
                    score *= 0.5
                else:
                    score = 0.0
        
        return score


# =============================================================================
# Query Parser
# =============================================================================

@dataclass
class ParsedQuery:
    """Structured representation of a parsed natural language query"""
    
    # Target object description
    target_description: str  # "the red cup"
    target_class_hints: List[str] = field(default_factory=list)  # ["cup"]
    
    # Spatial constraints
    absolute_position: Optional[Dict[str, str]] = None  # {"horizontal": "left"}
    
    # Relative constraints (relation to another object)
    relative_constraints: List[Dict] = field(default_factory=list)
    # [{"relation": "on", "reference": "table", "reference_position": "left"}]
    
    # Size constraints
    size_constraint: Optional[str] = None  # "large", "small", "largest", "smallest"
    
    # Original query
    original: str = ""


class QueryParser:
    """
    Rule-based parser for spatial queries
    
    Extracts:
    - Target object description
    - Spatial constraints (left, right, above, below, on, near, etc.)
    - Reference objects
    - Size constraints
    
    Example:
        "the cup on the left table" →
        {
            target: "cup",
            relative_constraints: [{relation: "on", reference: "table", ref_position: "left"}]
        }
    """
    
    # Spatial keywords
    POSITION_WORDS = {
        "left": ("horizontal", "left"),
        "right": ("horizontal", "right"),
        "center": ("horizontal", "center"),
        "middle": ("horizontal", "center"),
        "top": ("vertical", "top"),
        "upper": ("vertical", "top"),
        "bottom": ("vertical", "bottom"),
        "lower": ("vertical", "bottom"),
    }
    
    RELATION_WORDS = {
        "on": "on",
        "above": "above",
        "over": "above",
        "below": "below",
        "under": "below",
        "beneath": "below",
        "near": "near",
        "next to": "near",
        "beside": "near",
        "by": "near",
        "left of": "left_of",
        "right of": "right_of",
        "in": "inside",
        "inside": "inside",
        "within": "inside",
    }
    
    SIZE_WORDS = {
        "large": "large",
        "big": "large",
        "small": "small",
        "tiny": "small",
        "largest": "largest",
        "biggest": "largest",
        "smallest": "smallest",
    }
    
    # Common object classes (for extraction)
    COMMON_OBJECTS = {
        "person", "people", "man", "woman", "child", "boy", "girl",
        "car", "truck", "bus", "bicycle", "motorcycle",
        "dog", "cat", "bird", "horse",
        "chair", "table", "couch", "sofa", "bed", "desk",
        "cup", "bottle", "glass", "bowl", "plate",
        "laptop", "phone", "tv", "monitor", "keyboard",
        "book", "bag", "backpack", "umbrella",
        "tree", "plant", "flower",
    }
    
    def parse(self, query: str) -> ParsedQuery:
        """
        Parse a natural language query into structured form
        
        Args:
            query: Natural language query
        
        Returns:
            ParsedQuery with extracted components
        """
        query_lower = query.lower().strip()
        
        result = ParsedQuery(
            target_description=query,
            original=query
        )
        
        # Extract size constraints
        for word, size in self.SIZE_WORDS.items():
            if word in query_lower:
                result.size_constraint = size
                break
        
        # Extract absolute position
        for word, (axis, value) in self.POSITION_WORDS.items():
            # Check for "on the left" or "leftmost" patterns
            pattern = rf'\b{word}(?:most)?\b'
            if re.search(pattern, query_lower):
                # Check if it's modifying a reference object or the target
                # "the left table" vs "cup on the left"
                if result.absolute_position is None:
                    result.absolute_position = {}
                result.absolute_position[axis] = value
        
        # Extract relative constraints
        # Pattern: [target] [relation] [position?] [reference]
        for rel_phrase, relation in self.RELATION_WORDS.items():
            if rel_phrase in query_lower:
                # Find what comes after the relation
                parts = query_lower.split(rel_phrase)
                if len(parts) >= 2:
                    after = parts[1].strip()
                    
                    # Extract reference object and its position
                    ref_position = None
                    reference = None
                    
                    # Check for position words in reference
                    for pos_word, (axis, value) in self.POSITION_WORDS.items():
                        if pos_word in after:
                            ref_position = {axis: value}
                            after = after.replace(pos_word, "").strip()
                            break
                    
                    # Extract reference object
                    for obj in self.COMMON_OBJECTS:
                        if obj in after:
                            reference = obj
                            break
                    
                    if reference is None:
                        # Take first word as reference
                        words = after.split()
                        if words:
                            reference = words[0].strip("the ")
                    
                    if reference:
                        result.relative_constraints.append({
                            "relation": relation,
                            "reference": reference,
                            "reference_position": ref_position
                        })
        
        # Extract target class hints
        for obj in self.COMMON_OBJECTS:
            if obj in query_lower:
                # Don't add if it's a reference object
                is_reference = any(
                    c.get("reference") == obj 
                    for c in result.relative_constraints
                )
                if not is_reference:
                    result.target_class_hints.append(obj)
        
        # Simplify target description
        if result.target_class_hints:
            result.target_description = result.target_class_hints[0]
        
        return result


# =============================================================================
# Spatial Reasoner
# =============================================================================

@dataclass
class ScoredCandidate:
    """Candidate object with combined scores"""
    object: SceneObject
    clip_score: float          # CLIP similarity score
    spatial_score: float       # Spatial constraint satisfaction
    combined_score: float      # Final weighted score
    constraint_details: Dict = field(default_factory=dict)  # Breakdown
    
    def to_dict(self) -> Dict:
        return {
            "object_id": self.object.id,
            "class_name": self.object.class_name,
            "clip_score": round(self.clip_score, 4),
            "spatial_score": round(self.spatial_score, 4),
            "combined_score": round(self.combined_score, 4),
            "constraint_details": {
                k: round(v, 3) for k, v in self.constraint_details.items()
            }
        }


class SpatialReasoner:
    """
    Combines CLIP semantic matching with spatial reasoning
    
    Pipeline:
    1. Parse query to extract spatial constraints
    2. Get CLIP similarity scores for all objects
    3. Compute spatial constraint satisfaction scores
    4. Combine scores to rank candidates
    5. Return best match with explanation
    
    Example:
        reasoner = SpatialReasoner()
        result = reasoner.ground(
            query="the cup on the left table",
            scene=scene,
            clip_scores={0: 0.35, 1: 0.28, 2: 0.31}  # object_id → CLIP score
        )
    """
    
    # Mapping from relation names to predicate functions
    RELATION_PREDICATES = {
        "left_of": SpatialPredicate.left_of,
        "right_of": SpatialPredicate.right_of,
        "above": SpatialPredicate.above,
        "below": SpatialPredicate.below,
        "near": SpatialPredicate.near,
        "on": SpatialPredicate.above,  # "on X" often means above/touching X
        "inside": SpatialPredicate.inside,
    }
    
    def __init__(
        self,
        clip_weight: float = 0.6,
        spatial_weight: float = 0.4,
        min_spatial_score: float = 0.1
    ):
        """
        Args:
            clip_weight: Weight for CLIP similarity (0-1)
            spatial_weight: Weight for spatial constraints (0-1)
            min_spatial_score: Minimum spatial score to consider candidate
        """
        self.clip_weight = clip_weight
        self.spatial_weight = spatial_weight
        self.min_spatial_score = min_spatial_score
        self.parser = QueryParser()
    
    def _find_reference_objects(
        self,
        scene: SceneRepresentation,
        reference: str,
        position: Optional[Dict[str, str]] = None
    ) -> List[SceneObject]:
        """Find objects matching a reference description"""
        candidates = []
        
        for obj in scene.objects:
            # Match by class name (fuzzy)
            if reference.lower() in obj.class_name.lower():
                candidates.append(obj)
            elif obj.class_name.lower() in reference.lower():
                candidates.append(obj)
        
        # Filter by position if specified
        if position and candidates:
            filtered = []
            for obj in candidates:
                score = SpatialPredicate.in_region(
                    obj,
                    horizontal=position.get("horizontal"),
                    vertical=position.get("vertical")
                )
                if score > 0.3:
                    filtered.append(obj)
            if filtered:
                candidates = filtered
        
        return candidates
    
    def _compute_spatial_score(
        self,
        obj: SceneObject,
        parsed: ParsedQuery,
        scene: SceneRepresentation
    ) -> Tuple[float, Dict[str, float]]:
        """
        Compute how well an object satisfies spatial constraints
        
        Returns:
            (score, details) where score is [0, 1] and details shows each constraint
        """
        details = {}
        scores = []
        
        # Check absolute position constraints
        if parsed.absolute_position:
            pos_score = SpatialPredicate.in_region(
                obj,
                horizontal=parsed.absolute_position.get("horizontal"),
                vertical=parsed.absolute_position.get("vertical")
            )
            details["position"] = pos_score
            scores.append(pos_score)
        
        # Check relative constraints
        for constraint in parsed.relative_constraints:
            relation = constraint["relation"]
            reference = constraint["reference"]
            ref_position = constraint.get("reference_position")
            
            # Find reference objects
            ref_objects = self._find_reference_objects(scene, reference, ref_position)
            
            if not ref_objects:
                # Reference not found - can't evaluate
                details[f"{relation}_{reference}"] = 0.5  # Neutral
                scores.append(0.5)
                continue
            
            # Get predicate function
            predicate = self.RELATION_PREDICATES.get(relation)
            if predicate is None:
                continue
            
            # Compute score against all reference objects, take max
            rel_scores = []
            for ref_obj in ref_objects:
                if ref_obj.id != obj.id:  # Don't compare to self
                    rel_scores.append(predicate(obj, ref_obj))
            
            if rel_scores:
                best_score = max(rel_scores)
                details[f"{relation}_{reference}"] = best_score
                scores.append(best_score)
        
        # Check size constraints
        if parsed.size_constraint:
            if parsed.size_constraint == "largest":
                # Compare to all objects of same class
                same_class = [o for o in scene.objects 
                              if o.class_name == obj.class_name]
                if len(same_class) > 1:
                    max_area = max(o.bbox.area for o in same_class)
                    size_score = 1.0 if obj.bbox.area >= max_area * 0.95 else 0.0
                else:
                    size_score = 1.0
                details["size_largest"] = size_score
                scores.append(size_score)
            
            elif parsed.size_constraint == "smallest":
                same_class = [o for o in scene.objects 
                              if o.class_name == obj.class_name]
                if len(same_class) > 1:
                    min_area = min(o.bbox.area for o in same_class)
                    size_score = 1.0 if obj.bbox.area <= min_area * 1.05 else 0.0
                else:
                    size_score = 1.0
                details["size_smallest"] = size_score
                scores.append(size_score)
            
            elif parsed.size_constraint in ["large", "small"]:
                target_size = parsed.size_constraint
                obj_size = obj.spatial.relative_size.value
                size_score = 1.0 if target_size in obj_size else 0.3
                details[f"size_{target_size}"] = size_score
                scores.append(size_score)
        
        # Combine scores (geometric mean for AND semantics)
        if scores:
            # Geometric mean: all constraints must be satisfied
            product = 1.0
            for s in scores:
                product *= max(s, 0.01)  # Avoid zero
            final_score = product ** (1.0 / len(scores))
        else:
            final_score = 1.0  # No constraints = all pass
        
        return final_score, details
    
    def ground(
        self,
        query: str,
        scene: SceneRepresentation,
        clip_scores: Dict[int, float],
        return_all: bool = True
    ) -> Dict:
        """
        Ground a query in a scene using CLIP + spatial reasoning
        
        Args:
            query: Natural language query
            scene: SceneRepresentation from scene.py
            clip_scores: {object_id: CLIP similarity score}
            return_all: Whether to return all candidates
        
        Returns:
            Dict with best match and all ranked candidates
        """
        # Parse query
        parsed = self.parser.parse(query)
        
        # Score each candidate
        candidates = []
        
        for obj in scene.objects:
            # Get CLIP score
            clip_score = clip_scores.get(obj.id, 0.0)
            
            # Compute spatial score
            spatial_score, spatial_details = self._compute_spatial_score(
                obj, parsed, scene
            )
            
            # Combine scores
            combined = (
                self.clip_weight * clip_score + 
                self.spatial_weight * spatial_score
            )
            
            candidates.append(ScoredCandidate(
                object=obj,
                clip_score=clip_score,
                spatial_score=spatial_score,
                combined_score=combined,
                constraint_details=spatial_details
            ))
        
        # Sort by combined score
        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        
        # Filter candidates with low spatial scores if constraints exist
        if parsed.relative_constraints or parsed.absolute_position:
            candidates = [
                c for c in candidates 
                if c.spatial_score >= self.min_spatial_score
            ] or candidates[:1]  # Keep at least one
        
        # Prepare result
        best = candidates[0] if candidates else None
        
        return {
            "query": query,
            "parsed": {
                "target": parsed.target_description,
                "absolute_position": parsed.absolute_position,
                "relative_constraints": parsed.relative_constraints,
                "size_constraint": parsed.size_constraint
            },
            "best_match": best.to_dict() if best else None,
            "all_candidates": [c.to_dict() for c in candidates] if return_all else [],
            "num_candidates": len(candidates)
        }


# =============================================================================
# Failure Cases
# =============================================================================

"""
Common Failure Cases in Spatial Reasoning
==========================================

1. AMBIGUOUS REFERENCES
   Query: "the cup on the table"
   Problem: Multiple tables exist, unclear which one
   Mitigation: Use additional context (largest table, closest table)

2. OCCLUSION
   Query: "the person behind the car"
   Problem: "Behind" in 3D is hard to infer from 2D bounding boxes
   Mitigation: Use relative size/position heuristics (smaller + overlapping)

3. NESTED SPATIAL RELATIONS
   Query: "the cup on the table near the window"
   Problem: Requires chaining: cup→table, table→window
   Current: Only handles one level of reference

4. VIEWPOINT DEPENDENCY
   Query: "the object on the left"
   Problem: Left of what? The image? The viewer? Another object?
   Assumption: Always relative to image frame

5. SMALL OBJECTS
   Query: "the button on the remote"
   Problem: If YOLO doesn't detect the button, grounding fails
   Dependency: Detection quality bounds grounding quality

6. TEMPORAL/ACTION REFERENCES
   Query: "the cup that was moved"
   Problem: Cannot handle temporal references with static images
   Limitation: Single-frame reasoning only

7. COUNTING
   Query: "the second person from the left"
   Problem: Ordinal references require reliable ordering
   Mitigation: Sort by x-coordinate, but fragile with overlaps

8. NEGATION
   Query: "the cup NOT on the table"
   Problem: Negation inverts constraint satisfaction
   Current: Not implemented (would require 1 - score)

9. ATTRIBUTE CONFLICTS
   Query: "the small large dog"
   Problem: Contradictory constraints
   Handling: Last constraint wins (could detect conflict)

10. SIMILAR OBJECTS
    Query: "the red apple" (scene has 3 red apples)
    Problem: CLIP gives similar scores to all
    Mitigation: Require additional spatial context
"""


# =============================================================================
# Demo
# =============================================================================

def demo_spatial_reasoning():
    """Demonstrate spatial reasoning with synthetic scene"""
    print("=" * 60)
    print("Spatial Reasoning Demo")
    print("=" * 60)
    
    # Create synthetic scene
    from scene import SceneBuilder, BoundingBox as BB
    
    # Simulate detections
    detections = [
        {"class_name": "table", "class_id": 60, "confidence": 0.9,
         "bbox": {"x1": 50, "y1": 300, "x2": 350, "y2": 500}},  # Left table
        {"class_name": "table", "class_id": 60, "confidence": 0.85,
         "bbox": {"x1": 450, "y1": 280, "x2": 750, "y2": 480}},  # Right table
        {"class_name": "cup", "class_id": 41, "confidence": 0.88,
         "bbox": {"x1": 100, "y1": 250, "x2": 160, "y2": 310}},  # Cup on left table
        {"class_name": "cup", "class_id": 41, "confidence": 0.82,
         "bbox": {"x1": 550, "y1": 230, "x2": 610, "y2": 290}},  # Cup on right table
        {"class_name": "person", "class_id": 0, "confidence": 0.95,
         "bbox": {"x1": 600, "y1": 50, "x2": 720, "y2": 350}},  # Person on right
    ]
    
    builder = SceneBuilder()
    scene = builder.build_from_dict(detections, image_width=800, image_height=600)
    
    print("\nScene objects:")
    for obj in scene.objects:
        print(f"  [{obj.id}] {obj.class_name} at "
              f"{obj.spatial.horizontal_region.value}-{obj.spatial.vertical_region.value}")
    
    # Simulate CLIP scores for different queries
    # (In reality, these come from CLIPEncoder)
    test_cases = [
        {
            "query": "the cup on the left table",
            "clip_scores": {0: 0.15, 1: 0.12, 2: 0.35, 3: 0.32, 4: 0.08},
            "expected": 2  # Cup on left table
        },
        {
            "query": "the cup on the right",
            "clip_scores": {0: 0.15, 1: 0.12, 2: 0.33, 3: 0.34, 4: 0.08},
            "expected": 3  # Cup on right table
        },
        {
            "query": "the large table",
            "clip_scores": {0: 0.40, 1: 0.38, 2: 0.10, 3: 0.10, 4: 0.05},
            "expected": 0  # Left table (larger)
        },
        {
            "query": "the person near the table",
            "clip_scores": {0: 0.10, 1: 0.10, 2: 0.08, 3: 0.08, 4: 0.45},
            "expected": 4  # Person (near right table)
        },
    ]
    
    reasoner = SpatialReasoner(clip_weight=0.5, spatial_weight=0.5)
    
    print("\n" + "-" * 40)
    print("Grounding Queries:")
    print("-" * 40)
    
    for case in test_cases:
        query = case["query"]
        clip_scores = case["clip_scores"]
        expected = case["expected"]
        
        result = reasoner.ground(query, scene, clip_scores)
        
        best_id = result["best_match"]["object_id"] if result["best_match"] else None
        correct = "✓" if best_id == expected else "✗"
        
        print(f"\nQuery: \"{query}\"")
        print(f"  Parsed: {result['parsed']}")
        if result["best_match"]:
            bm = result["best_match"]
            print(f"  Best: [{bm['object_id']}] {bm['class_name']} {correct}")
            print(f"    CLIP: {bm['clip_score']:.3f}, Spatial: {bm['spatial_score']:.3f}, "
                  f"Combined: {bm['combined_score']:.3f}")
            print(f"    Constraints: {bm['constraint_details']}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    demo_spatial_reasoning()

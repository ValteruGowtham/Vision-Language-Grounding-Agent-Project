"""
Scene Representation Module

Converts raw object detections into symbolic scene representations with:
- Absolute spatial attributes (position, size)
- Relative spatial relations (left_of, above, near)
- Object properties (class, confidence, area)

Why Symbolic Representations?
=============================

Raw pixels are poor inputs for reasoning:
1. **High dimensionality**: 640x480x3 = 921,600 values per image
2. **No semantic meaning**: Pixel (120, 45, 200) means nothing
3. **Not compositional**: Can't express "the red car LEFT OF the person"
4. **Hard to query**: Finding "largest object" requires full image scan

Symbolic representations enable:
1. **Efficient reasoning**: Compare attributes directly (obj1.x < obj2.x)
2. **Language alignment**: Symbols map to words ("left", "large", "person")
3. **Compositionality**: Build complex queries from primitives
4. **Interpretability**: Human-readable scene descriptions
5. **Memory efficiency**: ~100 bytes per object vs millions of pixels

Example: "the large dog on the left side of the image"
- Raw pixels: Impossible to evaluate directly
- Symbolic: object.class=="dog" AND object.size=="large" AND object.region=="left"
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import json
import math


# =============================================================================
# Enums for Categorical Attributes
# =============================================================================

class HorizontalRegion(Enum):
    """Horizontal position in image"""
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class VerticalRegion(Enum):
    """Vertical position in image"""
    TOP = "top"
    MIDDLE = "middle"
    BOTTOM = "bottom"


class RelativeSize(Enum):
    """Size relative to image"""
    TINY = "tiny"       # < 2% of image
    SMALL = "small"     # 2-10%
    MEDIUM = "medium"   # 10-25%
    LARGE = "large"     # 25-50%
    HUGE = "huge"       # > 50%


class SpatialRelation(Enum):
    """Pairwise spatial relations"""
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    NEAR = "near"
    FAR = "far"
    INSIDE = "inside"       # One contains the other
    OVERLAPS = "overlaps"   # Partial overlap


# =============================================================================
# Data Classes for Scene Objects
# =============================================================================

@dataclass
class BoundingBox:
    """Bounding box with computed properties"""
    x1: float  # top-left x
    y1: float  # top-left y
    x2: float  # bottom-right x
    y2: float  # bottom-right y
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2
    
    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    def iou(self, other: 'BoundingBox') -> float:
        """Compute Intersection over Union with another box"""
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)
        
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0
        
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        union_area = self.area + other.area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def distance_to(self, other: 'BoundingBox') -> float:
        """Euclidean distance between centers"""
        dx = self.center_x - other.center_x
        dy = self.center_y - other.center_y
        return math.sqrt(dx * dx + dy * dy)
    
    def contains(self, other: 'BoundingBox', threshold: float = 0.8) -> bool:
        """Check if this box contains most of another box"""
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)
        
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return False
        
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        return inter_area / other.area >= threshold if other.area > 0 else False


@dataclass
class SpatialAttributes:
    """Spatial attributes for a single object"""
    # Absolute position (normalized 0-1)
    norm_center_x: float
    norm_center_y: float
    
    # Region labels
    horizontal_region: HorizontalRegion
    vertical_region: VerticalRegion
    
    # Size attributes
    relative_size: RelativeSize
    area_percentage: float  # % of image area
    
    # Aspect ratio
    aspect_ratio: float  # width / height
    is_wide: bool        # aspect_ratio > 1.5
    is_tall: bool        # aspect_ratio < 0.67
    
    def to_dict(self) -> Dict:
        return {
            "position": {
                "norm_x": round(self.norm_center_x, 3),
                "norm_y": round(self.norm_center_y, 3),
                "horizontal": self.horizontal_region.value,
                "vertical": self.vertical_region.value
            },
            "size": {
                "relative": self.relative_size.value,
                "area_percent": round(self.area_percentage, 2),
                "aspect_ratio": round(self.aspect_ratio, 2),
                "is_wide": self.is_wide,
                "is_tall": self.is_tall
            }
        }


@dataclass
class ObjectRelation:
    """Spatial relation between two objects"""
    subject_id: int      # Index of subject object
    object_id: int       # Index of object
    relation: SpatialRelation
    confidence: float    # How strongly the relation holds (0-1)
    
    def to_dict(self) -> Dict:
        return {
            "subject_id": self.subject_id,
            "relation": self.relation.value,
            "object_id": self.object_id,
            "confidence": round(self.confidence, 3)
        }
    
    def to_text(self, subject_name: str, object_name: str) -> str:
        """Generate natural language description"""
        return f"{subject_name} is {self.relation.value.replace('_', ' ')} {object_name}"


@dataclass
class SceneObject:
    """
    Symbolic representation of a detected object
    
    Combines detection info with computed spatial attributes.
    """
    id: int                          # Unique ID within scene
    class_name: str                  # Object class (e.g., "person")
    class_id: int                    # Numeric class ID
    confidence: float                # Detection confidence
    bbox: BoundingBox                # Bounding box
    spatial: SpatialAttributes       # Computed spatial attributes
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "class": self.class_name,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 4),
            "bbox": {
                "x1": round(self.bbox.x1, 1),
                "y1": round(self.bbox.y1, 1),
                "x2": round(self.bbox.x2, 1),
                "y2": round(self.bbox.y2, 1),
                "center_x": round(self.bbox.center_x, 1),
                "center_y": round(self.bbox.center_y, 1),
                "width": round(self.bbox.width, 1),
                "height": round(self.bbox.height, 1)
            },
            "spatial": self.spatial.to_dict()
        }
    
    def matches_description(self, **criteria) -> bool:
        """
        Check if object matches given criteria
        
        Example:
            obj.matches_description(
                class_name="person",
                horizontal_region="left",
                relative_size="large"
            )
        """
        for key, value in criteria.items():
            if key == "class_name":
                if self.class_name.lower() != value.lower():
                    return False
            elif key == "horizontal_region":
                if self.spatial.horizontal_region.value != value:
                    return False
            elif key == "vertical_region":
                if self.spatial.vertical_region.value != value:
                    return False
            elif key == "relative_size":
                if self.spatial.relative_size.value != value:
                    return False
        return True


@dataclass
class SceneRepresentation:
    """
    Complete symbolic scene representation
    
    Contains all objects and their spatial relations.
    """
    image_width: int
    image_height: int
    objects: List[SceneObject]
    relations: List[ObjectRelation] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "image_size": {
                "width": self.image_width,
                "height": self.image_height
            },
            "num_objects": len(self.objects),
            "objects": [obj.to_dict() for obj in self.objects],
            "relations": [rel.to_dict() for rel in self.relations]
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
    
    def get_objects_by_class(self, class_name: str) -> List[SceneObject]:
        """Get all objects of a specific class"""
        return [o for o in self.objects if o.class_name.lower() == class_name.lower()]
    
    def get_objects_in_region(
        self, 
        horizontal: Optional[str] = None,
        vertical: Optional[str] = None
    ) -> List[SceneObject]:
        """Get objects in a specific region"""
        result = self.objects
        if horizontal:
            result = [o for o in result if o.spatial.horizontal_region.value == horizontal]
        if vertical:
            result = [o for o in result if o.spatial.vertical_region.value == vertical]
        return result
    
    def get_largest_object(self, class_name: Optional[str] = None) -> Optional[SceneObject]:
        """Get the largest object, optionally filtered by class"""
        candidates = self.objects
        if class_name:
            candidates = self.get_objects_by_class(class_name)
        if not candidates:
            return None
        return max(candidates, key=lambda o: o.bbox.area)
    
    def describe(self) -> str:
        """Generate a natural language scene description"""
        if not self.objects:
            return "Empty scene with no detected objects."
        
        lines = [f"Scene with {len(self.objects)} object(s):"]
        
        for obj in self.objects:
            size = obj.spatial.relative_size.value
            h_pos = obj.spatial.horizontal_region.value
            v_pos = obj.spatial.vertical_region.value
            lines.append(
                f"  - {size} {obj.class_name} in the {v_pos}-{h_pos} "
                f"({obj.confidence:.0%} confidence)"
            )
        
        if self.relations:
            lines.append(f"\nSpatial relations ({len(self.relations)}):")
            for rel in self.relations[:10]:  # Show first 10
                subj = self.objects[rel.subject_id].class_name
                obj = self.objects[rel.object_id].class_name
                lines.append(f"  - {rel.to_text(subj, obj)}")
        
        return "\n".join(lines)


# =============================================================================
# Scene Builder (converts detections to symbolic representation)
# =============================================================================

class SceneBuilder:
    """
    Converts raw detections into symbolic scene representations
    
    Usage:
        builder = SceneBuilder()
        scene = builder.build_from_detections(detection_result)
        print(scene.to_json())
    """
    
    def __init__(
        self,
        compute_relations: bool = True,
        distance_threshold: float = 0.3,  # Normalized distance for "near"
    ):
        """
        Args:
            compute_relations: Whether to compute pairwise relations
            distance_threshold: Max normalized distance for "near" relation
        """
        self.compute_relations = compute_relations
        self.distance_threshold = distance_threshold
    
    def _compute_horizontal_region(self, norm_x: float) -> HorizontalRegion:
        """Determine horizontal region from normalized x coordinate"""
        if norm_x < 0.33:
            return HorizontalRegion.LEFT
        elif norm_x > 0.67:
            return HorizontalRegion.RIGHT
        return HorizontalRegion.CENTER
    
    def _compute_vertical_region(self, norm_y: float) -> VerticalRegion:
        """Determine vertical region from normalized y coordinate"""
        if norm_y < 0.33:
            return VerticalRegion.TOP
        elif norm_y > 0.67:
            return VerticalRegion.BOTTOM
        return VerticalRegion.MIDDLE
    
    def _compute_relative_size(self, area_percent: float) -> RelativeSize:
        """Determine relative size from area percentage"""
        if area_percent < 2:
            return RelativeSize.TINY
        elif area_percent < 10:
            return RelativeSize.SMALL
        elif area_percent < 25:
            return RelativeSize.MEDIUM
        elif area_percent < 50:
            return RelativeSize.LARGE
        return RelativeSize.HUGE
    
    def _compute_spatial_attributes(
        self,
        bbox: BoundingBox,
        img_width: int,
        img_height: int
    ) -> SpatialAttributes:
        """Compute all spatial attributes for a bounding box"""
        # Normalized center position
        norm_cx = bbox.center_x / img_width
        norm_cy = bbox.center_y / img_height
        
        # Area percentage
        img_area = img_width * img_height
        area_percent = (bbox.area / img_area) * 100
        
        # Aspect ratio
        aspect_ratio = bbox.width / bbox.height if bbox.height > 0 else 1.0
        
        return SpatialAttributes(
            norm_center_x=norm_cx,
            norm_center_y=norm_cy,
            horizontal_region=self._compute_horizontal_region(norm_cx),
            vertical_region=self._compute_vertical_region(norm_cy),
            relative_size=self._compute_relative_size(area_percent),
            area_percentage=area_percent,
            aspect_ratio=aspect_ratio,
            is_wide=aspect_ratio > 1.5,
            is_tall=aspect_ratio < 0.67
        )
    
    def _compute_pairwise_relations(
        self,
        objects: List[SceneObject],
        img_width: int,
        img_height: int
    ) -> List[ObjectRelation]:
        """Compute spatial relations between all pairs of objects"""
        relations = []
        img_diagonal = math.sqrt(img_width**2 + img_height**2)
        
        for i, obj1 in enumerate(objects):
            for j, obj2 in enumerate(objects):
                if i >= j:  # Skip self and duplicates
                    continue
                
                bbox1, bbox2 = obj1.bbox, obj2.bbox
                
                # Horizontal relations (left/right)
                if bbox1.center_x < bbox2.center_x:
                    # How much is obj1 to the left?
                    h_diff = (bbox2.center_x - bbox1.center_x) / img_width
                    if h_diff > 0.1:  # Significant horizontal difference
                        conf = min(1.0, h_diff * 2)
                        relations.append(ObjectRelation(i, j, SpatialRelation.LEFT_OF, conf))
                        relations.append(ObjectRelation(j, i, SpatialRelation.RIGHT_OF, conf))
                
                # Vertical relations (above/below)
                if bbox1.center_y < bbox2.center_y:
                    v_diff = (bbox2.center_y - bbox1.center_y) / img_height
                    if v_diff > 0.1:
                        conf = min(1.0, v_diff * 2)
                        relations.append(ObjectRelation(i, j, SpatialRelation.ABOVE, conf))
                        relations.append(ObjectRelation(j, i, SpatialRelation.BELOW, conf))
                
                # Distance relations (near/far)
                norm_distance = bbox1.distance_to(bbox2) / img_diagonal
                if norm_distance < self.distance_threshold:
                    conf = 1.0 - (norm_distance / self.distance_threshold)
                    relations.append(ObjectRelation(i, j, SpatialRelation.NEAR, conf))
                    relations.append(ObjectRelation(j, i, SpatialRelation.NEAR, conf))
                
                # Containment relations
                if bbox1.contains(bbox2):
                    relations.append(ObjectRelation(j, i, SpatialRelation.INSIDE, 0.9))
                elif bbox2.contains(bbox1):
                    relations.append(ObjectRelation(i, j, SpatialRelation.INSIDE, 0.9))
                
                # Overlap relations
                iou = bbox1.iou(bbox2)
                if iou > 0.1 and iou < 0.8:
                    relations.append(ObjectRelation(i, j, SpatialRelation.OVERLAPS, iou))
        
        return relations
    
    def build_from_detections(self, detection_result) -> SceneRepresentation:
        """
        Build scene representation from YOLODetector output
        
        Args:
            detection_result: DetectionResult from YOLODetector
        
        Returns:
            SceneRepresentation with all objects and relations
        """
        img_w = detection_result.image_width
        img_h = detection_result.image_height
        
        # Convert detections to scene objects
        objects = []
        for i, det in enumerate(detection_result.detections):
            bbox = BoundingBox(
                x1=det.bbox_xyxy[0],
                y1=det.bbox_xyxy[1],
                x2=det.bbox_xyxy[2],
                y2=det.bbox_xyxy[3]
            )
            
            spatial = self._compute_spatial_attributes(bbox, img_w, img_h)
            
            scene_obj = SceneObject(
                id=i,
                class_name=det.class_name,
                class_id=det.class_id,
                confidence=det.confidence,
                bbox=bbox,
                spatial=spatial
            )
            objects.append(scene_obj)
        
        # Compute relations
        relations = []
        if self.compute_relations and len(objects) > 1:
            relations = self._compute_pairwise_relations(objects, img_w, img_h)
        
        return SceneRepresentation(
            image_width=img_w,
            image_height=img_h,
            objects=objects,
            relations=relations
        )
    
    def build_from_dict(
        self,
        detections: List[Dict],
        image_width: int,
        image_height: int
    ) -> SceneRepresentation:
        """
        Build scene from a list of detection dictionaries
        
        Args:
            detections: List of dicts with keys: class_name, class_id, confidence, bbox
            image_width: Image width in pixels
            image_height: Image height in pixels
        
        Returns:
            SceneRepresentation
        """
        objects = []
        for i, det in enumerate(detections):
            bbox_data = det["bbox"]
            bbox = BoundingBox(
                x1=bbox_data.get("x1", bbox_data.get("x", 0)),
                y1=bbox_data.get("y1", bbox_data.get("y", 0)),
                x2=bbox_data.get("x2", bbox_data.get("x", 0) + bbox_data.get("width", 0)),
                y2=bbox_data.get("y2", bbox_data.get("y", 0) + bbox_data.get("height", 0))
            )
            
            spatial = self._compute_spatial_attributes(bbox, image_width, image_height)
            
            scene_obj = SceneObject(
                id=i,
                class_name=det["class_name"],
                class_id=det.get("class_id", -1),
                confidence=det.get("confidence", 1.0),
                bbox=bbox,
                spatial=spatial
            )
            objects.append(scene_obj)
        
        relations = []
        if self.compute_relations and len(objects) > 1:
            relations = self._compute_pairwise_relations(objects, image_width, image_height)
        
        return SceneRepresentation(
            image_width=image_width,
            image_height=image_height,
            objects=objects,
            relations=relations
        )


# =============================================================================
# Demo
# =============================================================================

def demo_scene_representation():
    """Demonstrate scene representation with synthetic detections"""
    print("=" * 60)
    print("Scene Representation Demo")
    print("=" * 60)
    
    # Simulate detections (as if from YOLO)
    sample_detections = [
        {
            "class_name": "person",
            "class_id": 0,
            "confidence": 0.92,
            "bbox": {"x1": 50, "y1": 100, "x2": 200, "y2": 400}
        },
        {
            "class_name": "dog",
            "class_id": 16,
            "confidence": 0.87,
            "bbox": {"x1": 250, "y1": 350, "x2": 400, "y2": 450}
        },
        {
            "class_name": "car",
            "class_id": 2,
            "confidence": 0.95,
            "bbox": {"x1": 500, "y1": 200, "x2": 750, "y2": 380}
        },
        {
            "class_name": "person",
            "class_id": 0,
            "confidence": 0.78,
            "bbox": {"x1": 600, "y1": 150, "x2": 680, "y2": 350}
        }
    ]
    
    # Build scene representation
    builder = SceneBuilder()
    scene = builder.build_from_dict(
        sample_detections,
        image_width=800,
        image_height=600
    )
    
    # Print description
    print("\n" + scene.describe())
    
    # Print full JSON
    print("\n" + "-" * 40)
    print("JSON Representation:")
    print("-" * 40)
    print(scene.to_json())
    
    # Query examples
    print("\n" + "-" * 40)
    print("Query Examples:")
    print("-" * 40)
    
    # Find objects on the left
    left_objects = scene.get_objects_in_region(horizontal="left")
    print(f"\nObjects on LEFT: {[o.class_name for o in left_objects]}")
    
    # Find the largest person
    largest_person = scene.get_largest_object(class_name="person")
    if largest_person:
        print(f"Largest person: id={largest_person.id}, "
              f"area={largest_person.spatial.area_percentage:.1f}%")
    
    # Find all relations involving dogs
    dog_relations = [r for r in scene.relations 
                     if scene.objects[r.subject_id].class_name == "dog"]
    print(f"\nRelations where dog is subject:")
    for rel in dog_relations:
        obj = scene.objects[rel.object_id]
        print(f"  - dog is {rel.relation.value.replace('_', ' ')} {obj.class_name}")
    
    print("\n" + "=" * 60)
    return scene


if __name__ == "__main__":
    demo_scene_representation()

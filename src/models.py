"""
Model definitions: YOLOv8 + CLIP integration

YOLOv8 High-Level Overview
==========================

YOLOv8 (You Only Look Once, version 8) is a single-stage object detector that 
processes an entire image in one forward pass to predict bounding boxes and class
probabilities simultaneously. Unlike two-stage detectors (e.g., Faster R-CNN) that 
first propose regions then classify them, YOLO treats detection as a regression 
problem—directly predicting box coordinates and class scores from image features.

Architecture: The model has three main components:
1. **Backbone** (CSPDarknet): Extracts multi-scale feature maps from the input image
2. **Neck** (PANet/FPN): Fuses features from different scales for better detection 
   of objects at various sizes
3. **Head**: Predicts bounding boxes (x, y, w, h), objectness scores, and class 
   probabilities for each anchor position

YOLOv8 outputs are post-processed with Non-Maximum Suppression (NMS) to remove 
duplicate detections, keeping only the highest-confidence box per object.

Limitations of Object Detection (vs. Grounding)
===============================================
- Detects only predefined classes (COCO: 80 classes) — cannot find "the red mug"
- No understanding of attributes, spatial relations, or context
- Cannot distinguish between multiple instances of same class based on description
- This is why we combine YOLO proposals with CLIP for vision-language grounding
"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import json

import torch
import numpy as np
from PIL import Image


# =============================================================================
# Data Classes for Structured Output
# =============================================================================

@dataclass
class Detection:
    """
    Single object detection result
    
    All coordinates are in pixels (absolute, not normalized).
    """
    class_id: int           # COCO class index (0-79)
    class_name: str         # Human-readable class name
    confidence: float       # Detection confidence (0-1)
    bbox_xyxy: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    bbox_xywh: Tuple[float, float, float, float]  # (x, y, width, height)
    
    def to_dict(self) -> Dict:
        """Convert to JSON-serializable dictionary"""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": {
                "x1": round(self.bbox_xyxy[0], 2),
                "y1": round(self.bbox_xyxy[1], 2),
                "x2": round(self.bbox_xyxy[2], 2),
                "y2": round(self.bbox_xyxy[3], 2),
                "width": round(self.bbox_xywh[2], 2),
                "height": round(self.bbox_xywh[3], 2)
            }
        }


@dataclass
class DetectionResult:
    """
    Complete detection result for one image
    """
    image_path: str
    image_width: int
    image_height: int
    num_detections: int
    detections: List[Detection]
    inference_time_ms: float
    
    def to_dict(self) -> Dict:
        """Convert to JSON-serializable dictionary"""
        return {
            "image_path": self.image_path,
            "image_size": {
                "width": self.image_width,
                "height": self.image_height
            },
            "num_detections": self.num_detections,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "detections": [d.to_dict() for d in self.detections]
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string"""
        return json.dumps(self.to_dict(), indent=indent)


# =============================================================================
# YOLOv8 Detector Wrapper
# =============================================================================

class YOLODetector:
    """
    YOLOv8 Object Detector Wrapper
    
    Provides a clean interface for:
    - Loading pretrained YOLOv8 models
    - Running inference on images
    - Extracting structured detection results
    
    Example:
        detector = YOLODetector(model_size="n")  # nano model
        result = detector.detect("image.jpg")
        print(result.to_json())
    """
    
    # Available model sizes (speed vs accuracy tradeoff)
    MODEL_SIZES = {
        "n": "yolov8n.pt",   # Nano:   fastest, least accurate
        "s": "yolov8s.pt",   # Small:  good balance
        "m": "yolov8m.pt",   # Medium: better accuracy
        "l": "yolov8l.pt",   # Large:  high accuracy
        "x": "yolov8x.pt",   # XLarge: best accuracy, slowest
    }
    
    def __init__(
        self,
        model_size: str = "n",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Optional[str] = None
    ):
        """
        Initialize YOLOv8 detector
        
        Args:
            model_size: Model variant ("n", "s", "m", "l", "x")
            confidence_threshold: Minimum confidence to keep detection
            iou_threshold: IoU threshold for NMS
            device: "cuda", "cpu", or None for auto-detection
        """
        from ultralytics import YOLO
        
        if model_size not in self.MODEL_SIZES:
            raise ValueError(f"Invalid model_size. Choose from: {list(self.MODEL_SIZES.keys())}")
        
        self.model_size = model_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # Load pretrained model
        model_name = self.MODEL_SIZES[model_size]
        print(f"Loading YOLOv8-{model_size} on {self.device}...")
        self.model = YOLO(model_name)
        self.model.to(self.device)
        
        # Store class names (COCO dataset: 80 classes)
        self.class_names = self.model.names
        print(f"Loaded {len(self.class_names)} classes")
    
    def detect(
        self,
        image: str | Path | np.ndarray | Image.Image,
        confidence_threshold: Optional[float] = None,
        classes: Optional[List[int]] = None
    ) -> DetectionResult:
        """
        Run object detection on a single image
        
        Args:
            image: Image path, numpy array, or PIL Image
            confidence_threshold: Override default confidence threshold
            classes: Filter to specific class IDs (e.g., [0, 2] for person, car)
        
        Returns:
            DetectionResult with all detections
        """
        import time
        
        conf = confidence_threshold or self.confidence_threshold
        
        # Get image info
        if isinstance(image, (str, Path)):
            image_path = str(image)
            pil_img = Image.open(image_path)
            img_width, img_height = pil_img.size
        elif isinstance(image, Image.Image):
            image_path = "PIL_Image"
            img_width, img_height = image.size
        elif isinstance(image, np.ndarray):
            image_path = "numpy_array"
            img_height, img_width = image.shape[:2]
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
        
        # Run inference
        start_time = time.perf_counter()
        results = self.model(
            image,
            conf=conf,
            iou=self.iou_threshold,
            classes=classes,
            verbose=False
        )
        inference_time = (time.perf_counter() - start_time) * 1000  # ms
        
        # Parse results
        detections = []
        result = results[0]  # Single image
        
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            
            for i in range(len(boxes)):
                # Extract box coordinates
                xyxy = boxes.xyxy[i].cpu().numpy()
                x1, y1, x2, y2 = xyxy
                
                # Calculate xywh
                w = x2 - x1
                h = y2 - y1
                
                # Get class and confidence
                class_id = int(boxes.cls[i].cpu().numpy())
                confidence = float(boxes.conf[i].cpu().numpy())
                class_name = self.class_names[class_id]
                
                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    bbox_xywh=(float(x1), float(y1), float(w), float(h))
                )
                detections.append(detection)
        
        return DetectionResult(
            image_path=image_path,
            image_width=img_width,
            image_height=img_height,
            num_detections=len(detections),
            detections=detections,
            inference_time_ms=inference_time
        )
    
    def detect_batch(
        self,
        images: List[str | Path],
        confidence_threshold: Optional[float] = None
    ) -> List[DetectionResult]:
        """
        Run detection on multiple images
        
        Args:
            images: List of image paths
            confidence_threshold: Override default threshold
        
        Returns:
            List of DetectionResult objects
        """
        return [self.detect(img, confidence_threshold) for img in images]
    
    def get_class_names(self) -> Dict[int, str]:
        """Get mapping of class IDs to names"""
        return dict(self.class_names)
    
    def filter_by_class(
        self,
        result: DetectionResult,
        class_names: List[str]
    ) -> List[Detection]:
        """
        Filter detections to specific classes by name
        
        Args:
            result: DetectionResult to filter
            class_names: List of class names to keep (e.g., ["person", "car"])
        
        Returns:
            Filtered list of Detection objects
        """
        class_names_lower = [c.lower() for c in class_names]
        return [
            d for d in result.detections 
            if d.class_name.lower() in class_names_lower
        ]


# =============================================================================
# Demo / Testing
# =============================================================================

def demo_yolo_detection(image_path: Optional[str] = None):
    """
    Demonstrate YOLOv8 detection with sample output
    
    Args:
        image_path: Path to test image (uses sample if None)
    """
    print("=" * 60)
    print("YOLOv8 Detection Demo")
    print("=" * 60)
    
    # Initialize detector
    detector = YOLODetector(model_size="n", confidence_threshold=0.3)
    
    if image_path is None:
        # Create a simple test image (blank with text)
        print("\nNo image provided. Creating synthetic test...")
        test_img = np.zeros((480, 640, 3), dtype=np.uint8)
        test_img[:] = (100, 120, 140)  # Gray background
        
        result = detector.detect(test_img)
        print(f"\nDetections on blank image: {result.num_detections}")
        print("(Expected: 0 detections on blank image)")
    else:
        result = detector.detect(image_path)
        
        print(f"\nImage: {result.image_path}")
        print(f"Size: {result.image_width}x{result.image_height}")
        print(f"Inference time: {result.inference_time_ms:.1f}ms")
        print(f"Detections: {result.num_detections}")
        
        if result.detections:
            print("\nDetected objects:")
            for i, det in enumerate(result.detections[:10]):  # Show first 10
                print(f"  [{i+1}] {det.class_name}: {det.confidence:.2%} "
                      f"@ ({det.bbox_xyxy[0]:.0f}, {det.bbox_xyxy[1]:.0f}) "
                      f"-> ({det.bbox_xyxy[2]:.0f}, {det.bbox_xyxy[3]:.0f})")
        
        # Show JSON output
        print("\n" + "-" * 40)
        print("JSON Output (first 2 detections):")
        print("-" * 40)
        
        # Create truncated output for display
        output = result.to_dict()
        output["detections"] = output["detections"][:2]
        print(json.dumps(output, indent=2))
    
    print("\n" + "=" * 60)
    return result


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        demo_yolo_detection(sys.argv[1])
    else:
        demo_yolo_detection()

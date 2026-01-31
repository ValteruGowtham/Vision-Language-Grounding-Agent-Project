"""
End-to-End Vision-Language Grounding Pipeline

A modular, debuggable pipeline for grounding natural language queries in images.

Pipeline Stages:
================
1. DETECTION:   Image → YOLOv8 → Bounding boxes + classes
2. SCENE:       Detections → Scene representation with spatial attributes  
3. ENCODING:    Query + Regions → CLIP embeddings → Similarity scores
4. REASONING:   Query parsing → Spatial constraint evaluation → Score fusion
5. OUTPUT:      Ranked candidates → Best match with explanation

Each stage is:
- Independent: Can be run/tested separately
- Logged: Full visibility into intermediate results
- Configurable: Adjustable parameters per stage
"""

import logging
import time
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Union, Any
from pathlib import Path
from enum import Enum

import numpy as np
from PIL import Image

# Import pipeline components
from models import YOLODetector, DetectionResult
from scene import SceneBuilder, SceneRepresentation, SceneObject
from clip_encoder import CLIPEncoder, GroundingResult
from spatial_reasoning import SpatialReasoner, ScoredCandidate, QueryParser


# =============================================================================
# Logging Setup
# =============================================================================

def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    verbose: bool = False
) -> logging.Logger:
    """
    Configure logging for the pipeline
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file to write logs
        verbose: If True, set DEBUG level
    
    Returns:
        Configured logger
    """
    if verbose:
        level = logging.DEBUG
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Get logger
    logger = logging.getLogger('grounding')
    logger.setLevel(level)
    logger.handlers = []  # Clear existing handlers
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# =============================================================================
# Pipeline Stage Results
# =============================================================================

class PipelineStage(Enum):
    """Pipeline stages for tracking"""
    DETECTION = "detection"
    SCENE = "scene"
    ENCODING = "encoding"
    REASONING = "reasoning"
    OUTPUT = "output"


@dataclass
class StageResult:
    """Result from a pipeline stage"""
    stage: PipelineStage
    success: bool
    duration_ms: float
    data: Any
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "stage": self.stage.value,
            "success": self.success,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error
        }


@dataclass
class PipelineResult:
    """Complete pipeline execution result"""
    query: str
    image_path: str
    success: bool
    total_duration_ms: float
    
    # Stage results
    stages: Dict[str, StageResult] = field(default_factory=dict)
    
    # Final output
    best_match: Optional[Dict] = None
    all_candidates: List[Dict] = field(default_factory=list)
    
    # Intermediate data (for debugging)
    scene: Optional[SceneRepresentation] = None
    clip_scores: Optional[Dict[int, float]] = None
    parsed_query: Optional[Dict] = None
    
    def to_dict(self, include_debug: bool = False) -> Dict:
        result = {
            "query": self.query,
            "image_path": self.image_path,
            "success": self.success,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
            "best_match": self.best_match,
            "num_candidates": len(self.all_candidates)
        }
        
        if include_debug:
            result["all_candidates"] = self.all_candidates
            result["clip_scores"] = self.clip_scores
            result["parsed_query"] = self.parsed_query
            if self.scene:
                result["scene"] = self.scene.to_dict()
        
        return result
    
    def to_json(self, include_debug: bool = False, indent: int = 2) -> str:
        return json.dumps(self.to_dict(include_debug), indent=indent)


# =============================================================================
# Pipeline Configuration
# =============================================================================

@dataclass
class PipelineConfig:
    """Configuration for the grounding pipeline"""
    
    # YOLO settings
    yolo_model_size: str = "n"
    yolo_confidence: float = 0.25
    yolo_iou_threshold: float = 0.45
    
    # CLIP settings
    clip_model_name: str = "ViT-B/32"
    clip_region_padding: float = 0.1
    
    # Reasoning settings
    clip_weight: float = 0.6
    spatial_weight: float = 0.4
    min_spatial_score: float = 0.1
    
    # Pipeline settings
    device: Optional[str] = None  # Auto-detect
    cache_models: bool = True
    
    def to_dict(self) -> Dict:
        return asdict(self)


# =============================================================================
# Main Pipeline Class
# =============================================================================

class GroundingPipeline:
    """
    End-to-End Vision-Language Grounding Pipeline
    
    Orchestrates detection, scene building, CLIP encoding, and spatial reasoning
    to ground natural language queries in images.
    
    Example:
        pipeline = GroundingPipeline()
        result = pipeline.run("image.jpg", "the red cup on the left table")
        print(result.best_match)
    
    Each component can also be accessed independently:
        detections = pipeline.detect("image.jpg")
        scene = pipeline.build_scene(detections)
        clip_scores = pipeline.encode("query", "image.jpg", scene)
        result = pipeline.reason("query", scene, clip_scores)
    """
    
    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the grounding pipeline
        
        Args:
            config: Pipeline configuration
            logger: Logger instance (creates default if None)
        """
        self.config = config or PipelineConfig()
        self.logger = logger or setup_logging()
        
        # Lazy-loaded models
        self._yolo: Optional[YOLODetector] = None
        self._clip: Optional[CLIPEncoder] = None
        self._scene_builder: Optional[SceneBuilder] = None
        self._reasoner: Optional[SpatialReasoner] = None
        
        self.logger.info("Pipeline initialized with config: %s", self.config.to_dict())
    
    # -------------------------------------------------------------------------
    # Model Accessors (Lazy Loading)
    # -------------------------------------------------------------------------
    
    @property
    def yolo(self) -> YOLODetector:
        """Get YOLO detector (lazy loaded)"""
        if self._yolo is None:
            self.logger.info("Loading YOLO model (size=%s)...", self.config.yolo_model_size)
            self._yolo = YOLODetector(
                model_size=self.config.yolo_model_size,
                confidence_threshold=self.config.yolo_confidence,
                iou_threshold=self.config.yolo_iou_threshold,
                device=self.config.device
            )
        return self._yolo
    
    @property
    def clip(self) -> CLIPEncoder:
        """Get CLIP encoder (lazy loaded)"""
        if self._clip is None:
            self.logger.info("Loading CLIP model (%s)...", self.config.clip_model_name)
            self._clip = CLIPEncoder(
                model_name=self.config.clip_model_name,
                device=self.config.device
            )
        return self._clip
    
    @property
    def scene_builder(self) -> SceneBuilder:
        """Get scene builder"""
        if self._scene_builder is None:
            self._scene_builder = SceneBuilder(compute_relations=True)
        return self._scene_builder
    
    @property
    def reasoner(self) -> SpatialReasoner:
        """Get spatial reasoner"""
        if self._reasoner is None:
            self._reasoner = SpatialReasoner(
                clip_weight=self.config.clip_weight,
                spatial_weight=self.config.spatial_weight,
                min_spatial_score=self.config.min_spatial_score
            )
        return self._reasoner
    
    # -------------------------------------------------------------------------
    # Stage 1: Detection
    # -------------------------------------------------------------------------
    
    def detect(self, image: Union[str, Path, Image.Image]) -> StageResult:
        """
        Stage 1: Run object detection
        
        Args:
            image: Image path or PIL Image
        
        Returns:
            StageResult containing DetectionResult
        """
        self.logger.info("[DETECTION] Starting object detection...")
        start_time = time.perf_counter()
        
        try:
            result = self.yolo.detect(image)
            duration = (time.perf_counter() - start_time) * 1000
            
            self.logger.info("[DETECTION] Found %d objects in %.1fms",
                           result.num_detections, duration)
            
            # Log each detection at DEBUG level
            for det in result.detections:
                self.logger.debug("  - %s (%.2f) @ (%.0f,%.0f)-(%.0f,%.0f)",
                                det.class_name, det.confidence,
                                *det.bbox_xyxy)
            
            return StageResult(
                stage=PipelineStage.DETECTION,
                success=True,
                duration_ms=duration,
                data=result
            )
            
        except Exception as e:
            duration = (time.perf_counter() - start_time) * 1000
            self.logger.error("[DETECTION] Failed: %s", str(e))
            return StageResult(
                stage=PipelineStage.DETECTION,
                success=False,
                duration_ms=duration,
                data=None,
                error=str(e)
            )
    
    # -------------------------------------------------------------------------
    # Stage 2: Scene Building
    # -------------------------------------------------------------------------
    
    def build_scene(self, detections: DetectionResult) -> StageResult:
        """
        Stage 2: Build scene representation from detections
        
        Args:
            detections: DetectionResult from Stage 1
        
        Returns:
            StageResult containing SceneRepresentation
        """
        self.logger.info("[SCENE] Building scene representation...")
        start_time = time.perf_counter()
        
        try:
            scene = self.scene_builder.build_from_detections(detections)
            duration = (time.perf_counter() - start_time) * 1000
            
            self.logger.info("[SCENE] Built scene with %d objects, %d relations in %.1fms",
                           len(scene.objects), len(scene.relations), duration)
            
            # Log spatial attributes at DEBUG level
            for obj in scene.objects:
                self.logger.debug("  - [%d] %s: %s-%s, %s",
                                obj.id, obj.class_name,
                                obj.spatial.horizontal_region.value,
                                obj.spatial.vertical_region.value,
                                obj.spatial.relative_size.value)
            
            return StageResult(
                stage=PipelineStage.SCENE,
                success=True,
                duration_ms=duration,
                data=scene
            )
            
        except Exception as e:
            duration = (time.perf_counter() - start_time) * 1000
            self.logger.error("[SCENE] Failed: %s", str(e))
            return StageResult(
                stage=PipelineStage.SCENE,
                success=False,
                duration_ms=duration,
                data=None,
                error=str(e)
            )
    
    # -------------------------------------------------------------------------
    # Stage 3: CLIP Encoding
    # -------------------------------------------------------------------------
    
    def encode(
        self,
        query: str,
        image: Union[str, Path, Image.Image],
        scene: SceneRepresentation
    ) -> StageResult:
        """
        Stage 3: Encode query and regions with CLIP
        
        Args:
            query: Natural language query
            image: Source image
            scene: SceneRepresentation from Stage 2
        
        Returns:
            StageResult containing {object_id: similarity} dict
        """
        self.logger.info("[ENCODING] Computing CLIP embeddings for '%s'...", query)
        start_time = time.perf_counter()
        
        try:
            # Encode text
            text_emb = self.clip.encode_text(query)
            self.logger.debug("  Text embedding: dim=%d", text_emb.dim)
            
            # Encode regions
            bboxes = [(o.bbox.x1, o.bbox.y1, o.bbox.x2, o.bbox.y2) for o in scene.objects]
            object_ids = [o.id for o in scene.objects]
            class_names = [o.class_name for o in scene.objects]
            
            image_embs = self.clip.encode_regions(
                image, bboxes, object_ids, class_names,
                padding=self.config.clip_region_padding
            )
            self.logger.debug("  Encoded %d regions", len(image_embs))
            
            # Compute similarities
            similarities = self.clip.compute_similarity(text_emb, image_embs)
            clip_scores = {r.object_id: r.similarity for r in similarities}
            
            duration = (time.perf_counter() - start_time) * 1000
            
            self.logger.info("[ENCODING] Computed %d similarity scores in %.1fms",
                           len(clip_scores), duration)
            
            # Log scores at DEBUG level
            for sim in similarities:
                self.logger.debug("  - [%d] %s: %.4f",
                                sim.object_id, sim.class_name, sim.similarity)
            
            return StageResult(
                stage=PipelineStage.ENCODING,
                success=True,
                duration_ms=duration,
                data=clip_scores
            )
            
        except Exception as e:
            duration = (time.perf_counter() - start_time) * 1000
            self.logger.error("[ENCODING] Failed: %s", str(e))
            return StageResult(
                stage=PipelineStage.ENCODING,
                success=False,
                duration_ms=duration,
                data=None,
                error=str(e)
            )
    
    # -------------------------------------------------------------------------
    # Stage 4: Spatial Reasoning
    # -------------------------------------------------------------------------
    
    def reason(
        self,
        query: str,
        scene: SceneRepresentation,
        clip_scores: Dict[int, float]
    ) -> StageResult:
        """
        Stage 4: Apply spatial reasoning to rank candidates
        
        Args:
            query: Natural language query
            scene: SceneRepresentation from Stage 2
            clip_scores: CLIP similarity scores from Stage 3
        
        Returns:
            StageResult containing reasoning result dict
        """
        self.logger.info("[REASONING] Applying spatial reasoning...")
        start_time = time.perf_counter()
        
        try:
            # Parse query
            parsed = self.reasoner.parser.parse(query)
            self.logger.debug("  Parsed query: %s", {
                "target": parsed.target_description,
                "position": parsed.absolute_position,
                "constraints": parsed.relative_constraints,
                "size": parsed.size_constraint
            })
            
            # Apply reasoning
            result = self.reasoner.ground(query, scene, clip_scores, return_all=True)
            duration = (time.perf_counter() - start_time) * 1000
            
            if result["best_match"]:
                bm = result["best_match"]
                self.logger.info("[REASONING] Best match: %s (combined=%.4f) in %.1fms",
                               bm["class_name"], bm["combined_score"], duration)
                self.logger.debug("  CLIP: %.4f, Spatial: %.4f",
                                bm["clip_score"], bm["spatial_score"])
            else:
                self.logger.warning("[REASONING] No match found")
            
            return StageResult(
                stage=PipelineStage.REASONING,
                success=True,
                duration_ms=duration,
                data=result
            )
            
        except Exception as e:
            duration = (time.perf_counter() - start_time) * 1000
            self.logger.error("[REASONING] Failed: %s", str(e))
            return StageResult(
                stage=PipelineStage.REASONING,
                success=False,
                duration_ms=duration,
                data=None,
                error=str(e)
            )
    
    # -------------------------------------------------------------------------
    # Full Pipeline Execution
    # -------------------------------------------------------------------------
    
    def run(
        self,
        image: Union[str, Path],
        query: str,
        return_debug: bool = False
    ) -> PipelineResult:
        """
        Run the full grounding pipeline
        
        Args:
            image: Path to image file
            query: Natural language query
            return_debug: Include intermediate data in result
        
        Returns:
            PipelineResult with best match and all candidates
        """
        image_path = str(image)
        self.logger.info("=" * 60)
        self.logger.info("PIPELINE START: '%s'", query)
        self.logger.info("Image: %s", image_path)
        self.logger.info("=" * 60)
        
        pipeline_start = time.perf_counter()
        stages: Dict[str, StageResult] = {}
        
        # Initialize result
        result = PipelineResult(
            query=query,
            image_path=image_path,
            success=False,
            total_duration_ms=0
        )
        
        # Stage 1: Detection
        stage_result = self.detect(image)
        stages["detection"] = stage_result
        if not stage_result.success:
            result.stages = stages
            result.total_duration_ms = (time.perf_counter() - pipeline_start) * 1000
            return result
        detections: DetectionResult = stage_result.data
        
        # Check for empty detections
        if detections.num_detections == 0:
            self.logger.warning("No objects detected in image")
            result.stages = stages
            result.total_duration_ms = (time.perf_counter() - pipeline_start) * 1000
            return result
        
        # Stage 2: Scene Building
        stage_result = self.build_scene(detections)
        stages["scene"] = stage_result
        if not stage_result.success:
            result.stages = stages
            result.total_duration_ms = (time.perf_counter() - pipeline_start) * 1000
            return result
        scene: SceneRepresentation = stage_result.data
        
        # Stage 3: CLIP Encoding
        stage_result = self.encode(query, image, scene)
        stages["encoding"] = stage_result
        if not stage_result.success:
            result.stages = stages
            result.total_duration_ms = (time.perf_counter() - pipeline_start) * 1000
            return result
        clip_scores: Dict[int, float] = stage_result.data
        
        # Stage 4: Reasoning
        stage_result = self.reason(query, scene, clip_scores)
        stages["reasoning"] = stage_result
        if not stage_result.success:
            result.stages = stages
            result.total_duration_ms = (time.perf_counter() - pipeline_start) * 1000
            return result
        reasoning_result = stage_result.data
        
        # Build final result
        total_duration = (time.perf_counter() - pipeline_start) * 1000
        
        result.success = True
        result.stages = stages
        result.total_duration_ms = total_duration
        result.best_match = reasoning_result.get("best_match")
        result.all_candidates = reasoning_result.get("all_candidates", [])
        
        # Include debug data if requested
        if return_debug:
            result.scene = scene
            result.clip_scores = clip_scores
            result.parsed_query = reasoning_result.get("parsed")
        
        self.logger.info("=" * 60)
        self.logger.info("PIPELINE COMPLETE in %.1fms", total_duration)
        if result.best_match:
            self.logger.info("Result: %s (score=%.4f)",
                           result.best_match["class_name"],
                           result.best_match["combined_score"])
        self.logger.info("=" * 60)
        
        return result
    
    # -------------------------------------------------------------------------
    # Batch Processing
    # -------------------------------------------------------------------------
    
    def run_batch(
        self,
        image: Union[str, Path],
        queries: List[str]
    ) -> List[PipelineResult]:
        """
        Run multiple queries on the same image (shares detection/scene)
        
        Args:
            image: Path to image file
            queries: List of natural language queries
        
        Returns:
            List of PipelineResult objects
        """
        self.logger.info("Batch processing %d queries on %s", len(queries), image)
        
        # Run detection and scene building once
        det_result = self.detect(image)
        if not det_result.success:
            return [PipelineResult(
                query=q, image_path=str(image), success=False,
                total_duration_ms=det_result.duration_ms
            ) for q in queries]
        
        scene_result = self.build_scene(det_result.data)
        if not scene_result.success:
            return [PipelineResult(
                query=q, image_path=str(image), success=False,
                total_duration_ms=det_result.duration_ms + scene_result.duration_ms
            ) for q in queries]
        
        scene = scene_result.data
        
        # Process each query
        results = []
        for query in queries:
            self.logger.info("Processing query: '%s'", query)
            
            # Encode and reason for each query
            enc_result = self.encode(query, image, scene)
            if not enc_result.success:
                results.append(PipelineResult(
                    query=query, image_path=str(image), success=False,
                    total_duration_ms=enc_result.duration_ms
                ))
                continue
            
            reason_result = self.reason(query, scene, enc_result.data)
            
            results.append(PipelineResult(
                query=query,
                image_path=str(image),
                success=reason_result.success,
                total_duration_ms=enc_result.duration_ms + reason_result.duration_ms,
                stages={
                    "encoding": enc_result,
                    "reasoning": reason_result
                },
                best_match=reason_result.data.get("best_match") if reason_result.data else None,
                all_candidates=reason_result.data.get("all_candidates", []) if reason_result.data else []
            ))
        
        return results


# =============================================================================
# Convenience Functions
# =============================================================================

def ground(
    image: Union[str, Path],
    query: str,
    config: Optional[PipelineConfig] = None,
    verbose: bool = False
) -> PipelineResult:
    """
    One-liner for grounding a query in an image
    
    Args:
        image: Path to image
        query: Natural language query
        config: Optional pipeline configuration
        verbose: Enable debug logging
    
    Returns:
        PipelineResult
    """
    logger = setup_logging(verbose=verbose)
    pipeline = GroundingPipeline(config=config, logger=logger)
    return pipeline.run(image, query)


# =============================================================================
# Module Test
# =============================================================================

if __name__ == "__main__":
    # This allows testing with: python -m src.pipeline
    print("Pipeline module loaded. Use GroundingPipeline class or ground() function.")

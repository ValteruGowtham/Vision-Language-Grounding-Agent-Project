"""
CLIP-Based Semantic Matching Module

What is CLIP?
=============

CLIP (Contrastive Language-Image Pre-training) is a neural network trained on 
400 million image-text pairs from the internet. It learns to map images and text 
into a shared embedding space where semantically similar concepts are close together.

Architecture:
- **Image Encoder**: Vision Transformer (ViT) or ResNet that maps images → 512/768-dim vectors
- **Text Encoder**: Transformer that maps text → same dimensional vectors
- **Training**: Contrastive loss that pulls matching image-text pairs together

Why CLIP Helps Vision-Language Grounding:
=========================================

1. **Open Vocabulary**: Unlike YOLO (80 fixed classes), CLIP understands ANY text
   - YOLO: Can detect "person" but not "person wearing red jacket"
   - CLIP: Can match "the tall person in blue near the door"

2. **Attribute Understanding**: CLIP encodes colors, sizes, actions, relations
   - "red car" vs "blue car" have different embeddings
   - "sitting dog" vs "running dog" are distinguishable

3. **No Training Required**: Pretrained CLIP works zero-shot
   - Just encode query + crop regions → compare similarities

4. **Semantic Matching**: Finds conceptual matches, not just visual
   - Query "puppy" can match image of "dog" (semantic similarity)

Grounding Pipeline:
==================

1. YOLO detects objects → bounding boxes
2. Crop each detected region from image
3. CLIP encodes: text query → text_embedding
4. CLIP encodes: each crop → image_embeddings
5. Cosine similarity: text_embedding · image_embeddings
6. Rank objects by similarity → best match is grounded object
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
import numpy as np

import torch
import torch.nn.functional as F
from PIL import Image


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class TextEmbedding:
    """Text query embedding"""
    text: str
    embedding: np.ndarray  # Shape: (embed_dim,)
    
    @property
    def dim(self) -> int:
        return self.embedding.shape[0]


@dataclass
class ImageEmbedding:
    """Image region embedding"""
    object_id: int
    embedding: np.ndarray  # Shape: (embed_dim,)
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    class_name: Optional[str] = None
    
    @property
    def dim(self) -> int:
        return self.embedding.shape[0]


@dataclass
class SimilarityResult:
    """Result of comparing text to image regions"""
    object_id: int
    class_name: str
    similarity: float  # Cosine similarity (-1 to 1)
    bbox: Tuple[float, float, float, float]
    rank: int  # 1 = best match
    
    def to_dict(self) -> Dict:
        return {
            "object_id": self.object_id,
            "class_name": self.class_name,
            "similarity": round(self.similarity, 4),
            "bbox": {
                "x1": round(self.bbox[0], 1),
                "y1": round(self.bbox[1], 1),
                "x2": round(self.bbox[2], 1),
                "y2": round(self.bbox[3], 1)
            },
            "rank": self.rank
        }


@dataclass 
class GroundingResult:
    """Complete grounding result for a query"""
    query: str
    image_path: str
    num_candidates: int
    best_match: Optional[SimilarityResult]
    all_matches: List[SimilarityResult]
    
    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "image_path": self.image_path,
            "num_candidates": self.num_candidates,
            "best_match": self.best_match.to_dict() if self.best_match else None,
            "all_matches": [m.to_dict() for m in self.all_matches]
        }


# =============================================================================
# CLIP Encoder Wrapper
# =============================================================================

class CLIPEncoder:
    """
    CLIP Model Wrapper for Vision-Language Matching
    
    Provides clean interface for:
    - Loading pretrained CLIP models
    - Encoding text queries
    - Encoding image regions (crops)
    - Computing text-image similarities
    
    Example:
        encoder = CLIPEncoder(model_name="ViT-B/32")
        
        # Encode text
        text_emb = encoder.encode_text("a red car")
        
        # Encode image regions
        image_embs = encoder.encode_regions(image, bboxes)
        
        # Compute similarities
        similarities = encoder.compute_similarity(text_emb, image_embs)
    """
    
    # Available models (speed vs accuracy)
    AVAILABLE_MODELS = [
        "ViT-B/32",   # Fast, good accuracy (default)
        "ViT-B/16",   # Better accuracy, slower
        "ViT-L/14",   # Best accuracy, slowest
        "RN50",       # ResNet-50 backbone
        "RN101",      # ResNet-101 backbone
    ]
    
    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: Optional[str] = None
    ):
        """
        Initialize CLIP encoder
        
        Args:
            model_name: CLIP model variant
            device: "cuda", "cpu", or None for auto-detection
        """
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.model_name = model_name
        
        # Try to load CLIP (handle different package names)
        print(f"Loading CLIP {model_name} on {self.device}...")
        
        try:
            # Try OpenAI's clip package first
            import clip
            self.model, self.preprocess = clip.load(model_name, device=self.device)
            self._tokenize = clip.tokenize
            self._clip_package = "clip"
        except ImportError:
            # Fall back to open_clip
            try:
                import open_clip
                # Map model names
                model_map = {
                    "ViT-B/32": ("ViT-B-32", "openai"),
                    "ViT-B/16": ("ViT-B-16", "openai"),
                    "ViT-L/14": ("ViT-L-14", "openai"),
                    "RN50": ("RN50", "openai"),
                    "RN101": ("RN101", "openai"),
                }
                if model_name in model_map:
                    arch, pretrained = model_map[model_name]
                else:
                    arch, pretrained = model_name, "openai"
                
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    arch, pretrained=pretrained, device=self.device
                )
                self._tokenize = open_clip.get_tokenizer(arch)
                self._clip_package = "open_clip"
            except ImportError:
                raise ImportError(
                    "Neither 'clip' nor 'open_clip' package found. "
                    "Install with: pip install open-clip-torch"
                )
        
        self.model.eval()
        self.embed_dim = self.model.visual.output_dim if hasattr(self.model.visual, 'output_dim') else 512
        print(f"CLIP loaded. Embedding dimension: {self.embed_dim}")
    
    @torch.no_grad()
    def encode_text(self, text: Union[str, List[str]]) -> Union[TextEmbedding, List[TextEmbedding]]:
        """
        Encode text query into embedding
        
        Args:
            text: Single string or list of strings
        
        Returns:
            TextEmbedding or list of TextEmbedding
        """
        single_input = isinstance(text, str)
        texts = [text] if single_input else text
        
        # Tokenize
        if self._clip_package == "clip":
            tokens = self._tokenize(texts).to(self.device)
        else:
            tokens = self._tokenize(texts).to(self.device)
        
        # Encode
        text_features = self.model.encode_text(tokens)
        
        # Normalize to unit vectors
        text_features = F.normalize(text_features, dim=-1)
        
        # Convert to numpy
        embeddings = text_features.cpu().numpy()
        
        # Create TextEmbedding objects
        results = [
            TextEmbedding(text=t, embedding=embeddings[i])
            for i, t in enumerate(texts)
        ]
        
        return results[0] if single_input else results
    
    @torch.no_grad()
    def encode_image(self, image: Union[Image.Image, np.ndarray, str, Path]) -> np.ndarray:
        """
        Encode a full image into embedding
        
        Args:
            image: PIL Image, numpy array, or path
        
        Returns:
            Normalized embedding vector (embed_dim,)
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Preprocess
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        
        # Encode
        image_features = self.model.encode_image(image_input)
        
        # Normalize
        image_features = F.normalize(image_features, dim=-1)
        
        return image_features.cpu().numpy()[0]
    
    @torch.no_grad()
    def encode_regions(
        self,
        image: Union[Image.Image, np.ndarray, str, Path],
        bboxes: List[Tuple[float, float, float, float]],
        object_ids: Optional[List[int]] = None,
        class_names: Optional[List[str]] = None,
        padding: float = 0.0
    ) -> List[ImageEmbedding]:
        """
        Encode cropped regions from an image
        
        Args:
            image: Source image
            bboxes: List of (x1, y1, x2, y2) bounding boxes
            object_ids: Optional IDs for each region
            class_names: Optional class names for each region
            padding: Fraction to expand bbox (0.1 = 10% padding)
        
        Returns:
            List of ImageEmbedding objects
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        img_w, img_h = image.size
        
        # Default IDs
        if object_ids is None:
            object_ids = list(range(len(bboxes)))
        if class_names is None:
            class_names = ["unknown"] * len(bboxes)
        
        # Crop and preprocess each region
        crops = []
        valid_indices = []
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            
            # Apply padding
            if padding > 0:
                w, h = x2 - x1, y2 - y1
                x1 = max(0, x1 - w * padding)
                y1 = max(0, y1 - h * padding)
                x2 = min(img_w, x2 + w * padding)
                y2 = min(img_h, y2 + h * padding)
            
            # Ensure valid crop
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Crop region
            crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
            
            # Preprocess
            crop_tensor = self.preprocess(crop)
            crops.append(crop_tensor)
            valid_indices.append(i)
        
        if not crops:
            return []
        
        # Batch encode
        batch = torch.stack(crops).to(self.device)
        image_features = self.model.encode_image(batch)
        image_features = F.normalize(image_features, dim=-1)
        embeddings = image_features.cpu().numpy()
        
        # Create ImageEmbedding objects
        results = []
        for j, i in enumerate(valid_indices):
            results.append(ImageEmbedding(
                object_id=object_ids[i],
                embedding=embeddings[j],
                bbox=bboxes[i],
                class_name=class_names[i]
            ))
        
        return results
    
    def compute_similarity(
        self,
        text_embedding: TextEmbedding,
        image_embeddings: List[ImageEmbedding]
    ) -> List[SimilarityResult]:
        """
        Compute cosine similarity between text and image embeddings
        
        Args:
            text_embedding: Encoded text query
            image_embeddings: List of encoded image regions
        
        Returns:
            List of SimilarityResult, sorted by similarity (descending)
        """
        if not image_embeddings:
            return []
        
        # Stack image embeddings
        img_matrix = np.stack([e.embedding for e in image_embeddings])  # (N, dim)
        text_vec = text_embedding.embedding  # (dim,)
        
        # Cosine similarity (embeddings are already normalized)
        similarities = img_matrix @ text_vec  # (N,)
        
        # Create results
        results = []
        for i, img_emb in enumerate(image_embeddings):
            results.append(SimilarityResult(
                object_id=img_emb.object_id,
                class_name=img_emb.class_name or "unknown",
                similarity=float(similarities[i]),
                bbox=img_emb.bbox,
                rank=0  # Will be set after sorting
            ))
        
        # Sort by similarity (descending)
        results.sort(key=lambda x: x.similarity, reverse=True)
        
        # Assign ranks
        for i, result in enumerate(results):
            result.rank = i + 1
        
        return results
    
    def ground(
        self,
        query: str,
        image: Union[Image.Image, np.ndarray, str, Path],
        bboxes: List[Tuple[float, float, float, float]],
        object_ids: Optional[List[int]] = None,
        class_names: Optional[List[str]] = None,
        padding: float = 0.1
    ) -> GroundingResult:
        """
        Complete grounding pipeline: find best matching region for query
        
        Args:
            query: Natural language query
            image: Source image
            bboxes: List of candidate bounding boxes
            object_ids: Optional IDs for each bbox
            class_names: Optional class names
            padding: Bbox padding for crops
        
        Returns:
            GroundingResult with ranked matches
        """
        # Get image path if available
        if isinstance(image, (str, Path)):
            image_path = str(image)
        else:
            image_path = "<in_memory>"
        
        # Encode text
        text_emb = self.encode_text(query)
        
        # Encode regions
        image_embs = self.encode_regions(
            image, bboxes, object_ids, class_names, padding
        )
        
        # Compute similarities
        matches = self.compute_similarity(text_emb, image_embs)
        
        return GroundingResult(
            query=query,
            image_path=image_path,
            num_candidates=len(bboxes),
            best_match=matches[0] if matches else None,
            all_matches=matches
        )


# =============================================================================
# Integration with Scene Representation
# =============================================================================

def ground_query_in_scene(
    encoder: CLIPEncoder,
    query: str,
    image: Union[Image.Image, np.ndarray, str, Path],
    scene  # SceneRepresentation from scene.py
) -> GroundingResult:
    """
    Ground a natural language query in a scene representation
    
    Args:
        encoder: CLIPEncoder instance
        query: Natural language query (e.g., "the red car on the left")
        image: Source image
        scene: SceneRepresentation from scene.py
    
    Returns:
        GroundingResult with ranked matches
    """
    # Extract bboxes and metadata from scene
    bboxes = []
    object_ids = []
    class_names = []
    
    for obj in scene.objects:
        bboxes.append((obj.bbox.x1, obj.bbox.y1, obj.bbox.x2, obj.bbox.y2))
        object_ids.append(obj.id)
        class_names.append(obj.class_name)
    
    return encoder.ground(
        query=query,
        image=image,
        bboxes=bboxes,
        object_ids=object_ids,
        class_names=class_names
    )


# =============================================================================
# Demo
# =============================================================================

def demo_clip_matching():
    """Demonstrate CLIP-based semantic matching"""
    print("=" * 60)
    print("CLIP Semantic Matching Demo")
    print("=" * 60)
    
    # Initialize encoder
    encoder = CLIPEncoder(model_name="ViT-B/32")
    
    # Create a simple test image (colored rectangles)
    print("\nCreating synthetic test image...")
    img = Image.new("RGB", (400, 300), color=(200, 200, 200))
    
    # Draw colored regions (simulating objects)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 120, 180], fill=(255, 0, 0))    # Red rectangle (left)
    draw.rectangle([150, 50, 250, 200], fill=(0, 0, 255))   # Blue rectangle (center)
    draw.rectangle([280, 100, 380, 280], fill=(0, 255, 0))  # Green rectangle (right)
    
    # Define bounding boxes
    bboxes = [
        (20, 20, 120, 180),    # Red
        (150, 50, 250, 200),   # Blue
        (280, 100, 380, 280),  # Green
    ]
    class_names = ["red_object", "blue_object", "green_object"]
    
    # Test queries
    queries = [
        "a red rectangle",
        "a blue shape",
        "something green on the right",
        "the object on the left side",
    ]
    
    print("\n" + "-" * 40)
    print("Grounding Queries:")
    print("-" * 40)
    
    for query in queries:
        result = encoder.ground(
            query=query,
            image=img,
            bboxes=bboxes,
            class_names=class_names
        )
        
        print(f"\nQuery: \"{query}\"")
        if result.best_match:
            bm = result.best_match
            print(f"  Best match: {bm.class_name} (similarity: {bm.similarity:.3f})")
            print(f"  Rankings:")
            for m in result.all_matches:
                print(f"    {m.rank}. {m.class_name}: {m.similarity:.3f}")
    
    # Demonstrate text encoding
    print("\n" + "-" * 40)
    print("Text Embedding Comparison:")
    print("-" * 40)
    
    text_pairs = [
        ("a photo of a dog", "a photo of a cat"),
        ("a red car", "a blue car"),
        ("person walking", "person running"),
    ]
    
    for t1, t2 in text_pairs:
        e1 = encoder.encode_text(t1)
        e2 = encoder.encode_text(t2)
        sim = float(e1.embedding @ e2.embedding)
        print(f"  \"{t1}\" vs \"{t2}\": {sim:.3f}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    demo_clip_matching()

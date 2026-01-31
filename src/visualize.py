"""
Visualization Utilities for Visual Grounding

Draw bounding boxes and annotations on images.
"""

from typing import List, Tuple, Optional, Dict, Any
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path


# Color palette for different objects
COLORS = [
    "#FF6B6B",  # Red
    "#4ECDC4",  # Teal
    "#45B7D1",  # Blue
    "#96CEB4",  # Green
    "#FFEAA7",  # Yellow
    "#DDA0DD",  # Plum
    "#98D8C8",  # Mint
    "#F7DC6F",  # Gold
    "#BB8FCE",  # Purple
    "#85C1E9",  # Light Blue
]


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert hex color to RGB tuple"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def get_color(index: int, alpha: int = 255) -> Tuple[int, int, int, int]:
    """Get color from palette with alpha"""
    rgb = hex_to_rgb(COLORS[index % len(COLORS)])
    return (*rgb, alpha)


def draw_box(
    image: Image.Image,
    box: Tuple[float, float, float, float],
    label: Optional[str] = None,
    confidence: Optional[float] = None,
    color: str = "#FF6B6B",
    line_width: int = 3,
    font_size: int = 16
) -> Image.Image:
    """
    Draw a single bounding box on an image
    
    Args:
        image: PIL Image to draw on
        box: (x1, y1, x2, y2) bounding box
        label: Optional label text
        confidence: Optional confidence score
        color: Box color in hex
        line_width: Width of box outline
        font_size: Font size for label
    
    Returns:
        Image with box drawn
    """
    # Create a copy to avoid modifying original
    img = image.copy()
    draw = ImageDraw.Draw(img)
    
    x1, y1, x2, y2 = box
    rgb = hex_to_rgb(color)
    
    # Draw box outline
    draw.rectangle([x1, y1, x2, y2], outline=rgb, width=line_width)
    
    # Draw label if provided
    if label or confidence is not None:
        # Build label text
        text_parts = []
        if label:
            text_parts.append(label)
        if confidence is not None:
            text_parts.append(f"{confidence:.2f}")
        text = " | ".join(text_parts)
        
        # Try to load a font, fall back to default
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
        except:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
            except:
                font = ImageFont.load_default()
        
        # Get text bounding box
        bbox = draw.textbbox((x1, y1), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # Draw background rectangle for text
        padding = 4
        bg_x1 = x1
        bg_y1 = y1 - text_height - padding * 2
        bg_x2 = x1 + text_width + padding * 2
        bg_y2 = y1
        
        # Ensure label is visible (move below box if above image edge)
        if bg_y1 < 0:
            bg_y1 = y2
            bg_y2 = y2 + text_height + padding * 2
        
        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=rgb)
        
        # Draw text
        text_x = bg_x1 + padding
        text_y = bg_y1 + padding
        draw.text((text_x, text_y), text, fill="white", font=font)
    
    return img


def draw_boxes(
    image: Image.Image,
    boxes: List[Tuple[float, float, float, float]],
    labels: Optional[List[str]] = None,
    confidences: Optional[List[float]] = None,
    colors: Optional[List[str]] = None,
    line_width: int = 3
) -> Image.Image:
    """
    Draw multiple bounding boxes on an image
    
    Args:
        image: PIL Image to draw on
        boxes: List of (x1, y1, x2, y2) bounding boxes
        labels: Optional list of labels
        confidences: Optional list of confidence scores
        colors: Optional list of colors (uses palette if not provided)
        line_width: Width of box outlines
    
    Returns:
        Image with boxes drawn
    """
    img = image.copy()
    
    n = len(boxes)
    labels = labels or [None] * n
    confidences = confidences or [None] * n
    colors = colors or [COLORS[i % len(COLORS)] for i in range(n)]
    
    for i, (box, label, conf, color) in enumerate(zip(boxes, labels, confidences, colors)):
        img = draw_box(img, box, label, conf, color, line_width)
    
    return img


def draw_grounding_result(
    image: Image.Image,
    query: str,
    pred_box: Optional[Tuple[float, float, float, float]],
    pred_class: Optional[str] = None,
    confidence: Optional[float] = None,
    gt_box: Optional[Tuple[float, float, float, float]] = None
) -> Image.Image:
    """
    Draw grounding result with prediction and optional ground truth
    
    Args:
        image: PIL Image
        query: The natural language query
        pred_box: Predicted bounding box
        pred_class: Predicted class
        confidence: Prediction confidence
        gt_box: Optional ground truth box for comparison
    
    Returns:
        Annotated image
    """
    img = image.copy()
    
    # Draw ground truth first (if provided) - in green, dashed style simulated
    if gt_box:
        # Draw GT box with different style
        draw = ImageDraw.Draw(img)
        x1, y1, x2, y2 = gt_box
        # Draw as green box
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=2)
        # Add GT label
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        except:
            font = ImageFont.load_default()
        draw.text((x1 + 2, y2 + 2), "GT", fill=(0, 200, 0), font=font)
    
    # Draw prediction
    if pred_box:
        label = pred_class or "prediction"
        img = draw_box(img, pred_box, label, confidence, "#FF6B6B", line_width=4)
    
    return img


def create_result_image(
    image: Image.Image,
    result: Dict[str, Any],
    show_all_detections: bool = False
) -> Image.Image:
    """
    Create visualization from pipeline result
    
    Args:
        image: Original image
        result: Pipeline result dictionary
        show_all_detections: Whether to show all detected objects
    
    Returns:
        Annotated image
    """
    img = image.copy()
    
    # Draw all detections in light gray if requested
    if show_all_detections and "all_detections" in result:
        for det in result["all_detections"]:
            box = det.get("bbox") or det.get("box")
            if box:
                img = draw_box(
                    img, tuple(box), 
                    det.get("class", ""),
                    color="#CCCCCC",
                    line_width=1
                )
    
    # Draw main prediction
    if "best_match" in result and result["best_match"]:
        match = result["best_match"]
        box = match.get("bbox") or match.get("box")
        if box:
            img = draw_box(
                img, 
                tuple(box),
                match.get("class", "object"),
                match.get("score") or match.get("confidence"),
                "#FF6B6B",
                line_width=4
            )
    
    return img

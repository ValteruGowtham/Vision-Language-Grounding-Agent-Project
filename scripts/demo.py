#!/usr/bin/env python3
"""
Interactive Gradio Demo for Vision-Language Grounding

A minimal interface for:
- Uploading an image
- Entering a natural language instruction
- Viewing predicted bounding box with confidence score

Usage:
    python scripts/demo.py
    python scripts/demo.py --share  # Create public link
    python scripts/demo.py --port 7860
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
from typing import Tuple, Optional, Dict, Any
from PIL import Image
import numpy as np

# Check for gradio
try:
    import gradio as gr
except ImportError:
    print("=" * 60)
    print("Gradio not installed. Install with:")
    print("  pip install gradio")
    print("=" * 60)
    sys.exit(1)


# =============================================================================
# Pipeline Wrapper
# =============================================================================

class GroundingDemo:
    """
    Wrapper for grounding pipeline in demo mode
    
    Handles model loading, inference, and visualization
    """
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.pipeline = None
        self.models_loaded = False
        
    def load_models(self):
        """Lazy load models on first use"""
        if self.models_loaded:
            return
        
        try:
            from pipeline import GroundingPipeline, PipelineConfig
            
            config = PipelineConfig(
                device=self.device,
                yolo_model="yolov8n.pt",
                clip_model="ViT-B-32",
                confidence_threshold=0.3,
                spatial_weight=0.4,
                verbose=False
            )
            
            self.pipeline = GroundingPipeline(config)
            self.models_loaded = True
            print("✓ Models loaded successfully")
            
        except Exception as e:
            print(f"Warning: Could not load full pipeline: {e}")
            print("Running in demo mode with simulated predictions")
            self.models_loaded = False
    
    def predict(
        self, 
        image: Image.Image, 
        query: str
    ) -> Tuple[Image.Image, str]:
        """
        Run grounding prediction
        
        Args:
            image: Input PIL Image
            query: Natural language query
        
        Returns:
            Tuple of (annotated_image, result_text)
        """
        if image is None:
            return None, "Please upload an image"
        
        if not query or not query.strip():
            return image, "Please enter an instruction"
        
        # Try full pipeline
        if self.models_loaded and self.pipeline:
            return self._predict_full(image, query)
        else:
            return self._predict_demo(image, query)
    
    def _predict_full(
        self, 
        image: Image.Image, 
        query: str
    ) -> Tuple[Image.Image, str]:
        """Run full pipeline prediction"""
        try:
            from visualize import draw_box, draw_boxes
            
            # Run pipeline
            result = self.pipeline.process(image, query)
            
            # Get result info
            if result.success and result.best_match:
                match = result.best_match
                box = match.get("bbox") or match.get("bounding_box")
                obj_class = match.get("class", "object")
                score = match.get("score", 0.0)
                
                # Draw on image
                annotated = draw_box(
                    image, 
                    tuple(box),
                    obj_class,
                    score,
                    "#FF6B6B",
                    line_width=4
                )
                
                # Build result text
                result_text = self._format_result(query, obj_class, score, box, result)
                
                return annotated, result_text
            else:
                return image, f"No match found for: \"{query}\"\n\nTry a different instruction."
                
        except Exception as e:
            return image, f"Error during inference: {str(e)}"
    
    def _predict_demo(
        self, 
        image: Image.Image, 
        query: str
    ) -> Tuple[Image.Image, str]:
        """
        Demo mode with simulated predictions
        
        Used when models aren't loaded or for quick testing
        """
        from visualize import draw_box
        
        # Simulate a detection based on image size
        w, h = image.size
        
        # Parse query for hints
        query_lower = query.lower()
        
        # Simulate different object locations based on keywords
        if "left" in query_lower:
            x1 = int(w * 0.05)
            x2 = int(w * 0.35)
        elif "right" in query_lower:
            x1 = int(w * 0.65)
            x2 = int(w * 0.95)
        else:
            x1 = int(w * 0.25)
            x2 = int(w * 0.75)
        
        if "top" in query_lower or "above" in query_lower:
            y1 = int(h * 0.05)
            y2 = int(h * 0.40)
        elif "bottom" in query_lower or "below" in query_lower:
            y1 = int(h * 0.55)
            y2 = int(h * 0.95)
        else:
            y1 = int(h * 0.20)
            y2 = int(h * 0.80)
        
        box = (x1, y1, x2, y2)
        
        # Extract likely class from query
        common_objects = [
            "person", "car", "dog", "cat", "chair", "table", 
            "cup", "bottle", "laptop", "phone", "book", "bag"
        ]
        obj_class = "object"
        for obj in common_objects:
            if obj in query_lower:
                obj_class = obj
                break
        
        # Simulated confidence
        import random
        score = round(random.uniform(0.65, 0.92), 3)
        
        # Draw box
        annotated = draw_box(image, box, obj_class, score, "#FF6B6B", line_width=4)
        
        # Result text
        result_text = f"""🔍 Query: "{query}"

📦 Prediction (Demo Mode):
   Class: {obj_class}
   Confidence: {score:.3f}
   Box: ({x1}, {y1}) → ({x2}, {y2})

⚠️ Note: Running in demo mode with simulated predictions.
   Load full models for real inference."""
        
        return annotated, result_text
    
    def _format_result(
        self, 
        query: str, 
        obj_class: str, 
        score: float, 
        box: tuple,
        result: Any
    ) -> str:
        """Format result as readable text"""
        lines = [
            f"🔍 Query: \"{query}\"",
            "",
            f"📦 Best Match:",
            f"   Class: {obj_class}",
            f"   Score: {score:.3f}",
            f"   Box: ({box[0]:.0f}, {box[1]:.0f}) → ({box[2]:.0f}, {box[3]:.0f})",
        ]
        
        # Add timing info if available
        if hasattr(result, 'timing') and result.timing:
            total_time = sum(result.timing.values())
            lines.extend([
                "",
                f"⏱️ Timing:",
                f"   Total: {total_time:.2f}s"
            ])
        
        # Add detection count if available
        if hasattr(result, 'num_detections'):
            lines.extend([
                "",
                f"📊 Stats:",
                f"   Objects detected: {result.num_detections}"
            ])
        
        return "\n".join(lines)


# =============================================================================
# Gradio Interface
# =============================================================================

def create_interface(demo: GroundingDemo, share: bool = False) -> gr.Blocks:
    """Create Gradio interface"""
    
    # Custom CSS for minimal styling
    css = """
    .main-title {
        text-align: center;
        margin-bottom: 20px;
    }
    .result-box {
        font-family: monospace;
        white-space: pre-wrap;
    }
    """
    
    with gr.Blocks(title="Vision-Language Grounding") as interface:
        
        # Header
        gr.Markdown(
            """
            # 🎯 Vision-Language Grounding Demo
            
            Upload an image and enter a natural language instruction to locate objects.
            
            **Examples:**
            - "the red car on the left"
            - "a person near the window"  
            - "the laptop on the desk"
            """
        )
        
        with gr.Row():
            # Left column: inputs
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="📷 Upload Image",
                    type="pil",
                    height=400
                )
                
                query_input = gr.Textbox(
                    label="💬 Instruction",
                    placeholder="e.g., 'the dog on the right'",
                    lines=2
                )
                
                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary")
                    submit_btn = gr.Button("Find Object", variant="primary")
                
                # Example queries
                gr.Examples(
                    examples=[
                        ["the person on the left"],
                        ["a red car"],
                        ["the cup near the laptop"],
                        ["the dog under the table"],
                        ["largest object in the image"],
                    ],
                    inputs=query_input,
                    label="Try these examples:"
                )
            
            # Right column: outputs
            with gr.Column(scale=1):
                output_image = gr.Image(
                    label="🎯 Result",
                    type="pil",
                    height=400
                )
                
                output_text = gr.Textbox(
                    label="📊 Details",
                    lines=10,
                    interactive=False
                )
        
        # Footer
        gr.Markdown(
            """
            ---
            *Vision-Language Grounding Project • Built with YOLOv8 + CLIP + Spatial Reasoning*
            """
        )
        
        # Event handlers
        def predict_wrapper(image, query):
            return demo.predict(image, query)
        
        def clear_all():
            return None, "", None, ""
        
        submit_btn.click(
            fn=predict_wrapper,
            inputs=[input_image, query_input],
            outputs=[output_image, output_text]
        )
        
        # Also trigger on enter in textbox
        query_input.submit(
            fn=predict_wrapper,
            inputs=[input_image, query_input],
            outputs=[output_image, output_text]
        )
        
        clear_btn.click(
            fn=clear_all,
            inputs=[],
            outputs=[input_image, query_input, output_image, output_text]
        )
    
    return interface


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Interactive demo for vision-language grounding"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public shareable link"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run on (default: 7860)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device for inference"
    )
    parser.add_argument(
        "--load-models",
        action="store_true",
        help="Load full models on startup (slower but real inference)"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Vision-Language Grounding Demo")
    print("=" * 60)
    
    # Create demo wrapper
    demo = GroundingDemo(device=args.device)
    
    # Optionally load models
    if args.load_models:
        print("\nLoading models...")
        demo.load_models()
    else:
        print("\nStarting in demo mode (simulated predictions)")
        print("Use --load-models to load real models")
    
    # Create and launch interface
    print(f"\nStarting Gradio interface on port {args.port}...")
    interface = create_interface(demo, share=args.share)
    
    interface.launch(
        server_port=args.port,
        share=args.share,
        show_error=True
    )


if __name__ == "__main__":
    main()

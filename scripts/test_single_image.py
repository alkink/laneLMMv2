#!/usr/bin/env python3
"""
Test trained model on a single image with detailed analysis
"""

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP

def load_and_preprocess_image(image_path):
    """Load and preprocess image for inference"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    original_image = image.copy()

    # Resize to model input size
    h, w = image.shape[:2]
    target_h, target_w = 590, 1640

    if h != target_h or w != target_w:
        image = cv2.resize(image, (target_w, target_h))

    # BGR -> RGB and normalize
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_norm = image_rgb.astype(np.float32) / 255.0

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_norm = (image_norm - mean) / std

    # Convert to tensor
    image_tensor = torch.from_numpy(image_norm).permute(2, 0, 1).float()
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor, original_image, image_rgb

def draw_lanes_on_image(image, lanes, color=(0, 255, 0), thickness=3):
    """Draw lane points on image"""
    result_image = image.copy()

    for i, lane in enumerate(lanes):
        if len(lane) < 2:
            continue

        # Different colors for different lanes
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        lane_color = colors[i % len(colors)]

        # Draw lane points
        points = []
        for point in lane:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                x, y = float(point[0]), float(point[1])
                # Ensure coordinates are within image bounds
                x = max(0, min(x, image.shape[1]))
                y = max(0, min(y, image.shape[0]))
                points.append((int(x), int(y)))

        if len(points) >= 2:
            # Draw lines between consecutive points
            for j in range(len(points) - 1):
                cv2.line(result_image, points[j], points[j + 1], lane_color, thickness)

            # Draw points as circles
            for point in points:
                cv2.circle(result_image, point, 4, lane_color, -1)

    return result_image

def test_model_on_image():
    """Test model on a specific image"""
    print("LaneLM++ Single Image Test")
    print("=" * 40)

    # Model and image paths
    model_path = "simple_best_model.pth"
    image_path = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.jpg"

    if not os.path.exists(model_path):
        print(f"[X] Model not found: {model_path}")
        return False

    if not os.path.exists(image_path):
        print(f"[X] Image not found: {image_path}")
        return False

    try:
        # Load model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        config = Config()
        config.NBINS = 100
        config.MAX_LENGTH = 30
        config.DECODER_LAYERS = 4

        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        model = LaneLMPP(config).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        print(f"[OK] Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

        # Load and preprocess image
        image_tensor, original_image, rgb_image = load_and_preprocess_image(image_path)
        image_tensor = image_tensor.to(device)

        print(f"[OK] Image loaded: {original_image.shape}")

        # Run inference
        with torch.no_grad():
            output = model(
                images=image_tensor,
                target_lanes=None,
                training=False
            )

        print(f"[OK] Inference completed")

        # Analyze output
        print(f"\nOutput keys: {list(output.keys())}")

        # Get generated tokens
        generated_tokens = output.get('generated_tokens', None)
        if generated_tokens is not None:
            print(f"Generated tokens shape: {generated_tokens.shape}")
            print(f"Generated tokens: {generated_tokens}")

            # Convert to numpy for easier reading
            tokens_np = generated_tokens.cpu().numpy()[0]
            print(f"Tokens: {tokens_np}")

        # Get predicted lanes
        pred_lanes = output.get('pred_lanes', [])
        print(f"Raw predicted lanes: {pred_lanes}")

        # Decode using tokenizer
        if generated_tokens is not None:
            decoded_lanes = model.tokenizer.decode_batch(generated_tokens)
            print(f"Decoded lanes: {len(decoded_lanes)} lanes")
            for i, lane in enumerate(decoded_lanes):
                print(f"  Lane {i}: {len(lane)} points")
                if lane:
                    print(f"    Points: {lane[:5]}{'...' if len(lane) > 5 else ''}")

            # Use decoded lanes for visualization
            lanes_to_draw = decoded_lanes
        else:
            lanes_to_draw = pred_lanes

        # Create visualization
        print(f"\nCreating visualization...")

        # Original image
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        fig.suptitle('LaneLM++ Model Test Results', fontsize=16)

        # Original image
        axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        # Image with predictions
        if lanes_to_draw:
            result_image = draw_lanes_on_image(rgb_image, lanes_to_draw)
            axes[1].imshow(result_image)
            axes[1].set_title(f'Predictions ({len(lanes_to_draw)} lanes)')
        else:
            axes[1].imshow(rgb_image)
            axes[1].set_title('No Predictions')
        axes[1].axis('off')

        # Analysis panel
        axes[2].imshow(rgb_image)
        axes[2].set_title('Analysis')
        axes[2].axis('off')

        # Add analysis text
        analysis_text = f"Model Info:\n"
        analysis_text += f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n"
        analysis_text += f"Device: {device}\n"
        analysis_text += f"Input size: {image_tensor.shape}\n\n"
        analysis_text += f"Results:\n"
        analysis_text += f"Generated tokens: {generated_tokens.shape if generated_tokens is not None else 'None'}\n"
        analysis_text += f"Predicted lanes: {len(lanes_to_draw)}\n"
        analysis_text += f"Total points: {sum(len(lane) for lane in lanes_to_draw)}\n\n"

        if generated_tokens is not None:
            analysis_text += f"Token Details:\n"
            special_tokens = {
                model.tokenizer.pad_token: 'PAD',
                model.tokenizer.eos_token: 'EOS',
                model.tokenizer.start_token: 'START',
                model.tokenizer.no_lane_token: 'NO_LANE'
            }

            for i, token in enumerate(tokens_np[:10]):  # Show first 10 tokens
                token_name = special_tokens.get(int(token), f'TOKEN_{int(token)}')
                analysis_text += f"  {i}: {token_name} ({int(token)})\n"

        axes[2].text(0.05, 0.95, analysis_text, transform=axes[2].transAxes,
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.savefig('model_test_result.png', dpi=150, bbox_inches='tight')
        print(f"[OK] Visualization saved: model_test_result.png")

        # Also save individual analysis
        with open('model_test_analysis.txt', 'w') as f:
            f.write("LaneLM++ Model Test Analysis\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Timestamp: {torch.cuda.get_device_properties(0) if device.type == 'cuda' else 'CPU'}\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Image: {image_path}\n\n")
            f.write(f"Model Configuration:\n")
            f.write(f"  NBINS: {config.NBINS}\n")
            f.write(f"  MAX_LENGTH: {config.MAX_LENGTH}\n")
            f.write(f"  DECODER_LAYERS: {config.DECODER_LAYERS}\n")
            f.write(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}\n\n")
            f.write(f"Inference Results:\n")
            f.write(f"  Generated tokens shape: {generated_tokens.shape if generated_tokens is not None else 'None'}\n")
            f.write(f"  Predicted lanes: {len(lanes_to_draw)}\n")
            f.write(f"  Total points detected: {sum(len(lane) for lane in lanes_to_draw)}\n\n")

            if generated_tokens is not None:
                f.write("Generated Tokens:\n")
                tokens_np = generated_tokens.cpu().numpy()[0]
                special_tokens = {
                    model.tokenizer.pad_token: 'PAD',
                    model.tokenizer.eos_token: 'EOS',
                    model.tokenizer.start_token: 'START',
                    model.tokenizer.no_lane_token: 'NO_LANE'
                }

                for i, token in enumerate(tokens_np):
                    token_name = special_tokens.get(int(token), f'TOKEN_{int(token)}')
                    f.write(f"  Position {i}: {token_name} (value: {int(token)})\n")

            if lanes_to_draw:
                f.write("\nPredicted Lanes:\n")
                for i, lane in enumerate(lanes_to_draw):
                    f.write(f"  Lane {i}: {len(lane)} points\n")
                    for j, point in enumerate(lane[:5]):  # Show first 5 points
                        f.write(f"    Point {j}: ({point[0]:.2f}, {point[1]:.2f})\n")
                    if len(lane) > 5:
                        f.write(f"    ... and {len(lane) - 5} more points\n")
            else:
                f.write("No lanes predicted.\n")

        print(f"[OK] Analysis saved: model_test_analysis.txt")

        print(f"\n{'='*50}")
        print("TEST COMPLETED SUCCESSFULLY!")
        print(f"{'='*50}")
        print(f"Results saved:")
        print(f"  - model_test_result.png (visualization)")
        print(f"  - model_test_analysis.txt (detailed analysis)")

        return True

    except Exception as e:
        print(f"[X] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model_on_image()
    exit(0 if success else 1)
"""
LaneLM++ Demo Script

Interactive demo script for LaneLM++ model.
Supports image, video, and real-time camera input with interactive prompting.
"""

import os
import sys
import argparse
import torch
import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict
import time
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import LaneLMPP
from configs.config import Config
from utils.visualization import (
    draw_lanes_on_image,
    create_prompt_visualization,
    create_interactive_window
)

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='LaneLM++ Demo')

    # Model settings
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='CULane',
                       choices=['CULane', 'TuSimple', 'LLAMAS'],
                       help='Dataset used for training')

    # Input settings
    parser.add_argument('--input_type', type=str, default='image',
                       choices=['image', 'video', 'camera'],
                       help='Input type')
    parser.add_argument('--input_path', type=str, default=None,
                       help='Path to input image/video')
    parser.add_argument('--camera_id', type=int, default=0,
                       help='Camera ID for real-time input')

    # Output settings
    parser.add_argument('--output_dir', type=str, default='./demo_output',
                       help='Output directory')
    parser.add_argument('--save_output', action='store_true',
                       help='Save output images/video')
    parser.add_argument('--display_fps', type=float, default=30.0,
                       help='Display FPS for video/camera')

    # Demo settings
    parser.add_argument('--interactive_mode', action='store_true',
                       help='Enable interactive prompting mode')
    parser.add_argument('--auto_prompts', action='store_true',
                       help='Automatically generate prompts')
    parser.add_argument('--prompt_type', type=str, default='4kp',
                       choices=['0kp', '2kp', '4kp'],
                       help='Type of prompts to use')

    # Display settings
    parser.add_argument('--window_size', type=str, default='1280x720',
                       help='Display window size (WxH)')
    parser.add_argument('--show_confidence', action='store_true',
                       help='Show prediction confidence')
    parser.add_argument('--show_processing_time', action='store_true',
                       help='Show processing time')

    # Hardware settings
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use')

    return parser.parse_args()

class LaneLMPPDemo:
    """LaneLM++ Demo Application"""
    def __init__(self, config: Config, args):
        self.config = config
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')

        # Setup output directory
        if args.save_output:
            os.makedirs(args.output_dir, exist_ok=True)

        # Load model
        self.model = self._load_model()
        self.model.eval()

        # Parse window size
        self.window_width, self.window_height = map(int, args.window_size.split('x'))

        # Interactive state
        self.interactive_points = []
        self.current_image = None
        self.running = True

        # Performance tracking
        self.frame_times = []

    def _load_model(self) -> LaneLMPP:
        """Load model from checkpoint"""
        checkpoint = torch.load(self.args.checkpoint, map_location='cpu')

        # Load config from checkpoint if available
        if 'config' in checkpoint:
            saved_config = checkpoint['config']
            for key, value in saved_config.items():
                setattr(self.config, key, value)

        # Initialize model
        model = LaneLMPP(self.config).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        return model

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for model input"""
        # Resize to model input size
        dataset_config = self.config.get_dataset_config(self.args.dataset)
        target_size = (dataset_config['img_width'], dataset_config['img_height'])

        if image.shape[1] != target_size[0] or image.shape[0] != target_size[1]:
            image = cv2.resize(image, target_size)

        # Convert to RGB and normalize
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0

        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        image = image.to(self.device)

        return image

    def postprocess_lanes(self, pred_lanes: List[List[Tuple[float, float]]],
                         image_shape: Tuple[int, int]) -> List[List[Tuple[float, float]]]:
        """Postprocess predicted lanes to original image coordinates"""
        dataset_config = self.config.get_dataset_config(self.args.dataset)
        model_width, model_height = dataset_config['img_width'], dataset_config['img_height']
        img_width, img_height = image_shape[1], image_shape[0]

        processed_lanes = []
        for lane in pred_lanes:
            processed_lane = []
            for x, y in lane:
                # Scale coordinates back to original image size
                x_scaled = x * img_width / model_width
                y_scaled = y * img_height / model_height
                processed_lane.append((x_scaled, y_scaled))
            processed_lanes.append(processed_lane)

        return processed_lanes

    def generate_prompts(self, image: np.ndarray) -> List[List[Tuple[float, float]]]]:
        """Generate prompts for the given image"""
        if self.args.interactive_mode:
            # Use interactive points
            if len(self.interactive_points) >= 2:
                return [self.interactive_points]
            else:
                return []
        elif self.args.auto_prompts:
            # Generate automatic prompts (e.g., using simple heuristics)
            return self._generate_auto_prompts(image)
        else:
            # Use fixed prompt type
            return []

    def _generate_auto_prompts(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Generate automatic prompts using simple heuristics"""
        height, width = image.shape[:2]

        if self.args.prompt_type == '2kp':
            # Bottom-left and bottom-right points
            keypoints = [
                (width * 0.3, height * 0.9),
                (width * 0.7, height * 0.9)
            ]
        elif self.args.prompt_type == '4kp':
            # Four points along the road
            keypoints = [
                (width * 0.2, height * 0.8),
                (width * 0.35, height * 0.6),
                (width * 0.65, height * 0.6),
                (width * 0.8, height * 0.8)
            ]
        else:
            keypoints = []

        return [keypoints]

    def process_image(self, image: np.ndarray) -> Tuple[np.ndarray, List[List[Tuple[float, float]]]]:
        """Process a single image"""
        start_time = time.time()

        # Preprocess
        input_tensor = self.preprocess_image(image)

        # Generate prompts
        keypoints_list = self.generate_prompts(image)

        # Run inference
        with torch.no_grad():
            if keypoints_list and keypoints_list[0]:
                # Use prompts
                output = self.model.prompt_generation(
                    images=input_tensor,
                    keypoints=keypoints_list
                )
            else:
                # Standard inference
                output = self.model(
                    images=input_tensor,
                    target_lanes=None,
                    training=False
                )

        # Postprocess
        pred_lanes = self.postprocess_lanes(output['pred_lanes'], image.shape)

        # Track processing time
        processing_time = time.time() - start_time
        self.frame_times.append(processing_time)

        return pred_lanes, processing_time

    def mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for interactive mode"""
        if self.args.interactive_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.interactive_points.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN:
                self.interactive_points.clear()

    def run_image_demo(self):
        """Run demo on a single image"""
        if not self.args.input_path:
            print("Error: --input_path required for image demo")
            return

        # Load image
        image = cv2.imread(self.args.input_path)
        if image is None:
            print(f"Error: Cannot load image from {self.args.input_path}")
            return

        self.current_image = image.copy()

        # Process image
        pred_lanes, processing_time = self.process_image(image)

        # Create visualization
        vis_image = draw_lanes_on_image(
            image,
            pred_lanes,
            confidence=0.8,  # Placeholder confidence
            show_confidence=self.args.show_confidence
        )

        # Add prompts to visualization
        keypoints_list = self.generate_prompts(image)
        if keypoints_list and keypoints_list[0]:
            vis_image = create_prompt_visualization(vis_image, keypoints_list[0])

        # Add processing time
        if self.args.show_processing_time:
            cv2.putText(vis_image, f"Time: {processing_time*1000:.1f}ms",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Resize for display
        vis_image = cv2.resize(vis_image, (self.window_width, self.window_height))

        # Display
        cv2.imshow("LaneLM++ Demo", vis_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Save output
        if self.args.save_output:
            output_path = os.path.join(self.args.output_dir, "demo_result.jpg")
            cv2.imwrite(output_path, vis_image)
            print(f"Result saved to {output_path}")

    def run_video_demo(self):
        """Run demo on video"""
        if self.args.input_type == 'video':
            if not self.args.input_path:
                print("Error: --input_path required for video demo")
                return

            cap = cv2.VideoCapture(self.args.input_path)
        else:  # camera
            cap = cv2.VideoCapture(self.args.camera_id)

        if not cap.isOpened():
            print("Error: Cannot open video source")
            return

        # Setup video writer if saving output
        video_writer = None
        if self.args.save_output:
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            output_path = os.path.join(self.args.output_dir, "demo_result.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

        # Setup interactive window
        if self.args.interactive_mode:
            cv2.namedWindow("LaneLM++ Demo")
            cv2.setMouseCallback("LaneLM++ Demo", self.mouse_callback)

        frame_count = 0
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            self.current_image = frame.copy()

            # Process frame
            pred_lanes, processing_time = self.process_image(frame)

            # Create visualization
            vis_frame = draw_lanes_on_image(
                frame,
                pred_lanes,
                confidence=0.8,
                show_confidence=self.args.show_confidence
            )

            # Add interactive points
            if self.args.interactive_mode and self.interactive_points:
                for x, y in self.interactive_points:
                    cv2.circle(vis_frame, (x, y), 5, (0, 255, 0), -1)

            # Add processing time and FPS
            if self.args.show_processing_time:
                fps = 1.0 / processing_time if processing_time > 0 else 0
                cv2.putText(vis_frame, f"FPS: {fps:.1f} | Time: {processing_time*1000:.1f}ms",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Resize for display
            display_frame = cv2.resize(vis_frame, (self.window_width, self.window_height))

            # Display
            cv2.imshow("LaneLM++ Demo", display_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
            elif key == ord('c'):
                self.interactive_points.clear()
            elif key == ord('s') and self.args.save_output:
                cv2.imwrite(os.path.join(self.args.output_dir, f"frame_{frame_count:04d}.jpg"), vis_frame)

            # Save frame
            if video_writer:
                video_writer.write(vis_frame)

            frame_count += 1

        # Cleanup
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()

        print(f"Processed {frame_count} frames")
        if self.frame_times:
            avg_fps = 1.0 / np.mean(self.frame_times)
            print(f"Average FPS: {avg_fps:.1f}")

    def run(self):
        """Run the demo"""
        print("LaneLM++ Demo")
        print("=" * 50)

        if self.args.input_type == 'image':
            self.run_image_demo()
        else:
            self.run_video_demo()

def main():
    """Main demo function"""
    args = parse_args()

    # Initialize config
    config = Config()

    # Create and run demo
    demo = LaneLMPPDemo(config, args)
    demo.run()

if __name__ == '__main__':
    main()
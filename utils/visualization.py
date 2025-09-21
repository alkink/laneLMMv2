"""
Visualization Utilities

Provides functions for visualizing lane detection results, prompts,
and training progress.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Tuple, Optional, Dict
import torch
from PIL import Image, ImageDraw, ImageFont
import os

# Color palette for lanes
LANE_COLORS = [
    (255, 0, 0),    # Red
    (0, 255, 0),    # Green
    (0, 0, 255),    # Blue
    (255, 255, 0),  # Yellow
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Cyan
]

def draw_lanes_on_image(image: np.ndarray,
                       pred_lanes: List[List[Tuple[float, float]]],
                       gt_lanes: Optional[List[List[Tuple[float, float]]]] = None,
                       confidence: Optional[float] = None,
                       show_confidence: bool = False,
                       thickness: int = 3,
                       alpha: float = 0.7) -> np.ndarray:
    """
    Draw predicted and ground truth lanes on image

    Args:
        image: Input image (BGR or RGB)
        pred_lanes: Predicted lanes [(x,y), ...] per lane
        gt_lanes: Ground truth lanes [(x,y), ...] per lane (optional)
        confidence: Confidence scores for predictions
        show_confidence: Whether to show confidence scores
        thickness: Line thickness
        alpha: Transparency overlay

    Returns:
        Image with lanes drawn
    """
    # Convert to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        if image.dtype == np.uint8:
            vis_image = image.copy()
        else:
            vis_image = (image * 255).astype(np.uint8)
    else:
        vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Get image dimensions
    if vis_image.shape[2] == 3:
        height, width = vis_image.shape[:2]
    else:
        height, width = vis_image.shape

    # Create overlay
    overlay = vis_image.copy()

    # Draw ground truth lanes (dashed lines)
    if gt_lanes is not None:
        for i, lane in enumerate(gt_lanes):
            if len(lane) < 2:
                continue

            color = LANE_COLORS[i % len(LANE_COLORS)]
            points = np.array([(int(x * width), int(y * height)) for x, y in lane], dtype=np.int32)

            # Draw dashed line
            for j in range(len(points) - 1):
                if j % 2 == 0:  # Draw every other segment
                    cv2.line(overlay, tuple(points[j]), tuple(points[j + 1]), color, thickness)

    # Draw predicted lanes (solid lines)
    for i, lane in enumerate(pred_lanes):
        if len(lane) < 2:
            continue

        color = LANE_COLORS[i % len(LANE_COLORS)]
        points = np.array([(int(x * width), int(y * height)) for x, y in lane], dtype=np.int32)

        # Draw solid line
        if len(points) >= 2:
            cv2.polylines(overlay, [points], False, color, thickness)

        # Draw confidence score if available
        if confidence is not None and show_confidence:
            if len(points) > 0:
                text = f"{confidence:.2f}"
                cv2.putText(overlay, text, tuple(points[len(points)//2]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Blend overlay with original image
    cv2.addWeighted(overlay, alpha, vis_image, 1 - alpha, 0, vis_image)

    return vis_image

def create_prompt_visualization(image: np.ndarray,
                              prompt_points: List[Tuple[float, float]],
                              prompt_type: str = "keypoints") -> np.ndarray:
    """
    Create visualization with prompt points overlaid

    Args:
        image: Input image
        prompt_points: List of prompt points [(x,y), ...]
        prompt_type: Type of prompts

    Returns:
        Image with prompts visualized
    """
    vis_image = image.copy()

    if len(prompt_points) == 0:
        return vis_image

    height, width = vis_image.shape[:2]

    # Draw prompt points
    for i, (x, y) in enumerate(prompt_points):
        # Convert normalized coordinates to pixel coordinates
        px = int(x * width)
        py = int(y * height)

        # Draw point
        cv2.circle(vis_image, (px, py), 8, (0, 255, 0), -1)
        cv2.circle(vis_image, (px, py), 10, (0, 255, 0), 2)

        # Draw point number
        cv2.putText(vis_image, str(i + 1), (px + 15, py - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Draw prompt type label
    cv2.putText(vis_image, f"Prompts: {prompt_type}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return vis_image

def create_interactive_window(window_name: str = "Lane Detection"):
    """Create interactive window for mouse callbacks"""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    return window_name

def draw_training_curves(metrics_history: Dict[str, List[float]],
                        save_path: Optional[str] = None,
                        figsize: Tuple[int, int] = (12, 8)):
    """
    Draw training curves for different metrics

    Args:
        metrics_history: Dictionary of metric names to value lists
        save_path: Path to save the plot
        figsize: Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    # Common metrics to plot
    common_metrics = ['loss', 'f1', 'precision', 'recall']

    for i, metric in enumerate(common_metrics[:4]):
        if metric in metrics_history:
            ax = axes[i]
            values = metrics_history[metric]
            epochs = range(1, len(values) + 1)

            ax.plot(epochs, values, 'b-', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.capitalize())
            ax.set_title(f'Training {metric.capitalize()}')
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def create_attention_visualization(attention_weights: torch.Tensor,
                                 image: np.ndarray,
                                 save_path: Optional[str] = None) -> np.ndarray:
    """
    Visualize attention weights overlaid on image

    Args:
        attention_weights: Attention weights tensor
        image: Input image
        save_path: Path to save visualization

    Returns:
        Attention visualization
    """
    if attention_weights.dim() == 3:
        attention_weights = attention_weights.mean(0)  # Average over heads

    attention_map = attention_weights.cpu().numpy()

    # Resize attention map to image size
    if len(image.shape) == 3:
        height, width = image.shape[:2]
    else:
        height, width = image.shape

    attention_resized = cv2.resize(attention_map, (width, height))

    # Normalize attention weights
    attention_resized = (attention_resized - attention_resized.min()) / \
                       (attention_resized.max() - attention_resized.min() + 1e-8)

    # Create heatmap
    heatmap = plt.cm.jet(attention_resized)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)

    # Blend with original image
    if len(image.shape) == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image_rgb = image.copy()

    alpha = 0.6
    blended = cv2.addWeighted(image_rgb, 1 - alpha, heatmap, alpha, 0)

    if save_path:
        cv2.imwrite(save_path, blended)

    return blended

def create_comparison_grid(images: List[np.ndarray],
                          titles: List[str],
                          save_path: Optional[str] = None,
                          rows: int = 2,
                          cols: int = 3) -> np.ndarray:
    """
    Create a grid comparison of multiple images

    Args:
        images: List of images to compare
        titles: Titles for each image
        save_path: Path to save the grid
        rows: Number of rows in grid
        cols: Number of columns in grid

    Returns:
        Grid image
    """
    assert len(images) <= rows * cols, "Too many images for the grid"

    # Get maximum dimensions
    max_height = max(img.shape[0] for img in images)
    max_width = max(img.shape[1] for img in images)

    # Create grid
    grid = np.zeros((rows * max_height, cols * max_width, 3), dtype=np.uint8)
    grid.fill(255)  # White background

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2
    text_color = (0, 0, 0)

    for i, (image, title) in enumerate(zip(images, titles)):
        row = i // cols
        col = i % cols

        # Resize image to fit grid cell
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        y_start = row * max_height
        y_end = y_start + image.shape[0]
        x_start = col * max_width
        x_end = x_start + image.shape[1]

        grid[y_start:y_end, x_start:x_end] = image

        # Add title
        text_size = cv2.getTextSize(title, font, font_scale, font_thickness)[0]
        text_x = x_start + (max_width - text_size[0]) // 2
        text_y = y_start + 30

        cv2.putText(grid, title, (text_x, text_y), font, font_scale, text_color, font_thickness)

    if save_path:
        cv2.imwrite(save_path, grid)

    return grid

def create_metric_plot(metrics: Dict[str, float],
                      title: str = "Lane Detection Metrics",
                      save_path: Optional[str] = None) -> np.ndarray:
    """
    Create a bar plot of evaluation metrics

    Args:
        metrics: Dictionary of metric names to values
        title: Plot title
        save_path: Path to save the plot

    Returns:
        Plot image as numpy array
    """
    # Filter numeric metrics
    metric_items = [(k, v) for k, v in metrics.items() if isinstance(v, (int, float))]
    if not metric_items:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    names, values = zip(*metric_items)

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names, values)

    # Color bars
    colors = plt.cm.Set3(np.linspace(0, 1, len(bars)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.001,
                f'{value:.3f}', ha='center', va='bottom')

    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_ylim(0, 1.1)
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Convert to numpy array
    fig.canvas.draw()
    plot_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    plot_image = plot_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close()

    if save_path:
        cv2.imwrite(save_path, plot_image)

    return plot_image

def save_visualization_results(results: Dict,
                             output_dir: str,
                             prefix: str = "viz"):
    """
    Save multiple visualization results

    Args:
        results: Dictionary containing different visualizations
        output_dir: Directory to save results
        prefix: Filename prefix
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save lane detection results
    if 'lane_image' in results:
        cv2.imwrite(os.path.join(output_dir, f"{prefix}_lanes.png"), results['lane_image'])

    # Save attention maps
    if 'attention_map' in results:
        cv2.imwrite(os.path.join(output_dir, f"{prefix}_attention.png"), results['attention_map'])

    # Save comparison grid
    if 'comparison_grid' in results:
        cv2.imwrite(os.path.join(output_dir, f"{prefix}_comparison.png"), results['comparison_grid'])

    # Save metrics plot
    if 'metrics' in results:
        metrics_image = create_metric_plot(results['metrics'])
        cv2.imwrite(os.path.join(output_dir, f"{prefix}_metrics.png"), metrics_image)
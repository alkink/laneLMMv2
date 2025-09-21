"""
Logging Utilities

Provides logging setup and utilities for training and evaluation.
"""

import os
import logging
import sys
from typing import Optional
from datetime import datetime
import json

def setup_logger(name: str,
                log_dir: Optional[str] = None,
                level: int = logging.INFO) -> logging.Logger:
    """
    Setup logger with both file and console handlers

    Args:
        name: Logger name
        log_dir: Directory to save log files
        level: Logging level

    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Clear existing handlers
    logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

class TrainingLogger:
    """Enhanced logger for training with metric tracking"""

    def __init__(self, log_dir: str, experiment_name: Optional[str] = None):
        """
        Args:
            log_dir: Directory to save logs
            experiment_name: Name of the experiment
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Create experiment directory
        self.exp_dir = os.path.join(log_dir, self.experiment_name)
        os.makedirs(self.exp_dir, exist_ok=True)

        # Setup logger
        self.logger = setup_logger('training', self.exp_dir)

        # Metric history
        self.metrics_history = []
        self.best_metrics = {}

        # Configuration logging
        self.config_file = os.path.join(self.exp_dir, 'config.json')
        self.metrics_file = os.path.join(self.exp_dir, 'metrics.json')

    def log_config(self, config: dict):
        """Log experiment configuration"""
        with open(self.config_file, 'w') as f:
            json.dump(config, f, indent=2)
        self.logger.info(f"Configuration saved to {self.config_file}")

    def log_metrics(self, metrics: dict, epoch: int, step: Optional[int] = None):
        """Log training metrics"""
        log_entry = {
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        }

        if step is not None:
            log_entry['step'] = step

        self.metrics_history.append(log_entry)

        # Log to console
        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        step_str = f"Step {step} | " if step is not None else ""
        self.logger.info(f"Epoch {epoch} | {step_str}{metrics_str}")

        # Save to file
        self._save_metrics()

    def log_best_metrics(self, metrics: dict, metric_name: str):
        """Log best metrics"""
        if metric_name not in self.best_metrics or metrics[metric_name] > self.best_metrics[metric_name]:
            self.best_metrics[metric_name] = metrics[metric_name]
            self.logger.info(f"New best {metric_name}: {metrics[metric_name]:.4f}")

    def _save_metrics(self):
        """Save metrics history to file"""
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)

    def get_metrics_summary(self) -> dict:
        """Get summary of all metrics"""
        if not self.metrics_history:
            return {}

        # Extract all metric names
        all_metrics = set()
        for entry in self.metrics_history:
            all_metrics.update(entry['metrics'].keys())

        # Compute statistics for each metric
        summary = {}
        for metric_name in all_metrics:
            values = [entry['metrics'][metric_name] for entry in self.metrics_history
                      if metric_name in entry['metrics']]

            if values:
                summary[metric_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'final': float(values[-1])
                }

        return summary

    def log_system_info(self):
        """Log system information"""
        import torch
        import platform

        system_info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'pytorch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
            'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }

        if torch.cuda.is_available():
            gpu_info = []
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                gpu_info.append(f"GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
            system_info['gpus'] = gpu_info

        self.logger.info("System Information:")
        for key, value in system_info.items():
            if isinstance(value, list):
                for item in value:
                    self.logger.info(f"  {item}")
            else:
                self.logger.info(f"  {key}: {value}")

class ProgressLogger:
    """Simple progress logger for iterations"""

    def __init__(self, total: int, logger: logging.Logger, desc: str = "Progress"):
        """
        Args:
            total: Total number of iterations
            logger: Logger instance
            desc: Description for progress bar
        """
        self.total = total
        self.logger = logger
        self.desc = desc
        self.current = 0
        self.last_log = 0

    def update(self, n: int = 1, metrics: Optional[dict] = None):
        """Update progress"""
        self.current += n

        # Log every 10% or at the end
        log_interval = max(1, self.total // 10)
        if self.current - self.last_log >= log_interval or self.current >= self.total:
            progress = self.current / self.total * 100
            metrics_str = ""
            if metrics:
                metrics_str = " | " + " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])

            self.logger.info(f"{self.desc}: {self.current}/{self.total} ({progress:.1f}%){metrics_str}")
            self.last_log = self.current
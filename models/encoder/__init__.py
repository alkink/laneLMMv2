"""
Visual Encoder Module

Implements DLA34 + FPN backbone with optional adapter support.
Based on CLRerNet's attention-enhanced FPN design.
"""

from .dla_fpn_encoder import DLAFPNEncoder

__all__ = ["DLAFPNEncoder"]
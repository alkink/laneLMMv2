"""
Language Decoder Module

Implements OPT-based autoregressive decoder with cross-attention for lane detection.
Supports KV-cache and level-cache for efficient inference.
"""

from .opt_decoder import OPTDecoder

__all__ = ["OPTDecoder"]
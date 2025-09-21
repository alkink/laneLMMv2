"""
OPT-based Language Decoder for Lane Detection

Implements an OPT-style transformer decoder with cross-attention to visual features.
Supports prompt-based lane completion and efficient inference with caching.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict
import math

class RotaryPositionalEmbedding(nn.Module):
    """Rotary positional embedding for better sequence modeling"""
    def __init__(self, dim, max_seq_len=100):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len

    def forward(self, seq_len: int, device: torch.device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb

class CrossAttention(nn.Module):
    """Cross-attention layer for visual-linguistic interaction"""
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self,
                query: torch.Tensor,
                key_value: torch.Tensor,
                key_value_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            query: Query tensor (B, T_q, C)
            key_value: Key-value tensor (B, T_kv, C)
            key_value_mask: Mask for key-value tensor (B, T_kv)

        Returns:
            Output tensor (B, T_q, C)
        """
        batch_size, query_len, _ = query.shape
        kv_len = key_value.shape[1]

        # Project queries, keys, values
        q = self.q_proj(query)
        k = self.k_proj(key_value)
        v = self.v_proj(key_value)

        # Reshape for multi-head attention
        q = q.view(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply key-value mask if provided
        if key_value_mask is not None:
            scores = scores.masked_fill(
                key_value_mask.unsqueeze(1).unsqueeze(2) == 0,
                float('-inf')
            )

        # Compute attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, query_len, self.dim)

        return self.out_proj(output)

class OPTDecoderLayer(nn.Module):
    """Single OPT decoder layer with optional cross-attention"""
    def __init__(self,
                 dim: int,
                 num_heads: int = 8,
                 ffn_dim: int = 2048,
                 dropout: float = 0.1,
                 has_cross_attention: bool = False):
        super().__init__()
        self.dim = dim
        self.has_cross_attention = has_cross_attention

        # Self-attention
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)

        # Cross-attention (optional)
        if has_cross_attention:
            self.cross_attn = CrossAttention(dim, num_heads, dropout)
            self.cross_attn_layer_norm = nn.LayerNorm(dim)
            self.dropout2 = nn.Dropout(dropout)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout)
        )
        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self,
                x: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                visual_features: Optional[torch.Tensor] = None,
                visual_mask: Optional[torch.Tensor] = None,
                cache: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: Input tensor (B, T, C)
            attention_mask: Self-attention mask (B, T, T)
            visual_features: Visual features for cross-attention (B, N, C)
            visual_mask: Visual features mask (B, N)
            cache: Cache dictionary for efficient inference

        Returns:
            output: Output tensor (B, T, C)
            new_cache: Updated cache dictionary
        """
        # Self-attention
        residual = x
        x = self.self_attn_layer_norm(x)

        if cache is not None and 'self_key' in cache:
            # Use cached keys and values
            key, value = cache['self_key'], cache['self_value']
            # Append new token
            key = torch.cat([key, x], dim=1)
            value = torch.cat([value, x], dim=1)
            attn_output, _ = self.self_attn(x[:, -1:], key, value,
                                          attn_mask=attention_mask)
            attn_output = torch.cat([cache['self_output'], attn_output], dim=1)
        else:
            # Standard self-attention
            attn_output, _ = self.self_attn(x, x, x, attn_mask=None)
            key, value = x, x
            attn_output = attn_output

        x = residual + self.dropout1(attn_output)

        # Cross-attention (if enabled)
        if self.has_cross_attention and visual_features is not None:
            residual = x
            x = self.cross_attn_layer_norm(x)
            cross_output = self.cross_attn(x, visual_features, visual_mask)
            x = residual + self.dropout2(cross_output)

        # Feed-forward network
        residual = x
        x = self.final_layer_norm(x)
        ffn_output = self.ffn(x)
        x = residual + ffn_output

        # Update cache
        new_cache = {}
        if cache is not None:
            new_cache['self_key'] = key
            new_cache['self_value'] = value
            new_cache['self_output'] = attn_output if cache is None else attn_output

        return x, new_cache

class OPTDecoder(nn.Module):
    """OPT-style language decoder for lane detection"""
    def __init__(self,
                 vocab_size: int,
                 embed_dim: int = 256,
                 num_layers: int = 6,
                 num_heads: int = 8,
                 ffn_dim: int = 2048,
                 dropout: float = 0.1,
                 max_seq_len: int = 100,
                 cross_attention_layers: Optional[List[int]] = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        # Token and positional embeddings
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = RotaryPositionalEmbedding(embed_dim, max_seq_len)
        self.dropout = nn.Dropout(dropout)

        # Decoder layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            has_cross_attn = (cross_attention_layers is not None and i in cross_attention_layers)
            self.layers.append(
                OPTDecoderLayer(embed_dim, num_heads, ffn_dim, dropout, has_cross_attn)
            )

        # Output projection
        self.output_projection = nn.Linear(embed_dim, vocab_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        # Initialize token embeddings
        nn.init.normal_(self.token_embedding.weight, mean=0, std=self.embed_dim ** -0.5)

        # Initialize output projection
        nn.init.normal_(self.output_projection.weight, mean=0, std=self.embed_dim ** -0.5)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                visual_features: Optional[torch.Tensor] = None,
                visual_mask: Optional[torch.Tensor] = None,
                cache: Optional[List[Dict]] = None) -> Tuple[torch.Tensor, List[Dict]]:
        """
        Args:
            input_ids: Input token IDs (B, T)
            attention_mask: Attention mask (B, T)
            visual_features: Visual features for cross-attention (B, N, C)
            visual_mask: Visual features mask (B, N)
            cache: Cache for efficient inference

        Returns:
            logits: Output logits (B, T, vocab_size)
            new_cache: Updated cache
        """
        batch_size, seq_len = input_ids.shape

        # Token and positional embeddings
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.pos_embedding(seq_len, input_ids.device)
        x = token_emb + pos_emb.unsqueeze(0).expand(batch_size, -1, -1)
        x = self.dropout(x)

        # Process through decoder layers
        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache and i < len(cache) else None
            x, layer_cache = layer(
                x, attention_mask, visual_features, visual_mask, layer_cache
            )
            new_cache.append(layer_cache)

        # Output projection
        logits = self.output_projection(x)

        return logits, new_cache

    def generate(self,
                 start_token: int,
                 max_length: int,
                 visual_features: Optional[torch.Tensor] = None,
                 visual_mask: Optional[torch.Tensor] = None,
                 temperature: float = 1.0,
                 top_k: Optional[int] = None,
                 eos_token: Optional[int] = None,
                 cache: Optional[List[Dict]] = None) -> Tuple[torch.Tensor, List[Dict]]:
        """
        Generate tokens autoregressively

        Args:
            start_token: Starting token ID
            max_length: Maximum generation length
            visual_features: Visual features for cross-attention
            visual_mask: Visual features mask
            temperature: Sampling temperature
            top_k: Top-k sampling
            eos_token: End-of-sequence token
            cache: Initial cache

        Returns:
            generated_tokens: Generated token sequence (B, T)
            final_cache: Final cache state
        """
        batch_size = visual_features.shape[0] if visual_features is not None else 1
        device = visual_features.device if visual_features is not None else torch.device('cpu')

        # Initialize with start token
        generated_tokens = torch.full((batch_size, 1), start_token, device=device)
        cache = cache or [{} for _ in range(self.num_layers)]

        for _ in range(max_length - 1):
            # Generate next token
            logits, cache = self.forward(
                generated_tokens,
                visual_features=visual_features,
                visual_mask=visual_mask,
                cache=cache
            )

            # Get last token logits
            next_token_logits = logits[:, -1, :] / temperature

            # Apply top-k sampling
            if top_k is not None:
                values, indices = torch.topk(next_token_logits, top_k)
                next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                next_token_logits.scatter_(2, indices, values)

            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to generated sequence
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)

            # Check for EOS token
            if eos_token is not None and torch.all(next_token == eos_token):
                break

        return generated_tokens, cache
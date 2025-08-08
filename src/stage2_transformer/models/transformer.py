"""
Transformer model components for patient-level melanoma diagnosis.
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer sequences."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        return x + self.pe[:x.size(0), :]


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(self, input_dim: int, num_heads: int, dropout: float = 0.0):
        super(MultiHeadSelfAttention, self).__init__()
        
        assert input_dim % num_heads == 0
        
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        
        self.qkv_proj = nn.Linear(input_dim, 3 * input_dim)
        self.o_proj = nn.Linear(input_dim, input_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of multi-head self-attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            mask: Optional attention mask of shape (batch_size, seq_len)
            
        Returns:
            Output tensor of same shape as input
        """
        batch_size, seq_len, input_dim = x.size()
        
        # Compute Q, K, V
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, self.num_heads, 3 * self.head_dim)
        qkv = qkv.permute(0, 2, 1, 3)  # (batch_size, num_heads, seq_len, 3 * head_dim)
        
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)  # (batch_size, 1, 1, seq_len)
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Apply softmax
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, input_dim)
        
        return self.o_proj(attn_output)


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer."""
    
    def __init__(self, input_dim: int, num_heads: int, dim_feedforward: int, dropout: float = 0.0):
        super(TransformerEncoderLayer, self).__init__()
        
        self.self_attn = MultiHeadSelfAttention(input_dim, num_heads, dropout)
        
        self.linear_net = nn.Sequential(
            nn.Linear(input_dim, dim_feedforward),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(dim_feedforward, input_dim)
        )
        
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass of transformer encoder layer."""
        # Self-attention block
        attn_output = self.self_attn(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward block
        ff_output = self.linear_net(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class TransformerEncoder(nn.Module):
    """Multi-layer transformer encoder."""
    
    def __init__(self, num_layers: int, input_dim: int, num_heads: int, 
                 dim_feedforward: int, dropout: float = 0.0):
        super(TransformerEncoder, self).__init__()
        
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(input_dim, num_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass through all encoder layers."""
        for layer in self.layers:
            x = layer(x, mask)
        return x


class MelanomaTransformer(nn.Module):
    """Complete transformer model for melanoma diagnosis."""
    
    def __init__(self,
                 input_dim: int,
                 model_dim: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 4,
                 num_classes: int = 1,
                 dropout: float = 0.0,
                 input_dropout: float = 0.0,
                 max_sequence_length: int = 50):
        super(MelanomaTransformer, self).__init__()
        
        self.model_dim = model_dim
        self.max_sequence_length = max_sequence_length
        
        # Input projection
        self.input_net = nn.Sequential(
            nn.Dropout(input_dropout),
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, model_dim),
        )
        
        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, model_dim))
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(model_dim, max_sequence_length + 1)
        
        # Transformer encoder
        self.transformer = TransformerEncoder(
            num_layers=num_layers,
            input_dim=model_dim,
            num_heads=num_heads,
            dim_feedforward=2 * model_dim,
            dropout=dropout
        )
        
        # Output heads
        self.lesion_output_net = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, num_classes)
        )
        
        self.patient_output_net = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, num_classes)
        )
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Forward pass of the complete model.
        
        Args:
            x: Input features of shape (batch_size, seq_len, input_dim)
            mask: Optional mask of shape (batch_size, seq_len)
            
        Returns:
            Tuple of (lesion_predictions, patient_prediction)
        """
        batch_size, seq_len, _ = x.size()
        
        # Project input to model dimension
        x = self.input_net(x)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Update mask for CLS token
        if mask is not None:
            cls_mask = torch.ones(batch_size, 1, device=mask.device)
            mask = torch.cat([cls_mask, mask], dim=1)
        
        # Add positional encoding
        x = self.positional_encoding(x.transpose(0, 1)).transpose(0, 1)
        
        # Apply transformer
        x = self.transformer(x, mask)
        
        # Extract CLS token and lesion tokens
        cls_output = x[:, 0]  # CLS token
        lesion_outputs = x[:, 1:]  # Lesion tokens
        
        # Generate predictions
        patient_pred = self.patient_output_net(cls_output)
        lesion_preds = self.lesion_output_net(lesion_outputs)
        
        return lesion_preds, patient_pred
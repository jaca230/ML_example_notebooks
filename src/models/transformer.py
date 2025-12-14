"""Transformer model definitions."""

import torch
import torch.nn as nn
from typing import Optional


class TinyTransformer(nn.Module):
    """A small Transformer classifier for 2D classification tasks.
    
    This transformer converts 2D input features into tokens and uses
    multi-head attention to learn relationships between features.
    
    Attributes:
        input_proj: Linear projection from input features to model dimension
        encoder: Transformer encoder with configurable attention heads
        head: Classification head (MLP)
    """
    
    def __init__(
        self,
        d_model: int = 48,
        heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        """Initialize the TinyTransformer.
        
        Args:
            d_model: Model dimension (embedding size)
            heads: Number of attention heads
            num_layers: Number of transformer encoder layers
            dropout: Dropout probability
        """
        super().__init__()
        
        # Project 2D input features to tokens
        self.input_proj = nn.Linear(2, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation='relu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Converts 2D features into two tokens (one per feature dimension)
        and uses attention to mix them before classification.
        
        Args:
            x: Input tensor of shape (batch_size, 2)
            
        Returns:
            Output logits of shape (batch_size, 1)
        """
        # Create two tokens from the two scalar features
        # Token 1: [x0, 0], Token 2: [0, x1]
        t1 = torch.stack([x[:, 0], torch.zeros_like(x[:, 0])], dim=1)
        t2 = torch.stack([torch.zeros_like(x[:, 1]), x[:, 1]], dim=1)
        tokens = torch.stack([t1, t2], dim=1)  # [batch, seq=2, feat=2]
        
        # Project to model dimension
        h = self.input_proj(tokens)
        
        # Apply transformer encoder
        h = self.encoder(h)
        
        # Pool (mean over sequence length)
        pooled = h.mean(dim=1)
        
        # Classify
        return self.head(pooled)


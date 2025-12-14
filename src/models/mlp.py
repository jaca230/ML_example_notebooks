"""Multi-Layer Perceptron (MLP) model definitions."""

import torch
import torch.nn as nn
from typing import Optional


class MLP(nn.Module):
    """Configurable Multi-Layer Perceptron for binary classification.
    
    This MLP can be configured with different:
    - Hidden layer width (number of neurons per layer)
    - Depth (number of hidden layers)
    - Activation function (ReLU, Tanh, GELU)
    - Dropout rate
    
    Attributes:
        net: Sequential network of linear layers, activations, and dropout
    """
    
    def __init__(
        self,
        input_dim: int = 2,
        hidden: int = 32,
        depth: int = 2,
        activation: str = "relu",
        dropout: float = 0.2,
        output_dim: int = 1
    ):
        """Initialize the MLP.
        
        Args:
            input_dim: Input feature dimension
            hidden: Number of neurons in each hidden layer
            depth: Number of hidden layers
            activation: Activation function name ('relu', 'tanh', 'gelu')
            dropout: Dropout probability (0.0 = no dropout)
            output_dim: Output dimension (1 for binary classification)
        """
        super().__init__()
        
        # Map activation string to layer
        act_map = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
        }
        if activation not in act_map:
            raise ValueError(f"Unknown activation: {activation}. Choose from {list(act_map.keys())}")
        act_layer = act_map[activation]
        
        # Build layers
        layers = [nn.Linear(input_dim, hidden), act_layer]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        # Add hidden layers
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(act_layer)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(hidden, output_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output logits of shape (batch_size, output_dim)
        """
        return self.net(x)


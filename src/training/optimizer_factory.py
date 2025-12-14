"""Factory for creating optimizers with consistent configurations."""

import torch.optim as optim
from typing import Union


class OptimizerFactory:
    """Factory class for creating optimizers with predefined hyperparameters.
    
    This ensures consistent optimizer configurations across different
    hyperparameter tuning experiments.
    """
    
    @staticmethod
    def create_optimizer(
        name: str,
        params,
        lr: float = None,
        weight_decay: float = None,
        momentum: float = None
    ) -> optim.Optimizer:
        """Create an optimizer by name.
        
        Args:
            name: Optimizer name ('sgd', 'adam', 'adamw')
            params: Model parameters to optimize
            lr: Learning rate (uses default if None)
            weight_decay: Weight decay (uses default if None)
            momentum: Momentum for SGD (uses default if None)
            
        Returns:
            Configured optimizer
            
        Raises:
            ValueError: If optimizer name is unknown
        """
        name = name.lower()
        
        if name == "sgd":
            lr = lr if lr is not None else 0.05
            momentum = momentum if momentum is not None else 0.9
            weight_decay = weight_decay if weight_decay is not None else 0.0
            return optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        
        elif name == "adam":
            lr = lr if lr is not None else 5e-3
            weight_decay = weight_decay if weight_decay is not None else 1e-4
            return optim.Adam(params, lr=lr, weight_decay=weight_decay)
        
        elif name == "adamw":
            lr = lr if lr is not None else 5e-3
            weight_decay = weight_decay if weight_decay is not None else 8e-4
            return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        
        else:
            raise ValueError(f"Unknown optimizer: {name}. Choose from 'sgd', 'adam', 'adamw'")


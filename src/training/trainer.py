"""Training utilities for neural network models."""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, Dict


class Trainer:
    """Trainer class for binary classification models.
    
    Handles training loops, validation, and metric computation.
    """
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        clip_grad_norm: Optional[float] = None
    ):
        """Initialize the trainer.
        
        Args:
            model: PyTorch model to train
            criterion: Loss function
            optimizer: Optimizer
            clip_grad_norm: Maximum gradient norm for clipping (None = no clipping)
        """
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.clip_grad_norm = clip_grad_norm
    
    def train_epoch(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor
    ) -> float:
        """Train for one epoch.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Training loss for this epoch
        """
        self.model.train()
        logits = self.model(X_train).squeeze(1)
        loss = self.criterion(logits, y_train)
        
        self.optimizer.zero_grad()
        loss.backward()
        
        if self.clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.clip_grad_norm)
        
        self.optimizer.step()
        
        return float(loss.detach())
    
    def validate(
        self,
        X_val: torch.Tensor,
        y_val: torch.Tensor
    ) -> float:
        """Compute validation loss.
        
        Args:
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Validation loss
        """
        self.model.eval()
        with torch.no_grad():
            val_logits = self.model(X_val).squeeze(1)
            val_loss = self.criterion(val_logits, y_val)
        return float(val_loss.detach())
    
    def train(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
        epochs: int = 300
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Train the model for multiple epochs.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            
        Returns:
            Tuple of (train_losses, val_losses, train_acc, val_acc)
        """
        train_losses, val_losses = [], []
        
        for _ in range(epochs):
            train_loss = self.train_epoch(X_train, y_train)
            val_loss = self.validate(X_val, y_val)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
        
        # Compute final accuracies
        train_acc, val_acc = self.compute_accuracy(X_train, y_train, X_val, y_val)
        
        return (
            np.array(train_losses),
            np.array(val_losses),
            train_acc,
            val_acc
        )
    
    def compute_accuracy(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_val: torch.Tensor,
        y_val: torch.Tensor
    ) -> Tuple[float, float]:
        """Compute training and validation accuracies.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Tuple of (train_accuracy, val_accuracy)
        """
        self.model.eval()
        with torch.no_grad():
            train_logits = self.model(X_train).squeeze(1)
            val_logits = self.model(X_val).squeeze(1)
            
            train_preds = (torch.sigmoid(train_logits) >= 0.5).float()
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            
            train_acc = (train_preds == y_train).float().mean().item()
            val_acc = (val_preds == y_val).float().mean().item()
        
        return train_acc, val_acc


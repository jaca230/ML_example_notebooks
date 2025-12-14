"""Synthetic 1D signal generation for fundamentals examples."""

import numpy as np
from typing import Tuple, Optional


class SyntheticDataGenerator:
    """Generate synthetic 1D signals with noise for smoothing and fitting examples."""
    
    def __init__(self, random_seed: Optional[int] = None):
        """Initialize the data generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(random_seed)
        if random_seed is not None:
            np.random.seed(random_seed)
    
    def generate_smooth_signal(
        self, 
        x: np.ndarray, 
        noise_scale: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a smooth signal with noise.
        
        Creates a signal with mixed frequency components (slow and fast) plus noise.
        Used for smoothing window examples.
        
        Args:
            x: Input coordinates
            noise_scale: Standard deviation of Gaussian noise
            
        Returns:
            Tuple of (true_signal, noisy_signal)
        """
        true_signal = np.sin(x / 1.5) + 0.5 * np.sin(x / 0.5)
        noise = noise_scale * self.rng.standard_normal(len(x))
        noisy_signal = true_signal + noise
        return true_signal, noisy_signal
    
    def generate_linear_data(
        self,
        n_points: int = 8,
        x_range: Tuple[float, float] = (-2, 2),
        slope: float = 1.2,
        intercept: float = 0.5,
        noise_scale: float = 0.4
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate noisy linear data.
        
        Args:
            n_points: Number of data points
            x_range: (min, max) range for x values
            slope: True slope of the line
            intercept: True intercept
            noise_scale: Standard deviation of noise
            
        Returns:
            Tuple of (x, y_true, y_noisy)
        """
        x = np.linspace(x_range[0], x_range[1], n_points)
        y_true = slope * x + intercept
        noise = noise_scale * self.rng.standard_normal(len(x))
        y_noisy = y_true + noise
        return x, y_true, y_noisy
    
    def generate_polynomial_data(
        self,
        n_points: int = 10,
        x_range: Tuple[float, float] = (-3, 3),
        noise_scale: float = 0.25
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate noisy data from a sine function.
        
        Args:
            n_points: Number of data points
            x_range: (min, max) range for x values
            noise_scale: Standard deviation of noise
            
        Returns:
            Tuple of (x, y_true, y_noisy) where y_true = sin(x)
        """
        x = np.linspace(x_range[0], x_range[1], n_points)
        y_true = np.sin(x)
        noise = noise_scale * self.rng.standard_normal(len(x))
        y_noisy = y_true + noise
        return x, y_true, y_noisy
    
    def generate_ridge_data(
        self,
        n_points: int = 18,
        x_range: Tuple[float, float] = (-2.5, 2.5),
        noise_scale: float = 1.5
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate noisy data from a cubic function with sine component.
        
        Args:
            n_points: Number of data points
            x_range: (min, max) range for x values
            noise_scale: Standard deviation of noise
            
        Returns:
            Tuple of (x, y_true, y_noisy) where y_true = 0.5*x^3 - 1.2*x + 0.5*sin(2*x)
        """
        x = np.linspace(x_range[0], x_range[1], n_points)
        y_true = 0.5 * x**3 - 1.2 * x + 0.5 * np.sin(2 * x)
        noise = noise_scale * self.rng.standard_normal(len(x))
        y_noisy = y_true + noise
        return x, y_true, y_noisy
    
    def generate_gaussian_data(
        self,
        n_samples: int = 600,
        mean: float = 0.5,
        std: float = 1.2
    ) -> np.ndarray:
        """Generate samples from a Gaussian distribution.
        
        Args:
            n_samples: Number of samples
            mean: Mean of the distribution
            std: Standard deviation
            
        Returns:
            Array of samples
        """
        return self.rng.normal(loc=mean, scale=std, size=n_samples)
    
    def generate_mixture_gaussian_data(
        self,
        n_samples: int = 300,
        centers: list = None,
        cluster_std: float = 0.6,
        extra_noise: float = 0.2
    ) -> np.ndarray:
        """Generate data from a mixture of Gaussians with extra noise.
        
        Args:
            n_samples: Total number of samples
            centers: List of (x, y) center coordinates
            cluster_std: Standard deviation of each cluster
            extra_noise: Additional noise to add
            
        Returns:
            Array of 1D data points
        """
        if centers is None:
            centers = [(-1.0,), (1.2,)]
        
        n_per_cluster = n_samples // len(centers)
        data_parts = []
        for center in centers:
            part = self.rng.normal(loc=center[0], scale=cluster_std, size=n_per_cluster)
            data_parts.append(part)
        
        data = np.concatenate(data_parts)
        data += extra_noise * self.rng.standard_normal(len(data))
        return data


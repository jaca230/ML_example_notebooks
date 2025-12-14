"""Loss landscape utilities for optimization visualization."""

import numpy as np
from typing import Tuple, Callable


def create_multi_well_landscape() -> Tuple[Callable, Callable]:
    """Create a multi-well loss landscape for optimization visualization.
    
    Returns:
        Tuple of (landscape function, gradient function)
        
    The landscape function takes (x, y) and returns the loss value.
    The gradient function takes (x, y) and returns [df/dx, df/dy].
    """
    def landscape(x, y):
        return (
            0.08 * (x**2 + y**2)
            + 0.5 * np.sin(1.5 * x) * np.cos(1.5 * y)
            + 0.35 * np.cos(0.8 * x + 0.5) * np.sin(0.8 * y)
        )
    
    def grad(x, y):
        dfdx = (
            0.16 * x
            + 0.75 * np.cos(1.5 * x) * np.cos(1.5 * y)
            - 0.28 * np.sin(0.8 * x + 0.5) * np.sin(0.8 * y)
        )
        dfdy = (
            0.16 * y
            - 0.75 * np.sin(1.5 * x) * np.sin(1.5 * y)
            + 0.28 * np.cos(0.8 * x + 0.5) * np.cos(0.8 * y)
        )
        return np.array([dfdx, dfdy])
    
    return landscape, grad


def find_global_minimum(
    landscape: Callable,
    x_range: Tuple[float, float] = (-4, 4),
    y_range: Tuple[float, float] = (-4, 4),
    resolution: int = 400
) -> Tuple[float, float, float]:
    """Find the global minimum on a grid.
    
    Args:
        landscape: Function that takes (x, y) and returns loss
        x_range: (min, max) range for x
        y_range: (min, max) range for y
        resolution: Grid resolution (number of points per dimension)
        
    Returns:
        Tuple of (x_min, y_min, loss_min)
    """
    x_grid = np.linspace(x_range[0], x_range[1], resolution)
    y_grid = np.linspace(y_range[0], y_range[1], resolution)
    Xg, Yg = np.meshgrid(x_grid, y_grid)
    Zg = landscape(Xg, Yg)
    min_idx = np.unravel_index(np.argmin(Zg), Zg.shape)
    return (Xg[min_idx], Yg[min_idx], Zg[min_idx])


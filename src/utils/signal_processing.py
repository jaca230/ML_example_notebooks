"""Signal processing utilities."""

import numpy as np
from typing import Optional


def moving_average(signal: np.ndarray, window: int) -> np.ndarray:
    """Apply moving average smoothing to a signal.
    
    Uses a simple boxcar (rectangular) kernel to smooth the signal.
    Larger windows produce smoother outputs but may wash out features.
    
    Args:
        signal: 1D array of signal values
        window: Window size (number of points to average)
        
    Returns:
        Smoothed signal of the same length as input
    """
    if window <= 1:
        return signal.copy()
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode='same')


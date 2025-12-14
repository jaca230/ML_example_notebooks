"""Polynomial fitting utilities."""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from typing import Optional


class PolynomialFitter:
    """Fit polynomials to data with optional Ridge regularization."""
    
    def __init__(self, degree: int, alpha: float = 0.0):
        """Initialize the polynomial fitter.
        
        Args:
            degree: Polynomial degree
            alpha: Ridge regularization strength (0.0 = no regularization)
        """
        self.degree = degree
        self.alpha = alpha
        self.poly = PolynomialFeatures(degree=degree, include_bias=False)
        self.model = Ridge(alpha=alpha, fit_intercept=True)
        self.fitted = False
    
    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Fit the polynomial to data.
        
        Args:
            x: Input features (1D array)
            y: Target values (1D array)
        """
        X_poly = self.poly.fit_transform(x.reshape(-1, 1))
        self.model.fit(X_poly, y)
        self.fitted = True
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict using the fitted polynomial.
        
        Args:
            x: Input features (1D array)
            
        Returns:
            Predicted values
            
        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        X_poly = self.poly.transform(x.reshape(-1, 1))
        return self.model.predict(X_poly)


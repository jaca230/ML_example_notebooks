"""Plotting functions for ML examples."""

import numpy as np
import matplotlib.pyplot as plt
import torch
from typing import Dict, List, Tuple, Optional


def plot_loss_curves(
    results: Dict[str, Dict],
    configs: Dict[str, Dict],
    title: str = "Train/Val loss"
) -> None:
    """Plot training and validation loss curves.
    
    Args:
        results: Dictionary mapping config names to result dicts with 'train_loss' and 'val_loss'
        configs: Dictionary mapping config names to config dicts with 'color'
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, cfg in configs.items():
        ax.plot(
            results[name]["train_loss"],
            label=f"{name} train",
            color=cfg["color"],
            alpha=0.6,
            ls='-'
        )
        ax.plot(
            results[name]["val_loss"],
            label=f"{name} val",
            color=cfg["color"],
            alpha=0.9,
            ls='--'
        )
    ax.set_xlabel('Epoch')
    ax.set_ylabel('BCE loss')
    ax.set_title(title)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
    plt.show()


def plot_decision_boundaries(
    results: Dict[str, Dict],
    configs: Dict[str, Dict],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    title: str = "Decision Boundaries",
    xlim: Tuple[float, float] = (-2.5, 2.5),
    ylim: Tuple[float, float] = (-1.5, 2.5),
    grid_resolution: int = 220
) -> None:
    """Plot decision boundaries for multiple models.
    
    Args:
        results: Dictionary mapping config names to result dicts with 'model', 'train_acc', 'val_acc'
        configs: Dictionary mapping config names to config dicts with 'color'
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        title: Plot title
        xlim: X-axis limits
        ylim: Y-axis limits
        grid_resolution: Resolution of the decision boundary grid
    """
    # Create prediction grid
    xx, yy = np.meshgrid(
        np.linspace(xlim[0], xlim[1], grid_resolution),
        np.linspace(ylim[0], ylim[1], grid_resolution)
    )
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
    
    fig, axes = plt.subplots(
        1, len(configs),
        figsize=(17, 5),
        sharex=True,
        sharey=True,
        constrained_layout=False
    )
    
    if len(configs) == 1:
        axes = [axes]
    
    for ax, (name, cfg) in zip(axes, configs.items()):
        model = results[name]["model"].eval()
        
        with torch.no_grad():
            logits = model(grid).reshape(xx.shape)
            probs = torch.sigmoid(logits).numpy()
        
        # Decision regions
        cs = ax.contourf(
            xx, yy, probs,
            levels=20, cmap='coolwarm', alpha=0.8,
            vmin=0, vmax=1
        )
        ax.contour(
            xx, yy, probs,
            levels=[0.5], colors='black', linewidths=1.2
        )
        
        # Training points
        ax.scatter(
            X_train[:, 0], X_train[:, 1],
            c=y_train, cmap='coolwarm',
            edgecolors='black', linewidths=0.3,
            s=12, alpha=0.6, marker='o',
            label='train'
        )
        
        # Validation points
        ax.scatter(
            X_val[:, 0], X_val[:, 1],
            c=y_val, cmap='coolwarm',
            edgecolors='black', linewidths=0.3,
            s=22, alpha=0.9, marker='^',
            label='val'
        )
        
        tr_acc = results[name]["train_acc"] * 100
        va_acc = results[name]["val_acc"] * 100
        
        ax.set_title(
            f"{name}\nTrain: {tr_acc:.1f}%   Val: {va_acc:.1f}%",
            fontsize=11, pad=8
        )
        
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    
    fig.subplots_adjust(top=0.78, wspace=0.12)
    fig.suptitle(title, fontsize=16, y=0.97)
    
    # Single colorbar
    cbar = fig.colorbar(cs, ax=axes, fraction=0.035, pad=0.02)
    cbar.set_label("P(class = 1)", fontsize=12)
    
    # Legend once
    axes[0].legend(loc='upper right', fontsize=9)
    
    plt.show()


def plot_signal_smoothing(
    x: np.ndarray,
    noisy_signal: np.ndarray,
    true_signal: np.ndarray,
    smoothed: Dict[int, np.ndarray],
    windows: List[int],
    colors: Dict[int, str]
) -> None:
    """Plot noisy signal and smoothed versions.
    
    Args:
        x: X coordinates
        noisy_signal: Noisy signal
        true_signal: True underlying signal
        smoothed: Dictionary mapping window sizes to smoothed signals
        windows: List of window sizes
        colors: Dictionary mapping window sizes to colors
    """
    fig, axes = plt.subplots(len(windows), 1, figsize=(10, 9), sharex=True, sharey=True)
    if len(windows) == 1:
        axes = [axes]
    
    for ax, w in zip(axes, windows):
        ax.plot(x, noisy_signal, color='gray', alpha=0.35, label='Noisy')
        ax.plot(x, true_signal, 'k--', lw=1.5, alpha=0.8, label='True')
        ax.plot(x, smoothed[w], color=colors[w], lw=2, label=f'Smoothed (w={w})')
        ax.set_title(f"Window = {w}")
        ax.set_ylabel('signal')
    
    axes[-1].set_xlabel('x')
    axes[0].legend(loc='upper right')
    plt.suptitle('Moving-average smoothing window width and perceived signal (stacked)')
    plt.tight_layout()
    plt.show()


def plot_linear_fits(
    x: np.ndarray,
    y_noisy: np.ndarray,
    lines: Dict[float, np.ndarray],
    x_plot: np.ndarray,
    slopes: List[float],
    colors: Dict[float, str],
    intercept: float
) -> None:
    """Plot data points and multiple linear fits.
    
    Args:
        x: X coordinates of data points
        y_noisy: Noisy y values
        lines: Dictionary mapping slopes to line y values
        x_plot: X coordinates for plotting lines
        slopes: List of slopes
        colors: Dictionary mapping slopes to colors
        intercept: Intercept value
    """
    plt.figure(figsize=(7, 5))
    plt.scatter(x, y_noisy, color='k', label='Noisy data (8 pts)', zorder=5)
    for m in slopes:
        plt.plot(x_plot, lines[m], color=colors[m], label=f'slope={m:.1f}, intercept={intercept}', lw=2)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Two linear fits on the same noisy data')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_polynomial_fits(
    x: np.ndarray,
    y_noisy: np.ndarray,
    y_true: np.ndarray,
    fit_curves: Dict[int, np.ndarray],
    x_plot: np.ndarray,
    degrees: List[int],
    colors: Dict[int, str]
) -> None:
    """Plot data points and polynomial fits.
    
    Args:
        x: X coordinates of data points
        y_noisy: Noisy y values
        y_true: True y values
        fit_curves: Dictionary mapping degrees to fitted curves
        x_plot: X coordinates for plotting curves
        degrees: List of polynomial degrees
        colors: Dictionary mapping degrees to colors
    """
    plt.figure(figsize=(8, 5))
    plt.scatter(x, y_noisy, color='k', label='Noisy sine data', zorder=5)
    plt.plot(x, y_true, 'k--', alpha=0.4, label='True function (sin x)')
    for d in degrees:
        plt.plot(x_plot, fit_curves[d], color=colors[d], label=f'Degree {d} fit')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Polynomial fits (polynomial degree as a hyperparameter)')
    plt.legend()
    plt.grid(True)
    plt.xlim(-3.2, 3.2)
    plt.ylim(-2.0, 2.0)
    plt.show()


def plot_histograms(
    data: np.ndarray,
    bin_widths: List[float],
    title: str = "Histogram bin width choices"
) -> None:
    """Plot histograms with different bin widths.
    
    Args:
        data: Data to histogram
        bin_widths: List of bin widths
        title: Plot title
    """
    fig, axes = plt.subplots(1, len(bin_widths), figsize=(13, 3.8), sharey=True)
    if len(bin_widths) == 1:
        axes = [axes]
    
    for ax, bw in zip(axes, bin_widths):
        bins = np.arange(data.min() - bw, data.max() + bw, bw)
        ax.hist(data, bins=bins, color='#1f77b4', alpha=0.7, edgecolor='k')
        ax.set_title(f"Bin width = {bw}")
        ax.set_xlabel('x')
    
    axes[0].set_ylabel('Count')
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_ridge_fits(
    x_train: np.ndarray,
    y_noisy: np.ndarray,
    fits: Dict[float, np.ndarray],
    x_plot: np.ndarray,
    true_func,
    alphas: List[float],
    colors: Dict[float, str],
    labels: Dict[float, str]
) -> None:
    """Plot data points and Ridge regression fits.
    
    Args:
        x_train: Training x coordinates
        y_noisy: Noisy y values
        fits: Dictionary mapping alpha values to fitted curves
        x_plot: X coordinates for plotting curves
        true_func: Function to compute true y values
        alphas: List of alpha (regularization) values
        colors: Dictionary mapping alphas to colors
        labels: Dictionary mapping alphas to labels
    """
    plt.figure(figsize=(8, 5))
    plt.scatter(x_train, y_noisy, color='k', label='Noisy data (18 pts)', zorder=5)
    plt.plot(x_plot, true_func(x_plot), 'k--', alpha=0.5, label='True function')
    for a in alphas:
        plt.plot(x_plot, fits[a], color=colors[a], label=labels[a], lw=2)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Ridge regularization strength (degree-7 polynomial fit)')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_landscape_trajectories(
    Xg: np.ndarray,
    Yg: np.ndarray,
    Zg: np.ndarray,
    trajectories: Dict[str, np.ndarray],
    loss_curves: Dict[str, np.ndarray],
    configs: Dict[str, Dict],
    global_min: Tuple[float, float, float],
    bounds: np.ndarray,
    title: str = "SGD trajectories"
) -> None:
    """Plot optimization trajectories on a loss landscape.
    
    Args:
        Xg: X grid coordinates
        Yg: Y grid coordinates
        Zg: Z (loss) values on grid
        trajectories: Dictionary mapping config names to position paths
        loss_curves: Dictionary mapping config names to loss curves
        configs: Dictionary mapping config names to config dicts with 'color'
        global_min: Tuple of (x, y, z) for global minimum
        bounds: Array of [[x_min, y_min], [x_max, y_max]]
        title: Plot title
    """
    # Contour plot with trajectories
    fig, ax = plt.subplots(figsize=(9, 6.5))
    cs = ax.contourf(Xg, Yg, Zg, levels=45, cmap='Spectral_r', alpha=0.88)
    ax.contour(Xg, Yg, Zg, levels=20, colors='k', linewidths=0.32, alpha=0.32)
    fig.colorbar(cs, ax=ax, label='Loss')
    
    step_stride = 10
    
    for name, path in trajectories.items():
        ax.plot(
            path[:, 0], path[:, 1],
            '-', color=configs[name]['color'],
            label=name, lw=1.4, alpha=0.28, zorder=2
        )
        ax.scatter(
            path[::step_stride, 0], path[::step_stride, 1],
            s=10, color=configs[name]['color'], alpha=0.22, zorder=2
        )
        ax.plot(
            path[0, 0], path[0, 1],
            marker='o', color=configs[name]['color'],
            markersize=11, alpha=0.98, zorder=5
        )
        ax.plot(
            path[-1, 0], path[-1, 1],
            marker='D', color=configs[name]['color'],
            markersize=12, alpha=0.98, zorder=5
        )
    
    ax.scatter(
        global_min[0], global_min[1],
        marker='*', color='gold', s=300, edgecolors='k',
        zorder=7, label='Computed global min'
    )
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_xlim(bounds[:, 0].min(), bounds[:, 0].max())
    ax.set_ylim(bounds[:, 1].min(), bounds[:, 1].max())
    ax.legend(loc='center left', bbox_to_anchor=(1.2, 0.85))
    plt.show()
    
    # Loss curves
    fig, ax = plt.subplots()
    for name, losses in loss_curves.items():
        ax.plot(losses, label=name, color=configs[name]['color'])
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Convergence')
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
    plt.show()


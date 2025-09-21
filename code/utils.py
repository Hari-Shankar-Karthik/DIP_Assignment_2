import numpy as np


def gaussian_kernel(k: int, sigma: float) -> np.ndarray:
    """Generates a normalized (2 * k + 1, 2 * k + 1) Gaussian kernel."""
    x_y_range = np.arange(-k, k + 1)
    x_grid, y_grid = np.meshgrid(x_y_range, x_y_range)
    # NOTE: We don't have to divide by (2 * np.pi * sigma**2) because we are normalizing
    unnormalized_gaussian = np.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    normalized_gaussian = unnormalized_gaussian / unnormalized_gaussian.sum()
    return normalized_gaussian

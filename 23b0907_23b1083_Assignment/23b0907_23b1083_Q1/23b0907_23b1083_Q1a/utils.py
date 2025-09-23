import numpy as np
from scipy.signal import convolve2d


def gaussian_kernel(k: int, sigma: float) -> np.ndarray:
    """Generates a normalized (2 * k + 1, 2 * k + 1) Gaussian kernel."""
    x_y_range = np.arange(-k, k + 1)
    x_grid, y_grid = np.meshgrid(x_y_range, x_y_range)
    # NOTE: We don't have to divide by (2 * np.pi * sigma**2) because we are normalizing
    unnormalized_gaussian = np.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    normalized_gaussian = unnormalized_gaussian / unnormalized_gaussian.sum()
    return normalized_gaussian


def gaussian_smoothing(image: np.ndarray, smoothing_sigma: float) -> np.ndarray:
    """Performs Gaussian smoothing of the input image."""
    k = int(3 * smoothing_sigma)

    smoothing_kernel = gaussian_kernel(k, smoothing_sigma)

    # NOTE: Reflecting the image to handle border pixels (preserve image shape)
    smoothed_image = convolve2d(image, smoothing_kernel, mode="same", boundary="symm")

    return smoothed_image


def calc_gradients(image: np.ndarray):
    """Calculate the gradients along each direction, return the magnitudes and unit vectors too."""
    # x-direction
    g_x = np.zeros_like(image)
    # left-most column: take forward gradient
    g_x[:, 0] = image[:, 1] - image[:, 0]
    # right-most column: take backward gradient
    g_x[:, -1] = image[:, -1] - image[:, -2]
    # other columns: take central gradient
    g_x[:, 1:-1] = (image[:, 2:] - image[:, :-2]) / 2

    # y direction
    g_y = np.zeros_like(image)
    # top-most row: take forward gradient
    g_y[0, :] = image[1, :] - image[0, :]
    # bottom-most row: take backward gradient
    g_y[-1, :] = image[-1, :] - image[-2, :]
    # other rows: take central gradient
    g_y[1:-1, :] = (image[2:, :] - image[:-2, :]) / 2

    g_mag = np.sqrt(g_x**2 + g_y**2)

    with np.errstate(divide="ignore", invalid="ignore"):
        g_hat_x = np.where(g_mag != 0, g_x / g_mag, 0)
        g_hat_y = np.where(g_mag != 0, g_y / g_mag, 0)

    return g_x, g_y, g_mag, g_hat_x, g_hat_y


def bilinear_interpolation(grid: np.ndarray, i: float, j: float) -> float:
    """Use bilinear interpolation to compute the value of the grid at (i, j)"""
    m, n = grid.shape

    i, j = np.clip(i, 0, m - 1), np.clip(j, 0, n - 1)

    i1, j1 = np.floor(i).astype(int), np.floor(j).astype(int)
    # NOTE: np.minimum() is DIFFERENT from np.min(). It takes element-wise minimum.
    i2, j2 = np.minimum(i1 + 1, m - 1), np.minimum(j1 + 1, n - 1)

    di, dj = i - i1, j - j1

    return (
        grid[i1, j1] * (1 - di) * (1 - dj)
        + grid[i1, j2] * (1 - di) * dj
        + grid[i2, j1] * di * (1 - dj)
        + grid[i2, j2] * di * dj
    )

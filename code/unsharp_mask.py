import numpy as np
from scipy.signal import convolve2d

from utils import gaussian_kernel


def unsharp_masking(
    image: np.ndarray,
    sigma: float = 5.0,
    s: float = 2.0,
) -> np.ndarray:
    """
    Perform unsharp masking of `image`.
    Use a Gaussian kernel of standard deviation `sigma`.
    Add the unsharp mask scaled by a factor of `s`.
    """
    # We need to further blur the original image

    # NOTE: Hyperparams for Smoothing Kernel
    k = int(3 * sigma)  # Usually, we want kernel size ~ 6 * sigma
    smoothing_kernel = gaussian_kernel(k=k, sigma=sigma)

    # NOTE: Reflecting the image to handle border pixels
    smoothed_image = convolve2d(image, smoothing_kernel, mode="same", boundary="symm")

    unsharp_mask = image - smoothed_image
    # unsharp_mask ~ -LoG * H, where H is the original (sharp) image

    sharpened_image = image + s * unsharp_mask
    # TODO: Figure out why clipping is required
    sharpened_image = np.clip(sharpened_image, 0.0, 1.0)
    return sharpened_image

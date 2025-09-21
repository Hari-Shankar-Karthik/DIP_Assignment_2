import numpy as np
from skimage.feature import match_template
from scipy.signal import fftconvolve


def template_match(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Returns the Normalized Cross-Correlation (NCC) of each patch in `image` with `template`."""

    def _template_match(image: np.ndarray, template: np.ndarray) -> np.ndarray:
        """Helper function: For grayscale images only."""
        return match_template(image, template)

    if image.ndim != template.ndim:
        raise Exception(
            f"ERROR: image is {image.ndim}-dimensional, template is {template.ndim}-dimensional"
        )
    elif image.ndim == 2:
        return _template_match(image, template)
    elif image.ndim == 3:
        return np.dstack(
            [_template_match(image[:, :, i], template[:, :, i]) for i in range(3)]
        )
    else:
        raise Exception(
            f"Expected either grayscale or RGB image, got {image.ndim}-dimensional"
        )


def masked_template_match(
    image: np.ndarray, template: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """
    Returns the NCC of each patch in `image` with `template`.
    Looks at only the mask=1 positions.
    """

    def _masked_template_match(
        image: np.ndarray, template: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """Helper function: For grayscale images only."""
        if template.shape != mask.shape:
            raise Exception(f"template is {template.shape}, mask is {mask.shape}")

        k = mask.sum()  # total number of pixels

        template_dash = template - template[mask].sum() / k
        rms_template_dash = np.sqrt((template_dash**2)[mask].sum() / k)
        template_double_dash = template_dash / rms_template_dash

        # To compute patch_double_dash, we will use convolution
        # Since convolution will flip and then do similar to correlation, we will flip first
        kernelized_mask = mask[::-1, ::-1]
        kernelized_mask_template_double_dash = (mask * template_double_dash)[::-1, ::-1]

        patch_sums = fftconvolve(image, kernelized_mask, mode="valid")
        patch_means = patch_sums / k
        patch_squared_sums = fftconvolve(image * image, kernelized_mask, mode="valid")
        patch_rms = np.sqrt((patch_squared_sums / k) - (patch_means**2))

        # NOTE: Don't need to subtreact patch_mean before calculating cross because template_double_dash sums to 0
        patches_cross_template_double_dash = fftconvolve(
            image, kernelized_mask_template_double_dash, mode="valid"
        )

        nccs = patches_cross_template_double_dash / (patch_rms * k)
        return nccs

    if mask.dtype != bool:
        raise Exception(f"Expected: boolean mask, got {mask.dtype}")
    if image.ndim != template.ndim:
        raise Exception(
            f"ERROR: image is {image.ndim}-dimensional, template is {template.ndim}-dimensional"
        )
    elif image.ndim == 2:
        return _masked_template_match(image, template, mask)
    elif image.ndim == 3:
        return np.dstack(
            [
                _masked_template_match(image[:, :, i], template[:, :, i], mask)
                for i in range(3)
            ]
        )
    else:
        raise Exception(
            f"Expected either grayscale or RGB image, got {image.ndim}-dimensional"
        )

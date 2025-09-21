import numpy as np
from skimage.feature import match_template


def template_match(image: np.ndarray, template: np.ndarray):
    """Returns the Normalized Cross-Correlation (NCC) of each patch in `image` with `template`."""
    if image.ndim != template.ndim:
        raise Exception(
            f"ERROR: image is {image.ndim}-dimensional, template is {template.ndim} dimensional"
        )

    if image.ndim == 1:
        patchwise_ncc = match_template(image, template)
    elif image.ndim == 3:
        patchwise_ncc = np.dstack(
            [match_template(image[:, :, i], template[:, :, i]) for i in range(3)]
        )
    else:
        raise Exception(
            f"Expected either grayscale or RGB image, got {image.ndim}-dimensional"
        )

    return patchwise_ncc

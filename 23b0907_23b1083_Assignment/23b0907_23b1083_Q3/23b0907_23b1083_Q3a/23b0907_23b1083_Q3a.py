import numpy as np
from scipy.ndimage import label

from utils import gaussian_smoothing, calc_gradients, bilinear_interpolation


def canny_edge_detection(
    image: np.ndarray,
    smoothing_sigma: float,
    threshold_lo: float,
    threshold_hi: float,
    connectivity: int,
    debug: bool,
) -> np.ndarray:
    """
    Uses Canny Edge Detection algorithm to draw the edges in `image`.
    """

    # Helper functions
    def non_maximum_suppression(
        g_mag: np.ndarray, g_hat_x: np.ndarray, g_hat_y: np.ndarray
    ) -> np.ndarray:
        """Performs Non-Maximum Suppression on image gradients."""
        # We need to index into every pixel
        m, n = g_mag.shape
        I_grid = np.broadcast_to(np.arange(m)[:, None], (m, n))
        J_grid = np.broadcast_to(np.arange(n)[None, :], (m, n))

        nms_mask = g_mag >= np.maximum(
            bilinear_interpolation(g_mag, I_grid + g_hat_x, J_grid + g_hat_y),
            bilinear_interpolation(g_mag, I_grid - g_hat_x, J_grid - g_hat_y),
        )  # element-wise maximum

        g_mag_suppressed = np.where(~nms_mask, 0, g_mag)

        return g_mag_suppressed

    def hysteresis_thresholding(
        g_mag_suppressed: np.ndarray,
        threshold_lo: float,
        threshold_hi: float,
        connectivity: int,
        debug: bool,
    ):
        # We will run a connected components algorithm to see if it is connected to a strong edge
        potential_weak_edge = g_mag_suppressed >= threshold_lo

        # Connectivity: 4 or 8 only
        if connectivity == 4:
            structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        elif connectivity == 8:
            structure = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
        else:
            raise Exception(f"Only support 4- and 8-connectivity, got {connectivity}")

        connected_components, _ = label(potential_weak_edge, structure)

        # We need to see if a connected component has a strong edge or not
        strong_edge_mask = g_mag_suppressed >= threshold_hi

        # Note down the IDs of the selected components
        selected_components = np.unique(connected_components[strong_edge_mask])

        # Find them in the connected components graph
        edge_mask = np.isin(connected_components, selected_components)

        # Diagnostics
        if debug:
            edge_count = edge_mask.sum()
            strong_edge_count = strong_edge_mask.sum()
            print(
                f"Detected {edge_count} edges ({strong_edge_count} strong + {edge_count - strong_edge_count} weak)"
            )

        return edge_mask

    # STEP 1: Gaussian smoothing to remove noise
    smoothed_image = gaussian_smoothing(image, smoothing_sigma=smoothing_sigma)

    # STEP 2: Gradient computation at each pixel
    _, _, g_mag, g_hat_x, g_hat_y = calc_gradients(smoothed_image)

    # STEP 3: Edge thinning by Non-Maximum Suppression (NMS)
    g_mag_suppressed = non_maximum_suppression(g_mag, g_hat_x, g_hat_y)

    # STEP 4: Hysteresis Thresholding
    edge_mask = hysteresis_thresholding(
        g_mag_suppressed, threshold_lo, threshold_hi, connectivity, debug
    )

    return edge_mask

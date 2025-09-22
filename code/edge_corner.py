import numpy as np

from utils import gaussian_smoothing, calc_gradients


class EdgeCornerDetector:
    def __init__(
        self,
        image: np.ndarray,
        smoothing_sigma: float,
        weighting_sigma: float,
    ) -> None:

        self.image = image
        self.m, self.n = image.shape
        self.smoothing_sigma = smoothing_sigma
        self.weighting_sigma = weighting_sigma

        # Structure tensors are required for both Harris-Stephens and Shi-Tomasi
        self.structure_tensors = self.__get_structure_tensors()

        # These can be calculated on demand
        self.eigenvalues = self.eigenvectors = self.dets = self.traces = None

    def __get_structure_tensors(self) -> np.ndarray:
        """Computes the pixel-wise structure tensors and their corresponding eigenvalues and eigenvectors"""

        smoothed_image = gaussian_smoothing(self.image, self.smoothing_sigma)
        g_x, g_y, _, _, _ = calc_gradients(smoothed_image)

        # We will perform 3 convolutions with the same Gaussian kernel
        # NOTE: Convolutions with Gaussian kernel are equivalent to Gaussian-weighted sum.
        a00 = gaussian_smoothing(image=g_x**2, smoothing_sigma=self.weighting_sigma)
        a01 = gaussian_smoothing(image=g_x * g_y, smoothing_sigma=self.weighting_sigma)
        a11 = gaussian_smoothing(image=g_y**2, smoothing_sigma=self.weighting_sigma)

        # We will now construct the grid of structure tensors with these
        structure_tensors = np.empty((self.m, self.n, 2, 2))
        structure_tensors[:, :, 0, 0] = a00
        structure_tensors[:, :, 0, 1] = structure_tensors[:, :, 1, 0] = a01
        structure_tensors[:, :, 1, 1] = a11

        return structure_tensors

    def __get_eigenvalues_eigenvectors(self) -> tuple[np.ndarray, np.ndarray]:
        """Computes the Eigenvalues and Eigenvectors of each of the structure tensors."""

        if self.structure_tensors is None:
            self.structure_tensors = self.__get_structure_tensors()

        structure_tensors_flat = self.structure_tensors.reshape(-1, 2, 2)

        eigenvalues_flat, eigenvectors_flat = np.linalg.eig(structure_tensors_flat)

        eigenvalues = eigenvalues_flat.reshape(self.m, self.n, 2)
        eigenvectors = eigenvectors_flat.reshape(self.m, self.n, 2, 2)

        return eigenvalues, eigenvectors

    def __get_dets_traces(self) -> tuple[np.ndarray, np.ndarray]:
        """Computes the determinants and traces of each of the structure tensors."""

        if self.structure_tensors is None:
            self.structure_tensors = self.__get_structure_tensors()

        dets = np.linalg.det(self.structure_tensors)
        traces = self.structure_tensors[..., 0, 0] + self.structure_tensors[..., 1, 1]

        return dets, traces

    def __get_harris_stephens_cornerness_score(self, k: float) -> np.ndarray:
        """Calculate corner-ness score in the image using Harris-Stephens algorithm"""

        if self.dets is None or self.traces is None:
            self.dets, self.traces = self.__get_dets_traces()

        cornerness_score = self.dets - k * self.traces**2

        return cornerness_score

    def harris_stephens_edge_detector(self, k: float, edge_thresh: float) -> np.ndarray:
        """Returns an edge map of the image using Harris-Stephens Corner-ness measure."""

        cornerness_score = self.__get_harris_stephens_cornerness_score(k)
        edge_mask = cornerness_score <= edge_thresh

        return edge_mask

    def harris_stephens_corner_detector(
        self, k: float, corner_thresh: float
    ) -> np.ndarray:
        """Returns a corner map of the image using Harris-Stephens Corner-ness measure."""

        cornerness_score = self.__get_harris_stephens_cornerness_score(k)
        corner_mask = cornerness_score >= corner_thresh

        return corner_mask

    def shi_tomasi_corner_detector(self, corner_thresh: float) -> np.ndarray:
        """Returns a corner map of the image using Shi-Tomasi algorithm."""

        if self.eigenvalues is None or self.eigenvectors is None:
            self.eigenvalues, self.eigenvectors = self.__get_eigenvalues_eigenvectors()

        feature_score = self.eigenvalues.min(axis=-1)
        corner_mask = feature_score >= corner_thresh

        return corner_mask

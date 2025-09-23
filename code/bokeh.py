import numpy as np
import matplotlib.pyplot as plt
from utils import *
from scipy.signal import convolve2d
from scipy.ndimage import distance_transform_edt
from skimage.transform import downscale_local_mean
from scipy.spatial import cKDTree
from time import time


def disc_kernel(r):
    """Return a normalized disc kernel of radius r."""
    y, x = np.ogrid[-r:r+1, -r:r+1]
    disc = (x**2 + y**2 <= r**2).astype(float)
    
    return disc / disc.sum()

def bokeh_blur_background(img, mask, r):
    """
    Blur background using disc-shaped filter of radius r.
    - img: HxWxC image
    - mask: HxW binary mask (1 = background, 0 = foreground)
    """
    H, W, C = img.shape
    kernel = disc_kernel(r)
    result = np.copy(img).astype(float)

    blurred_full = np.zeros_like(img, dtype=float) # to store fully blurred image
    for c in range(C):
        blurred_full[..., c] = convolve2d(img[..., c], kernel, mode="same", boundary="symm")

    # print("Blurred full image")
    # plt.imshow(blurred_full)
    # plt.show()
    
    dist = distance_transform_edt(mask) 
    dist_fg = distance_transform_edt(1 - mask)  
    dist_to_boundary = np.maximum(dist, dist_fg)  # distance to the boundary, because one of the values will be zero, so maximum

    result = np.copy(img).astype(float) # originally sharp image

    safe_pixels = (dist_to_boundary >= r)  # all pixels far from boundary
    result[safe_pixels] = blurred_full[safe_pixels] 

    # Clip the computation for boundary-near pixels (need cropped kernel)
    ys, xs = np.where((mask == 1) & (dist_to_boundary < r))
    for y, x in zip(ys, xs):
        y0, y1 = max(0, y-r), min(H, y+r+1)
        x0, x1 = max(0, x-r), min(W, x+r+1)

        patch = img[y0:y1, x0:x1]
        ky0, ky1 = r-(y-y0), r+(y1-y)
        kx0, kx1 = r-(x-x0), r+(x1-x)
        kpatch = kernel[ky0:ky1, kx0:kx1]

        # crop again if mask covers foreground
        mask_patch = mask[y0:y1, x0:x1]
        kpatch = kpatch * mask_patch
        if kpatch.sum() > 0:
            kpatch = kpatch / kpatch.sum()

        for c in range(C):
            result[y, x, c] = np.sum(patch[..., c] * kpatch)

    return result.astype(img.dtype)

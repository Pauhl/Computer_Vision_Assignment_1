#####TUWIEN - CV: Task2 - Image Stitching
#####*********+++++++++*******++++INSERT GROUP NO. HERE
from typing import List
from scipy import ndimage
import matplotlib.pyplot as plt
import numpy as np
import cv2


def get_simple(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Stitch the final panorama with the calculated panorama extents
    by transforming every image to the same coordinate system as the center image. Use the dot product
    of the translation matrix 'T' and the homography per image 'H' as transformation matrix.
    HINT: cv2.warpPerspective(..), cv2.addWeighted(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) panorama image ([height x width x 3])
    """
    
    # student_code start
    #raise NotImplementedError("TO DO in panorama.py")
    result = np.zeros((height, width, 3), dtype=np.uint8)
    for img, h in zip(images, H):
        M = T @ h
        warped = cv2.warpPerspective(img, M, (width, height))
        mask = warped.sum(axis=2) > 0
        result[mask] = warped[mask]
    # student_code end
        
    return result


def get_blended(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Use the equation from the assignment description to overlay transformed
    images by blending the overlapping colors with the respective alpha values
    HINT: ndimage.distance_transform_edt(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) blended panorama image ([height x width x 3])
    """
    
    # student_code start
    #raise NotImplementedError("TO DO in panorama.py")
    acc = np.zeros((height, width, 3), dtype=np.float64)
    alpha_sum = np.zeros((height, width), dtype=np.float64)

    for img, h in zip(images, H):
        rows, cols = img.shape[:2]
        # alpha = distance to the image border, 1 in the center, 0 at the edge
        mask = np.ones((rows, cols), dtype=np.float32)
        mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
        alpha = ndimage.distance_transform_edt(mask)
        alpha = (alpha / alpha.max()).astype(np.float32)

        M = T @ h 
        warped = cv2.warpPerspective(img, M, (width, height)).astype(np.float64)
        warped_alpha = cv2.warpPerspective(alpha, M, (width, height)).astype(np.float64)

        acc += warped * warped_alpha[..., None]
        alpha_sum += warped_alpha

    alpha_sum[alpha_sum == 0] = 1  # avoid division by zero outside all images
    result = np.clip(acc / alpha_sum[..., None], 0, 255).astype(np.uint8)
    # student_code end

    return result

#####TUWIEN - CV: Task2 - Image Stitching
#####GROUP NO.: 23
from typing import List, Tuple
from numpy.linalg import inv
import numpy as np
import mapping
import random
import cv2


def get_geometric_transform(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Calculate a homography from the first set of points (p1) to the second (p2)

    Parameters
    ----------
    p1 : np.ndarray
        first set of points
    p2 : np.ndarray
        second set of points
    
    Returns
    ----------
    np.ndarray
        homography from p1 to p2
    """

    num_points = len(p1)
    A = np.zeros((2 * num_points, 9))
    for p in range(num_points):
        first = np.array([p1[p, 0], p1[p, 1], 1])
        A[2 * p] = np.concatenate(([0, 0, 0], -first, p2[p, 1] * first))
        A[2 * p + 1] = np.concatenate((first, [0, 0, 0], -p2[p, 0] * first))
    U, D, V = np.linalg.svd(A)
    H = V[8].reshape(3, 3)

    # homography from p1 to p2
    return (H / H[-1, -1]).astype(np.float32)


def get_transform(kp1: List[cv2.KeyPoint], kp2: List[cv2.KeyPoint], matches: List[cv2.DMatch]) -> Tuple[np.ndarray, List[int]]:
    """
    Estimate the homography between two set of keypoints by implementing the RANSAC algorithm
    HINT: random.sample(..), transforms.get_geometric_transform(..), cv2.perspectiveTransform(..)

    Parameters
    ----------
    kp1 : List[cv2.KeyPoint]
        keypoints left image ([number_of_keypoints] - KeyPoint)
    kp2 :  List[cv2.KeyPoint]
        keypoints right image ([number_of_keypoints] - KeyPoint)
    matches : List[cv2.DMatch]
        indices of matching keypoints ([number_of_matches] - DMatch)
    
    Returns
    ----------
    np.ndarray
        homographies from left (kp1) to right (kp2) image ([3 x 3] - float)
    List[int]
        inliers : list of indices, inliers in 'matches' ([number_of_inliers x 1] - int)
    """

    # student_code start
    if len(matches) < 4:
        raise ValueError("At least four matches are required to estimate a homography")

    # Convert keypoints to numpy arrays of points for easier manipulation
    pts1 = np.array([kp1[m.queryIdx].pt for m in matches], dtype=np.float32)
    pts2 = np.array([kp2[m.trainIdx].pt for m in matches], dtype=np.float32)
    inliers = []

    N = 1000
    T = 5
    max_inliers = 0
    trans = None

    for _ in range(N):
        # Randomly choose four matches for RANSAC
        idx = np.random.choice(len(matches), 4, replace=False)
        pts1_sample = pts1[idx]
        pts2_sample = pts2[idx]

        # Estimate the homography for the randomly chosen four matches
        H = get_geometric_transform(pts1_sample, pts2_sample)

        # Transform all points from the first image using the estimated homography
        pts1_trans = cv2.perspectiveTransform(pts1.reshape(-1, 1, 2), H).reshape(-1, 2)

        # Compute the Euclidean distance between the transformed points and the points in the second image
        dists = np.linalg.norm(pts1_trans - pts2, axis=1)

        # Determine the inliers based on the distance threshold T
        inliers_idx = np.where(dists < T)[0]

        # If the current set of inliers is the largest so far, update the best homography and inliers
        if len(inliers_idx) > max_inliers:
            max_inliers = len(inliers_idx)
            inliers = inliers_idx.tolist()

    trans = get_geometric_transform(pts1[inliers], pts2[inliers])

    # student_code end

    return trans, inliers


def to_center(desc: List[np.ndarray], kp: List[cv2.KeyPoint]) -> List[np.ndarray]:
    """
    Prepare all homographies by calculating the transforms from all other images
    to the reference image of the panorama (center image)
    First use mapping.calculate_matches(..) and get_transform(..) to get homographies between
    two consecutive images from left to right, then calculate and return the homographies to the center image
    HINT: inv(..), pay attention to the matrix multiplication order!!
    
    Parameters
    ----------
    desc : List[np.ndarray]
        list of descriptors ([number_of_images x num_of_keypoints, 128] - float)
    kp : List[cv2.KeyPoint]
        list of keypoints ([number_of_images x number_of_keypoints] - KeyPoint)
    
    Returns
    ----------
    List[np.ndarray]
        (H_center) list of homographies to the center image ( [number_of_images x 3 x 3] - float)
    """

    # student_code start
    # raise NotImplementedError("TO DO in transforms.py")
    n = len(kp)
    c = n // 2

    # pairwise homographies: H_pair[i] maps image i -> image i+1
    H_pair = []
    for i in range(n-1):
        matches = mapping.calculate_matches(desc[i], desc[i+1])
        H, _ = get_transform(kp[i], kp[i+1], matches)
        H_pair.append(H)

    H_center = [None] * n
    H_center[c] = np.eye(3, dtype=np.float32)
    # left or center: i -> i+1 -> ... -> c
    for i in range(c - 1, -1, -1):
        H_center[i] = H_center[i + 1] @ H_pair[i]
    # right of center: i -> i+1 -> ,,, -> c (inverse of the pairwise ones)
    for i in range(c + 1, n):
        H_center[i] = H_center[i - 1] @ inv(H_pair[i-1])
    H_center = [(H / H[2, 2]).astype(np.float32) for H in H_center]
    # student_code end

    return H_center


def get_panorama_extents(images: List[np.ndarray], H: List[np.ndarray]) -> Tuple[np.ndarray, int, int]:
    """
    Calculate the extent of the panorama by transforming the corners of every image
    and geht the minimum and maxima in x and y direction, as you read in the assignment description.
    Together with the panorama dimensions, return a translation matrix 'T' which transfers the
    panorama in a positive coordinate system. Remember that the origin of opencv images is in the upper left corner
    HINT: cv2.perspectiveTransform(..)

    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])

    Returns
    ---------
    np.ndarray
        T : transformation matrix to translate the panorama to positive coordinates ([3 x 3])
    int
        width of panorama (in pixel)
    int
        height of panorama (in pixel)
    """

    # student_code start
    #raise NotImplementedError("TO DO in transforms.py")
    all_corners = []
    for img, h in zip(images, H):
        rows, cols = img.shape[:2]
        corners = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]],
                            dtype=np.float32).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(corners, h).reshape(-1, 2))
    all_corners = np.vstack(all_corners)

    x_min, y_min = np.floor(all_corners.min(axis=0))
    x_max, y_max = np.ceil(all_corners.max(axis=0))

    width = int(x_max - x_min)
    height = int(y_max - y_min)
    #shift everything so the top-left corner lands at (0, 0)
    T = np.array([[1, 0, -x_min],
                [0, 1, -y_min],
                [0, 0, 1]], dtype=np.float32)
    # student_code end

    return T, width, height

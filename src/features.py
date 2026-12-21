# Run feature detection and feature matchingon images

import cv2
import numpy as np

def detect_features(image, algorithm="SIFT"):
    """Detect keypoints and compute descriptors using SIFT or ORB."""
    # Convert the image to grayscale
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Initialize a feature detector algorithm (either SIFT or ORB)
    if algorithm == "SIFT":
        detector = cv2.SIFT_create()
    elif algorithm == "ORB":
        detector = cv2.ORB_create(nfeatures=8000)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    # Detect and return keypoints and compute descriptors
    keypoints, descriptors = detector.detectAndCompute(image, None)
    return keypoints, descriptors

    
def match_features(descriptors1, descriptors2, algorithm="SIFT", ratio=0.75):
    """Match features between two images."""
    # Handle images with no detected descriptors
    if descriptors1 is None or descriptors2 is None:
        return []

    # Initialize brute-force matcher
    if algorithm == "SIFT":
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    elif algorithm == "ORB":
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    # Find the two nearest matches for each descriptor
    matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    
    # Apply Lowe's ratio test to filter out ambiguous matches
    good_matches = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good_matches.append(m)
    return good_matches


def estimate_homography(keypoints1, keypoints2, matches):
    """Estimate homography matrix and identify RANSAC inliers."""
     # Return none if there are not enough matches to compute homography
    if len(matches) < 4:
        return None, None

    # Extract coordinates of the matched keypoints
    src_points = np.float32([
        keypoints1[m.queryIdx].pt for m in matches
    ]).reshape(-1, 1, 2)

    dst_points = np.float32([
        keypoints2[m.trainIdx].pt for m in matches
    ]).reshape(-1, 1, 2)

    # Estimate homography using RANSAC
    homography, inlier_mask = cv2.findHomography(
        src_points,
        dst_points,
        cv2.RANSAC,
        3.0
    )
    return homography, inlier_mask


def evaluate_features(image1, image2, algorithm="SIFT"):
    """Calculate feature detection and matching metrics."""
    # Detect features in both images
    keypoints1, descriptors1 = detect_features(image1, algorithm)
    keypoints2, descriptors2 = detect_features(image2, algorithm)

    # Match descriptors between the images
    matches = match_features(descriptors1, descriptors2, algorithm)

    # Estimate homography and identify RANSAC inliers
    homography, inlier_mask = estimate_homography(
        keypoints1, keypoints2, matches
    )

    # Calculate evaluation metrics
    num_keypoints1 = len(keypoints1)
    num_keypoints2 = len(keypoints2)
    num_matches = len(matches)

    homography_success = (
        homography is not None and inlier_mask is not None
    )

    num_inliers = (
        int(np.count_nonzero(inlier_mask))
        if homography_success else 0
    )

    inlier_ratio = (
        num_inliers / num_matches
        if num_matches > 0 else 0.0
    )

    return {
        "algorithm": algorithm,
        "keypoints1": num_keypoints1,
        "keypoints2": num_keypoints2,
        "num_matches": num_matches,
        "num_inliers": num_inliers,
        "inlier_ratio": inlier_ratio,
        "homography_success": homography_success
    }
    
def visualize_matches(image1, image2, keypoints1, keypoints2, matches, inlier_mask=None):
    """Generate images showing feature correspondences."""
     # Convert the RANSAC inlier mask into a list if provided
    if inlier_mask is not None:
        inlier_mask = inlier_mask.ravel().tolist()

    # Draw feature matches between the two images
    result = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        matches,
        None,
        matchesMask=inlier_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    return result

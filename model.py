"""
Break the Perceptron: Minsky and Papert's Limits from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - all_masks
import itertools

def all_masks(R, k):
    """
    Generate every possible mask of size 0 up to k on a retina
    containing R points.

    Each mask is represented as a tuple of point indices in
    increasing order.

    Masks are ordered first by their size and then by the
    ordering produced by itertools.combinations.

    Args:
        R (int): Number of points on the retina.
        k (int): Maximum number of points allowed in a mask.

    Returns:
        list[tuple]: A list containing all valid masks.
    """
    if R < 0 or k < 0:
        raise ValueError("R and k must be non-negative integers.")

    masks = []

    # No mask can contain more than R points.
    max_size = min(k, R)

    # Generate masks in increasing order of size, starting
    # with the empty mask.
    for size in range(max_size + 1):
        masks.extend(itertools.combinations(range(R), size))

    return masks

# Step 2 - mask_features
import numpy as np


def mask_features(X, masks):
    """
    Evaluate a collection of masks on a batch of retina patterns.

    Each mask produces 1 if all the points specified by that mask
    are active (equal to 1) in a retina pattern, and 0 otherwise.

    The empty mask always produces 1 because it contains no points
    that need to be checked.

    Args:
        X (np.ndarray): Integer array of shape (n, R), containing
                        n retina patterns with R binary points.
        masks (list[tuple]): List of masks, where each mask is a
                             tuple of retina point indices.

    Returns:
        np.ndarray: Feature matrix Phi of shape (n, len(masks))
                    with dtype np.int64.
    """
    n = X.shape[0]

    # Initialize the feature matrix with the required shape and dtype.
    Phi = np.empty((n, len(masks)), dtype=np.int64)

    # Evaluate each mask across all retina patterns.
    for j, mask in enumerate(masks):

        # The empty mask always evaluates to 1.
        if len(mask) == 0:
            Phi[:, j] = 1

        else:
            # A mask evaluates to 1 only if all its selected points
            # are active in the corresponding retina pattern.
            Phi[:, j] = np.all(X[:, list(mask)] == 1, axis=1).astype(np.int64)

    return Phi


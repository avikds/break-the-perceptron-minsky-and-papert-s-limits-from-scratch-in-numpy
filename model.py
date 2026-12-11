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


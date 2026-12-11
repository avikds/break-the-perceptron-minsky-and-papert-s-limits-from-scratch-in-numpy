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

# Step 3 - train_perceptron
def train_perceptron(Phi, y, max_epochs=1000):
    """
    Train a perceptron using the perceptron learning rule.

    The model predicts 1 when Phi[i] @ w > 0 and 0 otherwise.
    Training starts with zero weights and processes samples
    sequentially in their original order.

    After each epoch, the function checks whether training has
    converged or whether the weights have entered a cycle.

    Args:
        Phi (np.ndarray): Integer feature matrix of shape (n, m).
        y (array-like): Desired binary labels of length n.
        max_epochs (int): Maximum number of training passes.

    Returns:
        tuple:
            w (np.ndarray): Final weights with dtype np.int64.
            mistakes (int): Total number of misclassifications.
            outcome (str): One of "converged", "cycle", or "limit".
    """
    # Convert inputs to NumPy arrays.
    Phi = np.asarray(Phi)
    y = np.asarray(y)

    # Check that the input dimensions are valid.
    if Phi.ndim != 2:
        raise ValueError("Phi must be a 2D array.")

    if y.ndim != 1 or len(y) != Phi.shape[0]:
        raise ValueError("y must be a 1D array with one label per row of Phi.")

    if not np.all((y == 0) | (y == 1)):
        raise ValueError("y must contain only binary labels (0 or 1).")

    # Initialize all weights to zero using int64.
    m = Phi.shape[1]
    w = np.zeros(m, dtype=np.int64)

    # Track the total number of mistakes across all epochs.
    mistakes = 0

    # Store weight configurations seen at the end of previous
    # epochs. Include the initial zero weights.
    seen_weights = {tuple(w)}

    # Perform training for at most max_epochs passes.
    for epoch in range(max_epochs):

        # Track whether the current epoch contains any mistakes.
        epoch_mistakes = 0

        # Visit every training example in its original order.
        for i in range(Phi.shape[0]):

            # Predict 1 if the weighted sum is positive; otherwise 0.
            prediction = int(Phi[i] @ w > 0)

            # Update the weights only when the prediction is incorrect.
            if prediction != y[i]:

                if y[i] == 1:
                    # Increase weights when the desired answer is 1.
                    w += Phi[i]
                else:
                    # Decrease weights when the desired answer is 0.
                    w -= Phi[i]

                # Count this weight update as one mistake.
                mistakes += 1
                epoch_mistakes += 1

        # If an entire epoch has no mistakes, training has converged.
        if epoch_mistakes == 0:
            return w, int(mistakes), "converged"

        # Represent the current weights as a tuple for cycle detection.
        current_weights = tuple(w)

        # If this configuration has appeared before, training will
        # repeat the same sequence of updates indefinitely.
        if current_weights in seen_weights:
            return w, int(mistakes), "cycle"

        # Record this weight configuration for future comparisons.
        seen_weights.add(current_weights)

    # Maximum number of epochs reached without convergence or a cycle.
    return w, int(mistakes), "limit"


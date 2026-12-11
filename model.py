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

# Step 4 - mistake_bound
def mistake_bound(Phi, y, w_star):
    """
    Calculate the theoretical mistake bound from the perceptron
    convergence theorem.

    The bound is:

        max_i(||phi_i||^2) * ||w_star||^2
        ----------------------------------
        (min_i(s_i * (phi_i @ w_star)))^2

    where s_i = 2 * y_i - 1.

    Args:
        Phi (np.ndarray): Feature matrix of shape (n, m).
        y (array-like): Desired binary labels of length n.
        w_star (array-like): Separating weight vector of length m.

    Returns:
        float: The theoretical upper bound on the number of mistakes.

    Raises:
        ValueError: If the inputs have incompatible dimensions,
                    labels are not binary, or the minimum margin
                    is not strictly positive.
    """
    # Convert inputs to float64 for numerical stability.
    Phi = np.asarray(Phi, dtype=np.float64)
    y = np.asarray(y)
    w_star = np.asarray(w_star, dtype=np.float64)

    # Validate input dimensions.
    if Phi.ndim != 2:
        raise ValueError("Phi must be a 2D array.")

    if y.ndim != 1 or len(y) != Phi.shape[0]:
        raise ValueError("y must contain one binary label per row of Phi.")

    if w_star.ndim != 1 or len(w_star) != Phi.shape[1]:
        raise ValueError("w_star must be a 1D weight vector of length m.")

    if Phi.shape[0] == 0:
        raise ValueError("Phi must contain at least one training example.")

    if not np.all((y == 0) | (y == 1)):
        raise ValueError("y must contain only binary labels (0 or 1).")

    if not (
        np.all(np.isfinite(Phi))
        and np.all(np.isfinite(w_star))
    ):
        raise ValueError("Phi and w_star must contain finite values.")

    # Convert binary labels into signs: 0 -> -1 and 1 -> +1.
    s = 2.0 * y.astype(np.float64) - 1.0

    # Calculate the signed margin for every training example.
    margins = s * (Phi @ w_star)

    # Find the smallest margin.
    min_margin = np.min(margins)

    # A valid separating weight vector must classify every row
    # strictly correctly, giving a strictly positive margin.
    if min_margin <= 0:
        raise ValueError(
            "w_star must correctly classify every row with "
            "a strictly positive margin."
        )

    # Calculate the squared Euclidean norm of each feature vector.
    row_norms_sq = np.sum(Phi ** 2, axis=1)

    # Find the maximum squared feature-vector norm.
    max_row_norm_sq = np.max(row_norms_sq)

    # Calculate the squared Euclidean norm of w_star.
    w_norm_sq = np.sum(w_star ** 2)

    # Calculate the theoretical mistake bound.
    bound = (
        max_row_norm_sq * w_norm_sq
    ) / (min_margin ** 2)

    return float(bound)

# Step 5 - is_separable
from scipy.optimize import linprog


def is_separable(Phi, y):
    """
    Determine whether a feature matrix is linearly separable
    using a linear programming feasibility problem.

    The objective is to find a weight vector w satisfying:

        s[i] * (Phi[i] @ w) >= 1

    for every training example, where s = 2*y - 1.

    The corresponding linear programming constraints are:

        A_ub @ w <= b_ub

    with:
        A_ub = -s[:, None] * Phi
        b_ub = -np.ones(n)

    The optimization has a zero cost vector because only
    feasibility, rather than minimization, is required.

    Args:
        Phi (np.ndarray): Feature matrix of shape (n, m).
        y (array-like): Desired binary labels of length n.

    Returns:
        bool: True if a valid separating weight vector exists,
              False otherwise.
    """
    # Convert inputs to float64 for the linear programming solver.
    Phi = np.asarray(Phi, dtype=np.float64)
    y = np.asarray(y)

    # Validate input dimensions.
    if Phi.ndim != 2:
        raise ValueError("Phi must be a 2D array.")

    if y.ndim != 1 or len(y) != Phi.shape[0]:
        raise ValueError("y must contain one label per row of Phi.")

    if Phi.shape[0] == 0 or Phi.shape[1] == 0:
        raise ValueError("Phi must contain at least one row and one column.")

    if not np.all((y == 0) | (y == 1)):
        raise ValueError("y must contain only binary labels (0 or 1).")

    if not np.all(np.isfinite(Phi)):
        raise ValueError("Phi must contain only finite values.")

    # Convert binary labels into signs: 0 -> -1 and 1 -> +1.
    s = 2.0 * y.astype(np.float64) - 1.0

    # Construct the inequality constraints:
    # s[i] * (Phi[i] @ w) >= 1
    # is equivalent to:
    # -s[i] * (Phi[i] @ w) <= -1.
    A_ub = -s[:, None] * Phi
    b_ub = -np.ones(Phi.shape[0], dtype=np.float64)

    # Create a zero cost vector since this is a feasibility problem.
    c = np.zeros(Phi.shape[1], dtype=np.float64)

    # Solve the linear programming problem.
    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=(None, None),
        method="highs"
    )

    # Status 0 indicates that an optimal feasible solution was found.
    return result.status == 0

# Step 6 - predicate_order
def predicate_order(y, R):
    """
    Determine the smallest mask size required for a perceptron
    to represent a given Boolean predicate on R retina points.

    For each k from 0 through R:
        1. Generate all masks of size at most k.
        2. Evaluate these masks on every possible retina pattern.
        3. Check whether the resulting features can represent
           the given truth table using a perceptron.

    The first successful k is returned as the predicate's order.

    Args:
        y (array-like): Boolean truth table containing 2**R binary
                        answers, in the order returned by all_inputs(R).
        R (int): Number of points on the retina.

    Returns:
        int: The smallest mask size k that makes the predicate
             linearly separable.
    """
    # Validate the number of retina points.
    if not isinstance(R, (int, np.integer)) or isinstance(R, (bool, np.bool_)):
        raise ValueError("R must be a non-negative integer.")

    if R < 0:
        raise ValueError("R must be non-negative.")

    # Convert the truth table into a NumPy array.
    y = np.asarray(y)

    # Validate the truth table.
    if y.ndim != 1 or len(y) != 2**R:
        raise ValueError("y must contain exactly 2**R binary answers.")

    if not np.all((y == 0) | (y == 1)):
        raise ValueError("y must contain only binary labels (0 or 1).")

    # Generate all possible retina patterns in counting order.
    X = all_inputs(R)

    # Test increasing mask sizes, starting with the empty mask.
    for k in range(R + 1):

        # Generate every mask containing at most k retina points.
        masks = all_masks(R, k)

        # Evaluate the masks to construct the feature matrix.
        Phi = mask_features(X, masks)

        # Check whether a perceptron can represent the predicate.
        if is_separable(Phi, y):
            return int(k)

    # The full set of masks (k = R) can represent every Boolean
    # predicate. Reaching this point indicates an unexpected failure.
    raise RuntimeError(
        "No separable representation found, even with full-size masks."
    )

# Step 7 - parity_weights
def parity_weights(R):
    """
    Generate perceptron weights that compute parity on R retina points.

    The weights are aligned with the masks returned by all_masks(R, R).

    The empty mask receives weight -1.
    Every non-empty mask of size j receives weight -(-2)**j.

    These weights produce a weighted sum of +1 for odd parity
    and -1 for even parity.

    Args:
        R (int): Number of points on the retina.

    Returns:
        np.ndarray: Weight vector of dtype np.int64, with one
                    weight for each mask in all_masks(R, R).
    """
    # Generate all possible masks, including the empty mask.
    masks = all_masks(R, R)

    # Assign weights according to the size of each mask.
    weights = [
        -1 if len(mask) == 0 else -((-2) ** len(mask))
        for mask in masks
    ]

    # Return the weights as a NumPy int64 array.
    return np.array(weights, dtype=np.int64)

# Step 8 - is_connected
def is_connected(fig):
    """
    Check whether all active cells in a 2-D figure form one
    connected component using edge-based neighbourhoods.

    Two active cells are neighbours if they share an edge:
    up, down, left, or right. Diagonal neighbours are not
    considered connected.

    Args:
        fig (np.ndarray): A 2-D array containing binary values
                          (0 for off and 1 for on).

    Returns:
        bool: True if all active cells form exactly one connected
              component, False otherwise. An empty figure returns
              False.
    """
    # Convert the input into a NumPy array.
    fig = np.asarray(fig)

    # Ensure that the figure is two-dimensional.
    if fig.ndim != 2:
        raise ValueError("fig must be a 2-D array.")

    # Ensure that the figure contains only binary values.
    if not np.all((fig == 0) | (fig == 1)):
        raise ValueError("fig must contain only 0s and 1s.")

    rows, cols = fig.shape

    # Find all active cells.
    active_cells = np.argwhere(fig == 1)

    # An empty figure is not connected.
    if len(active_cells) == 0:
        return False

    # Initialize the visited matrix.
    visited = np.zeros((rows, cols), dtype=bool)

    # Start DFS from the first active cell.
    start = tuple(active_cells[0])
    stack = [start]
    visited[start] = True

    # Define the four edge-based movement directions.
    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    # Perform Depth-First Search.
    while stack:
        r, c = stack.pop()

        # Explore the four neighbouring cells.
        for dr, dc in directions:
            nr = r + dr
            nc = c + dc

            # Check whether the neighbouring cell is within bounds.
            if 0 <= nr < rows and 0 <= nc < cols:

                # Visit the cell only if it is active and unvisited.
                if fig[nr, nc] == 1 and not visited[nr, nc]:
                    visited[nr, nc] = True
                    stack.append((nr, nc))

    # The figure is connected if every active cell was visited.
    return bool(np.count_nonzero(visited) == len(active_cells))

# Step 9 - window_features
def window_features(figs, h, w):
    """
    Generate binary features from all possible h-by-w windows
    across a batch of 2-D figures.

    For each window position:
        1. Extract the window from every figure.
        2. Flatten each window into a row of h*w values.
        3. Find the distinct patterns using np.unique, which
           sorts the patterns lexicographically.
        4. Create one binary feature column for each distinct
           pattern, indicating which figures contain it.

    Window positions are visited row by row, from left to right.

    Args:
        figs (np.ndarray): Integer array of shape (n, H, W),
                           containing n binary figures.
        h (int): Number of rows in each window.
        w (int): Number of columns in each window.

    Returns:
        np.ndarray: Feature matrix of shape (n, total_columns)
                    with dtype np.int64.
    """
    # Convert the input into a NumPy array.
    figs = np.asarray(figs)

    # Validate the input dimensions.
    if figs.ndim != 3:
        raise ValueError("figs must be a 3-D array of shape (n, H, W).")

    if not np.all((figs == 0) | (figs == 1)):
        raise ValueError("figs must contain only binary values (0 or 1).")

    if not isinstance(h, (int, np.integer)) or isinstance(h, (bool, np.bool_)):
        raise ValueError("h must be a positive integer.")

    if not isinstance(w, (int, np.integer)) or isinstance(w, (bool, np.bool_)):
        raise ValueError("w must be a positive integer.")

    if h <= 0 or w <= 0:
        raise ValueError("h and w must be positive integers.")

    # Get the number of figures and their dimensions.
    n, H, W = figs.shape

    # Store the generated feature columns.
    columns = []

    # Visit every valid window position, row by row.
    for r in range(H - h + 1):
        for c in range(W - w + 1):

            # Extract the current window from every figure
            # and flatten it into a row of h*w values.
            views = figs[:, r:r + h, c:c + w].reshape(n, h * w)

            # Find all distinct patterns in sorted order.
            unique_patterns = np.unique(views, axis=0)

            # Create one binary feature for each distinct pattern.
            for pattern in unique_patterns:

                # A figure receives 1 if its window matches
                # the current pattern, and 0 otherwise.
                feature = np.all(views == pattern, axis=1)

                columns.append(feature.astype(np.int64))

    # Combine all feature columns into a single matrix.
    if columns:
        return np.column_stack(columns).astype(np.int64)

    # Handle cases where no valid window positions exist.
    return np.empty((n, 0), dtype=np.int64)

# Step 10 - threshold_layer
def threshold_layer(X, W, b):
    """
    Apply a layer of threshold units to a batch of input patterns.

    Each hidden unit uses its own weight vector and bias but
    receives the same input patterns.

    A unit activates when its weighted input plus bias is
    strictly greater than zero. Otherwise, it outputs zero.

    Args:
        X (np.ndarray): Input patterns of shape (n, R).
        W (np.ndarray): Hidden-unit weight matrix of shape (m, R).
                        Each row contains the weights of one unit.
        b (np.ndarray): Bias vector of shape (m,), containing
                        one bias for each hidden unit.

    Returns:
        np.ndarray: Binary activation matrix of shape (n, m),
                    with dtype np.int64.
    """
    # Convert inputs to NumPy arrays.
    X = np.asarray(X)
    W = np.asarray(W)
    b = np.asarray(b)

    # Validate input dimensions.
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if W.ndim != 2:
        raise ValueError("W must be a 2D array.")

    if b.ndim != 1:
        raise ValueError("b must be a 1D array.")

    # Ensure that the input and weight dimensions are compatible.
    if X.shape[1] != W.shape[1]:
        raise ValueError("X and W must have the same number of input features.")

    # Ensure that each hidden unit has exactly one bias.
    if W.shape[0] != b.shape[0]:
        raise ValueError("The number of biases must match the number of hidden units.")

    # Calculate the weighted sums and add the corresponding biases.
    weighted_sums = X @ W.T + b

    # Apply the threshold activation function.
    # A sum of exactly zero produces an output of zero.
    H = (weighted_sums > 0).astype(np.int64)

    return H

# Step 11 - parity_hidden_layer
def parity_hidden_layer(R):
    """
    Construct a hidden layer that transforms retina patterns
    into threshold features based on the number of active points.

    The layer contains R threshold units. Unit j (1-indexed)
    activates when at least j retina points are on.

    Every unit uses a weight of 1 for every input point.
    Its bias is 0.5 - j.

    Args:
        R (int): Number of points on the retina.

    Returns:
        tuple:
            W (np.ndarray): Weight matrix of shape (R, R),
                            with dtype np.float64.
            b (np.ndarray): Bias vector of shape (R,),
                            with dtype np.float64.
    """
    # Validate the number of retina points.
    if not isinstance(R, (int, np.integer)) or isinstance(R, (bool, np.bool_)):
        raise ValueError("R must be a non-negative integer.")

    if R < 0:
        raise ValueError("R must be non-negative.")

    # Each hidden unit assigns weight 1 to every input point.
    W = np.ones((R, R), dtype=np.float64)

    # Generate biases for units j = 1, 2, ..., R.
    # The bias of unit j is 0.5 - j.
    b = 0.5 - np.arange(1, R + 1, dtype=np.float64)

    return W, b

# Step 12 - train_two_layer
def train_two_layer(X, y, W, b, max_epochs=1000):
    """
    Train the output unit of a two-layer perceptron while keeping
    the hidden layer fixed.

    The hidden layer produces binary features using threshold units.
    A constant feature of 1 is prepended to these hidden features
    so that the output perceptron can learn its own threshold.

    Only the output-layer weights are updated during training.

    Args:
        X (np.ndarray): Input patterns of shape (n, R).
        y (array-like): Desired binary labels of length n.
        W (np.ndarray): Fixed hidden-layer weight matrix of shape (m, R).
        b (np.ndarray): Fixed hidden-layer bias vector of shape (m,).
        max_epochs (int): Maximum number of training passes.

    Returns:
        tuple:
            w (np.ndarray): Learned output weights. The first weight
                            corresponds to the constant feature, and
                            the remaining weights correspond to the
                            hidden units.
            mistakes (int): Total number of training mistakes.
            outcome (str): Training outcome: "converged", "cycle",
                           or "limit".
    """
    # Compute the fixed hidden-layer activations.
    H = threshold_layer(X, W, b)

    # Prepend a constant feature of 1 to provide a trainable
    # bias (threshold) for the output perceptron.
    Phi = np.column_stack((
        np.ones(X.shape[0], dtype=np.int64),
        H
    )).astype(np.int64)

    # Train only the output unit using the perceptron learning rule.
    return train_perceptron(Phi, y, max_epochs=max_epochs)


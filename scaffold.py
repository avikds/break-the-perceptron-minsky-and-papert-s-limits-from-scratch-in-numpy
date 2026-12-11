"""
Break the Perceptron: Minsky and Papert's Limits from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Break the Perceptron: Minsky and Papert's limits, checked in NumPy.

Story: a perceptron is one threshold unit over masks, each mask an AND of a few retina
points. [1] On predicates it can represent, the learning rule converges and its mistakes
stay under the bound of the convergence theorem. [2] XOR: a linear program proves that no
weights exist, and the learning rule returns to weights it has already had. [3] Parity:
its order equals the number of points, and with every mask the weights reach 2^R.
[4] Connectedness: four figures that no perceptron with windows narrower than the retina
can sort. [5] One hidden layer of threshold units repairs all three.
Runs in a few seconds on a CPU.
"""
import itertools
import numpy as np
from scipy.optimize import linprog


def all_inputs(R):
    """Every 0/1 pattern on a retina of R points: an int array of shape (2**R, R), rows in counting order."""
    return np.array(list(itertools.product([0, 1], repeat=R)), dtype=np.int64)


def switch_figures(L=7):
    """Four figures on a 5 x L retina: three bars, joined top-middle or middle-bottom at each end."""
    figs = np.zeros((4, 5, L), dtype=np.int64)
    figs[:, 0::2, :] = 1
    for i, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        figs[i, 1 + 2 * a, 0] = 1
        figs[i, 1 + 2 * b, L - 1] = 1
    return figs


def main():
    # ---- 1. What a perceptron can do ----
    print("[1] five points, masks of size <= 1: mistakes of the learning rule / bound of the convergence theorem")
    X = all_inputs(5)
    count = X.sum(axis=1)
    Phi = mask_features(X, all_masks(5, 1))
    for name, y, w_star in (("at least 3 on", count >= 3, [-5, 2, 2, 2, 2, 2]), ("at least 1 on", count >= 1, [-1, 2, 2, 2, 2, 2]),
                            ("all 5 on", count == 5, [-9, 2, 2, 2, 2, 2])):
        y = y.astype(int)
        w, mistakes, outcome = train_perceptron(Phi, y)
        print(f"    {name:<14} {outcome}, {mistakes:>2} mistakes, bound {mistake_bound(Phi, y, w_star):.0f}, order {predicate_order(y, 5)}")

    # ---- 2. XOR ----
    X2 = all_inputs(2)
    xor = np.array([0, 1, 1, 0])
    P1, P2 = mask_features(X2, all_masks(2, 1)), mask_features(X2, all_masks(2, 2))
    n_sep = sum(is_separable(P1, np.array(t)) for t in itertools.product([0, 1], repeat=4))
    w, mistakes, outcome = train_perceptron(P1, xor)
    print(f"\n[2] XOR, masks of size <= 1: weights exist: {is_separable(P1, xor)}; learning rule: {outcome} after {mistakes} mistakes")
    print(f"    {n_sep} of the 16 predicates of two points have weights")
    w, mistakes, outcome = train_perceptron(P2, xor)
    print(f"    with the mask (0, 1): weights exist: {is_separable(P2, xor)}; {outcome} after {mistakes} mistakes, weights {w.tolist()}")

    # ---- 3. Parity ----
    print("\n[3] parity on R points with masks: order, largest weight, mistakes of the learning rule with all 2^R masks")
    for R in range(2, 6):
        XR = all_inputs(R)
        y = XR.sum(axis=1) % 2
        full = mask_features(XR, all_masks(R, R))
        w_par = parity_weights(R)
        w, mistakes, outcome = train_perceptron(full, y, max_epochs=5000)
        lower = mask_features(XR, all_masks(R, R - 1))
        same_totals = bool(((2 * y - 1) @ lower == 0).all())
        print(f"    R = {R}: order {predicate_order(y, R)}, largest weight {int(np.abs(w_par).max()):>2}, {mistakes:>4} mistakes "
              f"(bound {mistake_bound(full, y, w_par):.0f}); odd and even totals equal on smaller masks: {same_totals}")

    # ---- 4. Connectedness ----
    L = 7
    figs = switch_figures(L)
    y = np.array([int(is_connected(f)) for f in figs])
    print("\n[4] four figures on a 5 x 7 retina")
    for r in range(5):
        print("    " + "   ".join("".join(".#"[v] for v in f[r]) for f in figs))
    print("    connected: " + ", ".join(str(bool(v)) for v in y))
    line = []
    for width in range(1, L + 1):
        F = window_features(figs, 5, width)
        tied = np.array_equal(F[0] + F[3], F[1] + F[2])
        line.append(f"{width}:{'no' if not is_separable(F, y) else 'yes'}{'' if not tied else '*'}")
    print("    window width : weights exist (* = figures 1 + 4 and 2 + 3 have equal feature totals)")
    print("    " + "  ".join(line))
    F = window_features(figs, 3, 3)
    print(f"    3 x 3 windows: {F.shape[1]} features, learning rule: {train_perceptron(F, y)[2]}")

    # ---- 5. One hidden layer of threshold units ----
    print("\n[5] one hidden layer of threshold units, output unit trained by the same rule")
    w, mistakes, outcome = train_two_layer(X2, xor, np.array([[1, 1], [1, 1]]), np.array([-0.5, -1.5]))
    print(f"    XOR with OR and AND units: {outcome} after {mistakes} mistakes, output weights {w.tolist()}")
    for R in (2, 5, 8):
        XR = all_inputs(R)
        w, mistakes, outcome = train_two_layer(XR, XR.sum(axis=1) % 2, *parity_hidden_layer(R))
        print(f"    parity, R = {R}: {R} hidden units, {outcome} after {mistakes} mistakes, largest weight {int(np.abs(w).max())} (masks: {2 ** R} of them, largest weight {2 ** R})")
    W = np.zeros((2, 5 * L))
    W[:, L] = 1
    W[:, 2 * L - 1] = 1
    w, mistakes, outcome = train_two_layer(figs.reshape(4, -1), y, W, np.array([-0.5, -1.5]))
    print(f"    the four figures, two units that each read one cell from both ends: {outcome} after {mistakes} mistakes")


if __name__ == "__main__":
    main()


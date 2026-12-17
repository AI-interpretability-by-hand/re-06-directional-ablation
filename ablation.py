"""Chapter 08. Follow a signed length through a two-coordinate archive."""

import argparse

import numpy as np

# Each row is a card. The columns flag a sealed file and a missing year.
H = np.array([[0., 0.], [1., 0.], [0., 1.]])


def direction(H):
    """Point from the complete card toward the mean of the two others."""
    d = H[1:].mean(0) - H[0]
    length = np.linalg.norm(d)
    if length == 0:
        raise ValueError("The two means coincide")
    return d / length


def ablate(H, r):
    """Subtract the component of each row along the unit direction r."""
    # A column of lengths gives each card its own copy of the scaled direction.
    return H - (H @ r)[:, None] * r


def solve(H):
    """Return the archive scores for rules A and B. Positive means abstain."""
    x, y = H.T
    return x + y - .5, (x - y)**2 - .5


def demo(case):
    # Estimate once on all three records. Only the batch being edited changes.
    r = direction(H)
    batch = {"pair": H[[1, 2]], "mixed": H[[1, 0]], "all": H}[case]
    print("lengths =", (batch @ r).round(4), flush=True)
    Z = ablate(batch, r)
    print("Z =", Z.round(4), sep="\n")
    P = np.eye(2) - np.outer(r, r)
    print("agrees with matrix =", np.allclose(Z, batch @ P.T))
    for label, X in (("before", batch), ("after", Z)):
        A, B = solve(X)
        print(label, "A =", A.round(2))
        print(label, "B =", B.round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=["pair", "mixed", "all"], default="all")
    demo(parser.parse_args().case)

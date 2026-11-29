
import numpy as np


def fit_circle(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        raise ValueError("At least 3 hits are required.")

    # Centre the coordinates for numerical stability
    x_mean = x.mean()
    y_mean = y.mean()

    u = x - x_mean
    v = y - y_mean

    # Construct the circle-fitting equations
    A = np.column_stack([
        2 * u,
        2 * v,
        np.ones(len(u))
    ])

    b = u**2 + v**2

    # Find the best-fitting circle
    solution, _, rank, _ = np.linalg.lstsq(
        A, b, rcond=None
    )

    if rank < 3:
        raise ValueError("Cannot determine a unique circle.")

    uc, vc, c = solution

    # Calculate centre and radius
    xc = uc + x_mean
    yc = vc + y_mean

    radius = np.sqrt(c + uc**2 + vc**2)

    # Calculate fitting error
    distances = np.hypot(x - xc, y - yc)

    rmse = np.sqrt(
        np.mean((distances - radius)**2)
    )

    return xc, yc, radius, rmse


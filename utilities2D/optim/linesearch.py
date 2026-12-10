"""Scalar and multi-dimensional fitting helpers used by the line searches."""
import numpy as np


def parabolic_fit_slope(J0, slope, alpha1, J1):
    """Vertex of the model J0 + slope*alpha + c*alpha^2 fixed by the free
    directional slope at alpha=0 and one probe (alpha1, J1).

    c = (J1 - J0 - alpha1*slope) / alpha1^2,  alpha* = -slope/(2c).

    Returns (alpha_star, ok). ok is False when the estimated curvature is
    not strictly positive (no convex minimum -- concave or flat data) or
    the vertex is not a finite positive step.
    """
    c = (J1 - J0 - alpha1 * slope) / (alpha1 * alpha1)
    if not np.isfinite(c) or c <= 0.0:
        return None, False
    alpha_star = -slope / (2.0 * c)
    if not np.isfinite(alpha_star) or alpha_star <= 0.0:
        return None, False
    return float(alpha_star), True


def parabolic_fit_3pt(J0, alpha1, J1, alpha2, J2):
    """Vertex of the parabola through (0, J0), (alpha1, J1), (alpha2, J2):

    alpha* = (alpha1^2 (J2-J0) - alpha2^2 (J1-J0))
             / (2 (alpha1 (J2-J0) - alpha2 (J1-J0)))

    Returns (alpha_star, ok). For 0 < alpha1 < alpha2 the denominator has
    the sign of the fitted curvature c, so ok is False exactly when the
    three points do not define a convex parabola (or the vertex is not
    finite). Symmetric in the probe order otherwise.
    """
    d1 = J1 - J0
    d2 = J2 - J0
    den = 2.0 * (alpha1 * d2 - alpha2 * d1)
    if not np.isfinite(den) or den <= 0.0:
        return None, False
    alpha_star = (alpha1 * alpha1 * d2 - alpha2 * alpha2 * d1) / den
    if not np.isfinite(alpha_star):
        return None, False
    return float(alpha_star), True


def sweep_argmin_and_convexity(alphas, Js):
    """Discrete argmin and local convexity flag of a sampled 1-D curve.

    alphas must be given in increasing order. Returns
    (alpha_star, convex): alpha_star is the sampled argmin; convex is 1
    when the parabola through the three samples bracketing that minimum
    exists with positive curvature (parabolic_fit_3pt ok), 0 when the
    minimum sits at an endpoint of the sweep (not bracketed) or the
    bracket is non-convex.
    """
    i = int(np.argmin(Js))
    alpha_star = float(alphas[i])
    if 0 < i < len(Js) - 1:
        a0 = alphas[i - 1]
        # Raw values: parabolic_fit_3pt differences J1-J0 internally.
        # Passing deltas would double-subtract and bias the convexity
        # flag toward True for any interior argmin (alpha_star itself
        # is unaffected, only the convex_* flags of alpha_convexity.txt).
        _, ok = parabolic_fit_3pt(Js[i - 1],
                                  alphas[i] - a0, Js[i],
                                  alphas[i + 1] - a0, Js[i + 1])
        return alpha_star, (1 if ok else 0)
    return alpha_star, 0


def quadratic_fit_nd(points, values):
    """Least-squares quadratic model q(a) = c + g.a + 1/2 a^T H a.

    points: (m, n) sample locations, values: (m,). Needs m >= (n+1)(n+2)/2
    points in general position. Returns (c, g, H)."""
    P = np.atleast_2d(np.asarray(points, dtype=np.float64))
    m, n = P.shape
    cols = [np.ones(m)] + [P[:, i] for i in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    cols += [0.5 * P[:, i] ** 2 if i == j else P[:, i] * P[:, j] for i, j in pairs]
    coef = np.linalg.lstsq(np.column_stack(cols), np.asarray(values, dtype=np.float64), rcond=None)[0]
    H = np.zeros((n, n))
    for (i, j), v in zip(pairs, coef[1 + n:]):
        H[i, j] = H[j, i] = v
    return coef[0], coef[1:1 + n], H


def composite_design(center, h):
    """Minimal quadratic design around center: center, center +- h_i e_i,
    center + h_i e_i + h_j e_j (i < j): (n+1)(n+2)/2 points."""
    c = np.asarray(center, dtype=np.float64)
    n = c.size
    pts = [c.copy()]
    for i in range(n):
        for s in (1.0, -1.0):
            p = c.copy(); p[i] += s * h[i]; pts.append(p)
    for i in range(n):
        for j in range(i + 1, n):
            p = c.copy(); p[i] += h[i]; p[j] += h[j]; pts.append(p)
    return np.array(pts)


def pr_plus_beta(g, g_prev):
    """Polak-Ribiere+ coefficient max(0, g.(g - g_prev) / g_prev.g_prev)."""
    den = float(np.dot(g_prev, g_prev))
    if den <= 0.0:
        return 0.0
    return max(0.0, float(np.dot(g, g - g_prev)) / den)

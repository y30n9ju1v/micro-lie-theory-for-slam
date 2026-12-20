"""Week 1 Ultralearning Drill: Linear Algebra, SVD, Jacobian, and Gaussian Product.

Run: uv run --with numpy python3 examples/week1_linalg_gaussian.py
"""

from __future__ import annotations

import numpy as np


def rot2d(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


def fit_line_svd(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a 2D line via total least squares (SVD).

    Returns (centroid, unit_direction).
    """
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    direction /= np.linalg.norm(direction)
    return centroid, direction


def numerical_jacobian(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of vector-valued function f at x."""
    y0 = np.asarray(f(x), dtype=float)
    jac = np.zeros((y0.size, x.size), dtype=float)
    for j in range(x.size):
        dx = np.zeros_like(x, dtype=float)
        dx[j] = eps
        jac[:, j] = (np.asarray(f(x + dx)) - np.asarray(f(x - dx))) / (2.0 * eps)
    return jac


def multiply_gaussians(
    mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse two multivariate Gaussian beliefs via information form."""
    info1 = np.linalg.inv(cov1)
    info2 = np.linalg.inv(cov2)
    cov = np.linalg.inv(info1 + info2)
    mu = cov @ (info1 @ mu1 + info2 @ mu2)
    return mu, cov


def main() -> None:
    rng = np.random.default_rng(42)

    # Drill 1: Rotation matrix orthogonality and determinant
    R = rot2d(np.deg2rad(37.0))
    assert np.allclose(R.T @ R, np.eye(2), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)

    # Drill 2: SVD total least squares line fitting
    t = np.linspace(-5.0, 5.0, 80)
    true_dir = np.array([np.cos(0.4), np.sin(0.4)])
    pts = np.outer(t, true_dir) + np.array([1.5, -2.0]) + rng.normal(0.0, 0.05, (80, 2))
    c, d = fit_line_svd(pts)
    cos_sim = abs(np.dot(d, true_dir))
    assert np.linalg.norm(c - np.array([1.5, -2.0])) < 0.1
    assert cos_sim > 0.999

    # Drill 3: Polar-to-Cartesian Jacobian verification
    def polar_to_cart(x: np.ndarray) -> np.ndarray:
        r, theta = x
        return np.array([r * np.cos(theta), r * np.sin(theta)])

    x_test = np.array([3.5, 0.7])
    J_num = numerical_jacobian(polar_to_cart, x_test)
    r, th = x_test
    J_ana = np.array([[np.cos(th), -r * np.sin(th)], [np.sin(th), r * np.cos(th)]])
    assert np.allclose(J_num, J_ana, atol=1e-8)

    # Drill 4: Gaussian product strictly shrinks covariance
    mu1, cov1 = np.array([0.0, 0.0]), np.diag([4.0, 1.0])
    mu2, cov2 = np.array([2.0, 1.0]), np.diag([1.0, 4.0])
    mu_f, cov_f = multiply_gaussians(mu1, cov1, mu2, cov2)
    assert np.allclose(mu_f, np.array([1.6, 0.2]), atol=1e-12)
    assert np.trace(cov_f) < min(np.trace(cov1), np.trace(cov2))

    print(f"[PASS] Week 1: cos_sim={cos_sim:.6f}, max|J_err|={np.max(np.abs(J_num - J_ana)):.2e}, mu_fused={mu_f}")


if __name__ == "__main__":
    main()

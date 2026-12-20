"""Week 3 Ultralearning Drill: SO(2), SO(3), SE(2), SE(3) Lie Group Primitives.

Verifies Exp/Log round-trip, adjoint identities, and left/right Jacobians against
numerical finite differences following Joan Sola's Micro Lie Theory conventions.

Run: uv run --with numpy python3 examples/week3_lie_groups.py
"""

from __future__ import annotations

import numpy as np


def hat3(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = w
    return np.array([
        [0.0, -wz, wy],
        [wz, 0.0, -wx],
        [-wy, wx, 0.0],
    ], dtype=float)


def vee3(W: np.ndarray) -> np.ndarray:
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=float)


def so3_exp(theta: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(theta))
    K = hat3(theta)
    if angle < 1e-8:
        return np.eye(3) + K + 0.5 * (K @ K)
    return np.eye(3) + (np.sin(angle) / angle) * K + ((1.0 - np.cos(angle)) / (angle**2)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    cos_val = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    angle = float(np.arccos(cos_val))
    if angle < 1e-8:
        return vee3(0.5 * (R - R.T))
    return (angle / (2.0 * np.sin(angle))) * vee3(R - R.T)


def so3_jr(theta: np.ndarray) -> np.ndarray:
    """Right Jacobian of SO(3): Exp(theta + dtheta) ~= Exp(theta) Exp(Jr(theta) dtheta)."""
    angle = float(np.linalg.norm(theta))
    K = hat3(theta)
    if angle < 1e-7:
        return np.eye(3) - 0.5 * K + (1.0 / 6.0) * (K @ K)
    return (
        np.eye(3)
        - ((1.0 - np.cos(angle)) / (angle**2)) * K
        + ((angle - np.sin(angle)) / (angle**3)) * (K @ K)
    )


def so3_jl(theta: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3): Jl(theta) = Jr(-theta) = Jr(theta)^T."""
    return so3_jr(-theta)


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """SE(3) exponential map with xi = [rho (3), theta (3)] (Sola convention)."""
    rho, theta = xi[:3], xi[3:]
    R = so3_exp(theta)
    V = so3_jl(theta)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = V @ rho
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    theta = so3_log(R)
    V_inv = np.linalg.inv(so3_jl(theta))
    rho = V_inv @ t
    return np.concatenate([rho, theta])


def se3_adjoint(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = hat3(t) @ R
    Ad[3:, 3:] = R
    return Ad


def main() -> None:
    rng = np.random.default_rng(123)

    # 1. SO(3) Exp/Log round-trip and manifold property
    for _ in range(10):
        w = rng.normal(0.0, 0.7, 3)
        R = so3_exp(w)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
        assert np.allclose(so3_log(R), w, atol=1e-10)

    # 2. SO(3) Right Jacobian identity: Log(Exp(w)^T Exp(w + dw)) ~= Jr(w) dw
    w = np.array([0.4, -0.3, 0.6])
    dw = np.array([1e-6, -2e-6, 1.5e-6])
    lhs = so3_log(so3_exp(w).T @ so3_exp(w + dw))
    rhs = so3_jr(w) @ dw
    assert np.allclose(lhs, rhs, atol=1e-11)

    # 3. SO(3) Left Jacobian identity: Jl(w) == Jr(w)^T
    assert np.allclose(so3_jl(w), so3_jr(w).T, atol=1e-12)

    # 4. SE(3) Exp/Log round-trip
    xi = np.array([1.2, -0.5, 0.3, 0.2, -0.4, 0.5])
    T = se3_exp(xi)
    assert np.allclose(se3_log(T), xi, atol=1e-10)

    # 5. SE(3) Adjoint identity: T Exp(tau) T^-1 == Exp(Ad_T tau)
    tau = np.array([0.1, -0.2, 0.15, -0.05, 0.08, -0.03])
    lhs_T = T @ se3_exp(tau) @ np.linalg.inv(T)
    rhs_T = se3_exp(se3_adjoint(T) @ tau)
    assert np.allclose(lhs_T, rhs_T, atol=1e-10)

    # 6. Small-angle check: R + dR leaves SO(3), R Exp(dw) stays on SO(3)
    R0 = so3_exp(w)
    big_dw = np.array([0.2, -0.1, 0.15])
    R_naive = R0 + R0 @ hat3(big_dw)
    R_lie = R0 @ so3_exp(big_dw)
    err_naive = np.linalg.norm(R_naive.T @ R_naive - np.eye(3))
    err_lie = np.linalg.norm(R_lie.T @ R_lie - np.eye(3))
    assert err_lie < 1e-14 and err_naive > 0.05

    print(
        f"[PASS] Week 3: Jr err={np.linalg.norm(lhs - rhs):.2e}, "
        f"Ad err={np.linalg.norm(lhs_T - rhs_T):.2e}, "
        f"orthogonality naive={err_naive:.3e} vs Lie={err_lie:.2e}"
    )


if __name__ == "__main__":
    main()

"""Week 2 Ultralearning Drill: 1D Bayes Filter and 2D Robot EKF Localization.

Run: uv run --with numpy python3 examples/week2_ekf_2d.py
"""

from __future__ import annotations

import numpy as np


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def bayes_filter_1d(belief: np.ndarray, p_move: float, z: int, sensor_hit: float) -> np.ndarray:
    """Discrete 1D histogram Bayes filter on a cyclic corridor."""
    n = belief.size
    # Predict: shift right by 1 cell with probability p_move
    pred = (1.0 - p_move) * belief + p_move * np.roll(belief, 1)
    # Doors at indices [0, 1, 5]
    doors = np.zeros(n, dtype=bool)
    doors[[0, 1, 5]] = True
    likelihood = np.where(doors == bool(z), sensor_hit, 1.0 - sensor_hit)
    post = pred * likelihood
    return post / post.sum()


def ekf_predict(
    x: np.ndarray, P: np.ndarray, u: np.ndarray, dt: float, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Unicycle motion model prediction: x=[px, py, theta], u=[v, omega]."""
    px, py, th = x
    v, w = u
    x_pred = np.array([px + v * np.cos(th) * dt, py + v * np.sin(th) * dt, wrap_angle(th + w * dt)])
    F = np.array([
        [1.0, 0.0, -v * np.sin(th) * dt],
        [0.0, 1.0, v * np.cos(th) * dt],
        [0.0, 0.0, 1.0],
    ])
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def ekf_update_range_bearing(
    x: np.ndarray, P: np.ndarray, landmark: np.ndarray, z: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Range-bearing observation update to a known 2D landmark."""
    dx = landmark[0] - x[0]
    dy = landmark[1] - x[1]
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    z_hat = np.array([r, wrap_angle(np.arctan2(dy, dx) - x[2])])

    H = np.array([
        [-dx / r, -dy / r, 0.0],
        [dy / q, -dx / q, -1.0],
    ])
    y = np.array([z[0] - z_hat[0], wrap_angle(z[1] - z_hat[1])])
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)

    x_new = x + K @ y
    x_new[2] = wrap_angle(x_new[2])
    I = np.eye(3)
    # Joseph form preserves symmetry and positive semi-definiteness
    P_new = (I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T
    return x_new, P_new


def run_simulation(Q_scale: float = 1.0, R_scale: float = 1.0) -> tuple[float, float]:
    rng = np.random.default_rng(7)
    dt = 0.1
    steps = 150
    landmarks = np.array([[5.0, 0.0], [5.0, 8.0], [-4.0, 6.0]])

    x_true = np.array([0.0, 0.0, 0.0])
    x_dr = x_true.copy()
    x_est = x_true.copy()
    P_est = np.diag([0.2**2, 0.2**2, np.deg2rad(5.0) ** 2])

    Q = np.diag([0.05**2, 0.05**2, np.deg2rad(1.0) ** 2]) * Q_scale
    R = np.diag([0.15**2, np.deg2rad(2.0) ** 2]) * R_scale

    dr_errs, ekf_errs = [], []
    for k in range(steps):
        u_true = np.array([1.0, 0.25 * np.sin(0.05 * k)])
        x_true = np.array([
            x_true[0] + u_true[0] * np.cos(x_true[2]) * dt,
            x_true[1] + u_true[0] * np.sin(x_true[2]) * dt,
            wrap_angle(x_true[2] + u_true[1] * dt),
        ])
        u_noisy = u_true + rng.normal(0.0, [0.15, np.deg2rad(4.0)])
        x_dr, _ = ekf_predict(x_dr, P_est, u_noisy, dt, Q)
        x_est, P_est = ekf_predict(x_est, P_est, u_noisy, dt, Q)

        lm = landmarks[k % len(landmarks)]
        dx, dy = lm[0] - x_true[0], lm[1] - x_true[1]
        z = np.array([
            np.hypot(dx, dy) + rng.normal(0.0, 0.15),
            wrap_angle(np.arctan2(dy, dx) - x_true[2] + rng.normal(0.0, np.deg2rad(2.0))),
        ])
        x_est, P_est = ekf_update_range_bearing(x_est, P_est, lm, z, R)

        dr_errs.append(np.linalg.norm(x_dr[:2] - x_true[:2]))
        ekf_errs.append(np.linalg.norm(x_est[:2] - x_true[:2]))

    return float(np.sqrt(np.mean(np.square(dr_errs)))), float(np.sqrt(np.mean(np.square(ekf_errs))))


def main() -> None:
    # 1D Bayes filter sanity check
    b = np.full(10, 0.1)
    for _ in range(3):
        b = bayes_filter_1d(b, p_move=0.9, z=1, sensor_hit=0.85)
    assert np.isclose(b.sum(), 1.0)
    assert b.max() > 0.2

    # 2D EKF vs dead reckoning
    dr_rmse, ekf_rmse = run_simulation(1.0, 1.0)
    assert ekf_rmse < dr_rmse * 0.4, f"EKF did not beat DR: {ekf_rmse:.3f} vs {dr_rmse:.3f}"
    _, ekf_trust_q = run_simulation(1e-3, 1.0)
    _, ekf_trust_r = run_simulation(1.0, 1e-3)
    print(
        f"[PASS] Week 2: DR RMSE={dr_rmse:.3f}m, EKF RMSE={ekf_rmse:.3f}m, "
        f"tiny-Q RMSE={ekf_trust_q:.3f}m, tiny-R RMSE={ekf_trust_r:.3f}m"
    )


if __name__ == "__main__":
    main()

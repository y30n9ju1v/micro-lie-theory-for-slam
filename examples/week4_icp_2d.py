"""Week 4 Ultralearning Drill: 2D Gauss-Newton ICP on SE(2) from Scratch.

Run: uv run --with numpy python3 examples/week4_icp_2d.py
"""

from __future__ import annotations

import numpy as np


def se2_from_vec(pose: np.ndarray) -> np.ndarray:
    tx, ty, th = pose
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [c, -s, tx],
        [s, c, ty],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def se2_exp(xi: np.ndarray) -> np.ndarray:
    """Exact SE(2) exponential map with xi = [rho_x, rho_y, theta]."""
    vx, vy, th = xi
    if abs(th) < 1e-8:
        V = np.eye(2) + 0.5 * np.array([[0.0, -th], [th, 0.0]])
    else:
        s, c = np.sin(th), np.cos(th)
        V = np.array([[s / th, -(1.0 - c) / th], [(1.0 - c) / th, s / th]])
    T = np.eye(3)
    T[:2, :2] = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    T[:2, 2] = V @ np.array([vx, vy])
    return T


def se2_transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return (T[:2, :2] @ pts.T).T + T[:2, 2]


def find_nearest_neighbors(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = src[:, None, :] - dst[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    idx = np.argmin(dists, axis=1)
    return idx, dists[np.arange(src.shape[0]), idx]


def gauss_newton_icp_2d(
    src: np.ndarray,
    dst: np.ndarray,
    init_pose: np.ndarray | None = None,
    max_iters: int = 25,
    max_dist: float = 2.0,
) -> tuple[np.ndarray, list[float]]:
    """Point-to-point 2D ICP using left-perturbation Gauss-Newton updates on SE(2)."""
    T = se2_from_vec(np.zeros(3) if init_pose is None else init_pose)
    history: list[float] = []

    for _ in range(max_iters):
        p_world = se2_transform(T, src)
        nn_idx, dists = find_nearest_neighbors(p_world, dst)
        mask = dists < max_dist
        if mask.sum() < 3:
            break

        H = np.zeros((3, 3), dtype=float)
        b = np.zeros(3, dtype=float)
        total_err = 0.0

        for p, q in zip(p_world[mask], dst[nn_idx[mask]]):
            # Residual r = p_world - q; left perturbation dp ~= [dtx, dty, dtheta] -> [I, hat(p)]
            r = p - q
            J = np.array([
                [1.0, 0.0, -p[1]],
                [0.0, 1.0, p[0]],
            ], dtype=float)
            H += J.T @ J
            b += J.T @ r
            total_err += float(r @ r)

        history.append(total_err / mask.sum())
        step = -np.linalg.solve(H + 1e-6 * np.eye(3), b)
        # Update pose on SE(2) manifold via exact left exponential map
        T = se2_exp(step) @ T
        if np.linalg.norm(step) < 1e-6:
            break

    return T, history


def main() -> None:
    rng = np.random.default_rng(2026)

    # Rich 2D feature point cloud (non-degenerate in both translation and rotation)
    dst = rng.uniform(-3.0, 3.0, (60, 2))

    true_pose = np.array([0.8, -0.5, np.deg2rad(18.0)])
    T_true = se2_from_vec(true_pose)
    T_true_inv = np.linalg.inv(T_true)
    # src is observed in the moved robot frame (plus 1 cm sensor noise)
    src = se2_transform(T_true_inv, dst) + rng.normal(0.0, 0.01, dst.shape)

    # 1) Rough odometry prior -> converges to sub-millimeter accuracy
    init_pose = np.array([0.55, -0.35, np.deg2rad(10.0)])
    T_est, hist = gauss_newton_icp_2d(src, dst, init_pose=init_pose, max_iters=60)
    t_err = float(np.linalg.norm(T_est[:2, 2] - T_true[:2, 2]))
    th_true = np.arctan2(T_true[1, 0], T_true[0, 0])
    th_est = np.arctan2(T_est[1, 0], T_est[0, 0])
    th_err_deg = float(np.rad2deg(abs((th_est - th_true + np.pi) % (2.0 * np.pi) - np.pi)))

    # 2) Naive zero initialization -> trapped in a local minimum (classic SLAM failure mode)
    T_zero, _ = gauss_newton_icp_2d(src, dst, init_pose=np.zeros(3), max_iters=60)
    t_err_zero = float(np.linalg.norm(T_zero[:2, 2] - T_true[:2, 2]))

    assert t_err < 0.01, f"Translation error too high: {t_err:.4f}"
    assert th_err_deg < 0.5, f"Rotation error too high: {th_err_deg:.3f} deg"
    assert hist[-1] < hist[0] * 0.01
    assert t_err_zero > 0.2

    print(
        f"[PASS] Week 4: iters={len(hist)}, mse {hist[0]:.4f} -> {hist[-1]:.6f}, "
        f"odom_init t_err={t_err:.4f}m ({th_err_deg:.3f} deg) vs zero_init t_err={t_err_zero:.4f}m"
    )


if __name__ == "__main__":
    main()

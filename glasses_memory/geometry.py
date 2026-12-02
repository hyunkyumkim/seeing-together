"""Tag geometry. Map frame: x, y on the floor (Go2 map), z up, meters.

Tag frame (OpenCV / aruco convention used in pose-test): x to the viewer's right,
y up, z out of the tag toward the viewer. Corner order TL, TR, BR, BL.

An anchor tag hangs vertically. ``yaw_deg`` is the direction its face points in
the map (the side a person reads it from).
"""

import math

import cv2
import numpy as np


def tag_corners(size_m):
    s = size_m / 2.0
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)


def anchor_rotation(yaw_deg):
    """Columns are the tag's x, y, z axes expressed in the map frame."""
    p = math.radians(yaw_deg)
    x_axis = np.array([-math.sin(p), math.cos(p), 0.0])
    y_axis = np.array([0.0, 0.0, 1.0])
    z_axis = np.array([math.cos(p), math.sin(p), 0.0])
    return np.column_stack([x_axis, y_axis, z_axis])


def anchor_corners_map(center_xyz, yaw_deg, size_m):
    R = anchor_rotation(yaw_deg)
    return (R @ tag_corners(size_m).T).T + np.asarray(center_xyz, dtype=np.float64)


def solve_camera_pose(obj_pts_map, img_pts, K, dist):
    """Camera pose from anchor corners. Returns (R, t, all_solutions, errors) with x_cam = R x_map + t.

    Anchors on one board are coplanar, so IPPE gives two solutions (the tilt ambiguity
    seen in pose-test). We keep both: the lower reprojection error is used now, and a
    gravity check from the IMU can choose between them later.
    """
    obj = np.asarray(obj_pts_map, dtype=np.float64)
    img = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    centered = obj - obj.mean(axis=0)
    planar = np.linalg.svd(centered, compute_uv=False)[-1] < 1e-6
    flag = cv2.SOLVEPNP_IPPE if planar else cv2.SOLVEPNP_SQPNP
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=flag)
    if n == 0:
        return None
    sols = []
    for rv, tv in zip(rvecs, tvecs):
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, rv, tv)
        R, _ = cv2.Rodrigues(rv)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        sols.append((R, tv.reshape(3), err))
    sols.sort(key=lambda s: s[2])
    R, t, _ = sols[0]
    return R, t, sols


MAP_UP = np.array([0.0, 0.0, 1.0])


def _rot(axis, ang):
    return cv2.Rodrigues(np.asarray(axis, dtype=np.float64) * ang)[0]


def _align(u_from, u_to):
    """Smallest rotation taking unit vector u_from to u_to."""
    u_from, u_to = u_from / np.linalg.norm(u_from), u_to / np.linalg.norm(u_to)
    v, c = np.cross(u_from, u_to), float(np.dot(u_from, u_to))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else _rot([1, 0, 0], math.pi)
    return _rot(v / np.linalg.norm(v), math.atan2(np.linalg.norm(v), c))


def up_angle_deg(R, up_cam):
    """Angle between the map's up axis seen by pose R and the measured up direction (camera frame)."""
    a, b = R @ MAP_UP, up_cam / np.linalg.norm(up_cam)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def gravity_pose(obj_pts_map, img_pts, K, dist, up_cam, sols, iters=30):
    """IMU fix: camera tilt (pitch, roll) from gravity; solve only heading and position.

    up_cam: map up (opposite to gravity) in the camera frame, from the IMU.
    sols: PnP solutions from solve_camera_pose; the one whose up axis agrees with
    gravity is the starting point. R = R0 * rot(z, psi) with R0 @ z = up_cam.
    Returns (R, t, reproj_err) with x_cam = R x_map + t.
    """
    obj = np.asarray(obj_pts_map, dtype=np.float64)
    img = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    up_cam = np.asarray(up_cam, dtype=np.float64) / np.linalg.norm(up_cam)
    R_init, t_init, _ = min(sols, key=lambda s: up_angle_deg(s[0], up_cam))
    R0 = _align(MAP_UP, up_cam)
    Rr = R0.T @ R_init                                   # ~ rotation about z by psi
    x = np.array([math.atan2(Rr[1, 0] - Rr[0, 1], Rr[0, 0] + Rr[1, 1]), *t_init], dtype=np.float64)

    def resid(x):
        R = R0 @ _rot(MAP_UP, x[0])
        proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], x[1:], K, dist)
        return (proj.reshape(-1, 2) - img).ravel()

    lam = 1e-3                                           # Levenberg-Marquardt: only accept steps that help
    r = resid(x)
    cost = float(r @ r)
    for _ in range(iters):
        J = np.empty((r.size, 4))
        for i, h in enumerate((1e-4, 1e-5, 1e-5, 1e-5)):
            dx = np.zeros(4)
            dx[i] = h
            J[:, i] = (resid(x + dx) - r) / h
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -J.T @ r)
        r_new = resid(x + step)
        c_new = float(r_new @ r_new)
        if np.isfinite(c_new) and c_new < cost:
            x, r, cost, lam = x + step, r_new, c_new, lam * 0.3
            if np.abs(step).max() < 1e-7:
                break
        else:
            lam *= 10
            if lam > 1e6:
                break
    r = resid(x).reshape(-1, 2)
    return R0 @ _rot(MAP_UP, x[0]), x[1:].copy(), float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))


def tag_position_camera(corners_px, size_m, K, dist):
    """Center of a tag in the camera frame (meters), from its 4 corners."""
    ok, rv, tv = cv2.solvePnP(tag_corners(size_m), np.asarray(corners_px, dtype=np.float64).reshape(4, 2),
                              K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return tv.reshape(3) if ok else None


def camera_to_map(p_cam, R, t):
    return R.T @ (np.asarray(p_cam) - t)


def camera_center_map(R, t):
    return -R.T @ t

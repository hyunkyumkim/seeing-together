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


def tag_position_camera(corners_px, size_m, K, dist):
    """Center of a tag in the camera frame (meters), from its 4 corners."""
    ok, rv, tv = cv2.solvePnP(tag_corners(size_m), np.asarray(corners_px, dtype=np.float64).reshape(4, 2),
                              K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return tv.reshape(3) if ok else None


def camera_to_map(p_cam, R, t):
    return R.T @ (np.asarray(p_cam) - t)


def camera_center_map(R, t):
    return -R.T @ t

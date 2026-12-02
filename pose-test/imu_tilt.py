"""IMU tilt correction for the two-tag board: sync check, IMU-to-camera axes, with/without comparison.

Input: poses_imu/ from imu_grab.py. Board as in tag_pose.py (left tag, right tag, upright wall; IDs via --ids).

Why: head-on and far away, the two-tag PnP has two almost equally good solutions that differ in tilt
(the board leaning forward or backward). Plain PnP keeps the lowest reprojection error and sometimes
picks the wrong one (23-108 cm errors at 2-3 m in pose-test). The wall is vertical, so the board's
"up" axis must agree with gravity from the IMU. With IMU, keep the solution whose up axis agrees.

Steps:
  1. sync  : frame time vs IMU sample time (dt), and the lag of the gravity signal while nodding
  2. axes  : rotation R_ci (IMU device axes -> camera axes) from clear near frames (Kabsch)
  3. eval  : head-on 100/200/300 cm, position error for three estimates:
             plain    = lowest reprojection error (what pose-test and glasses_memory use now)
             IMU pick = of the PnP solutions, the one whose up axis is closest to gravity
             IMU fix  = tilt (pitch, roll) taken from gravity; only heading and position solved

Usage:  python imu_tilt.py --tag-mm 150 --spacing-cm 20            (board with tags 0 and 1)
        python imu_tilt.py --tag-mm 150 --spacing-cm 20 --ids 2 3   (board with tags 2 and 3)
Outputs: imu_axes.json, imu_frames.csv, imu_summary.csv
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

import cv2
import numpy as np

UP = np.array([0.0, 1.0, 0.0])   # board y axis = up (the wall is vertical)


def load(folder):
    rows = list(csv.DictReader(open(os.path.join(folder, "imu.csv"))))
    for r in rows:
        r["g"] = np.array([float(r["gx"]), float(r["gy"]), float(r["gz"])])
        r["cap_ns"], r["imu_ns"] = int(r["cap_ns"]), int(r["imu_ns"])
    return rows


def angle(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class Board:
    def __init__(self, cam, tag_m, spacing_m, left=0, right=1):
        self.left, self.right = left, right
        self.K, self.dist = np.array(cam["K"]), np.array(cam["dist"])
        s, S = tag_m, spacing_m
        sq = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]])
        self.obj = np.vstack([sq + [-S / 2, 0, 0], sq + [S / 2, 0, 0]])
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))

    def solutions(self, gray):
        """All PnP solutions for the 8 corners, refined, sorted by reprojection error: [(R, t, err)]."""
        corners, ids, _ = self.det.detectMarkers(gray)
        found = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}
        if self.left not in found or self.right not in found:
            return []
        img = np.vstack([found[self.left], found[self.right]]).astype(np.float64)
        self.last_img = img
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(self.obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        out = []
        for rv, tv in zip(rvecs, tvecs):
            rv, tv = cv2.solvePnPRefineLM(self.obj, img, self.K, self.dist, rv, tv)
            proj, _ = cv2.projectPoints(self.obj, rv, tv, self.K, self.dist)
            err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
            R = cv2.Rodrigues(rv)[0]
            # refinement can pull both IPPE solutions to the same pose: keep distinct ones only
            if all(angle(R @ UP, o[0] @ UP) > 1.0 or np.linalg.norm(tv.reshape(3) - o[1]) > 0.01 for o in out):
                out.append((R, tv.reshape(3), err))
        return sorted(out, key=lambda x: x[2])


def rot_about(axis, ang):
    return cv2.Rodrigues(np.asarray(axis, float) * ang)[0]


def align(u_from, u_to):
    """Smallest rotation taking unit vector u_from to u_to."""
    u_from, u_to = u_from / np.linalg.norm(u_from), u_to / np.linalg.norm(u_to)
    v, c = np.cross(u_from, u_to), float(np.dot(u_from, u_to))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else rot_about([1, 0, 0], math.pi)
    return rot_about(v / np.linalg.norm(v), math.atan2(np.linalg.norm(v), c))


def gravity_pnp(board, img, up_cam, R_init, t_init, iters=30):
    """PnP with tilt fixed by gravity: R = R0 * rot(UP, psi), solve psi and t (4 unknowns, Gauss-Newton)."""
    R0 = align(UP, up_cam)
    Rr = R0.T @ R_init                       # start psi from the plain solution's heading
    psi = math.atan2(Rr[0, 2] - Rr[2, 0], Rr[0, 0] + Rr[2, 2])
    x = np.array([psi, *t_init], float)

    def resid(x):
        R = R0 @ rot_about(UP, x[0])
        proj, _ = cv2.projectPoints(board.obj, cv2.Rodrigues(R)[0], x[1:], board.K, board.dist)
        return (proj.reshape(-1, 2) - img).ravel()
    for _ in range(iters):
        r = resid(x)
        J = np.empty((r.size, 4))
        for i, h in enumerate((1e-4, 1e-5, 1e-5, 1e-5)):
            dx = np.zeros(4); dx[i] = h
            J[:, i] = (resid(x + dx) - r) / h
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        x += step
        if np.abs(step).max() < 1e-7:
            break
    R = R0 @ rot_about(UP, x[0])
    return R, x[1:], float(np.sqrt(np.mean(resid(x).reshape(-1, 2) ** 2 @ np.ones(2))))


def kabsch(a, b):
    """R minimizing sum |R a_i - b_i|^2 (rows of a, b are unit vectors)."""
    H = a.T @ b
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="camera.json")
    ap.add_argument("--poses", default="poses_imu")
    ap.add_argument("--tag-mm", type=float, required=True)
    ap.add_argument("--spacing-cm", type=float, required=True)
    ap.add_argument("--ids", type=int, nargs=2, default=[0, 1], metavar=("LEFT", "RIGHT"),
                    help="tag IDs on the board, left then right (default 0 1)")
    ap.add_argument("--lens-above-cm", type=float, default=0.0,
                    help="lens height minus tag-center height for the head-on items (default 0 = same height)")
    args = ap.parse_args()
    board = Board(json.load(open(args.camera)), args.tag_mm / 1000, args.spacing_cm / 100, *args.ids)

    data = {}
    for folder in sorted(glob.glob(os.path.join(args.poses, "*"))):
        if not os.path.exists(os.path.join(folder, "imu.csv")):
            continue
        rows = load(folder)
        for r in rows:
            r["sols"] = board.solutions(cv2.imread(os.path.join(folder, r["file"]), cv2.IMREAD_GRAYSCALE))
            r["img"] = board.last_img if r["sols"] else None
        data[os.path.basename(folder)] = rows
    if not data:
        raise SystemExit(f"no folders with imu.csv under {args.poses}/")

    # 1a. timestamps
    dts = [(r["imu_ns"] - r["cap_ns"]) / 1e6 for rows in data.values() for r in rows]
    print(f"[sync] IMU sample time - frame time: median {np.median(dts):+.1f} ms, "
          f"95% within {np.percentile(np.abs(dts), 95):.1f} ms  (n={len(dts)})")

    # 2. axes: clear frames only (one solution, or the second one much worse)
    a, b = [], []
    for name, rows in data.items():
        if not (name.startswith("axis_") or name == "sync_nod" or name.startswith("d100_")):
            continue
        for r in rows:
            s = r["sols"]
            if s and (len(s) == 1 or s[1][2] > 3 * max(s[0][2], 0.05)) and s[0][2] < 2.0:
                if name == "sync_nod":
                    continue   # moving; used only for the lag
                a.append(r["g"] / np.linalg.norm(r["g"]))
                b.append(s[0][0] @ UP)
    if len(a) < 10:
        raise SystemExit(f"[axes] only {len(a)} clear frames; record the axis_* items closer to the board")
    R_ci = kabsch(np.array(a), np.array(b))
    res = [angle(R_ci @ x, y) for x, y in zip(a, b)]
    spread = max(angle(x, y) for x in b for y in b)
    print(f"[axes] {len(a)} frames, head-pose spread {spread:.0f} deg, fit residual median {np.median(res):.2f} deg, "
          f"95% {np.percentile(res, 95):.2f} deg")
    if spread < 20:
        print("[axes] WARNING: head poses too similar; tilt more (down/up/left/right) for a reliable fit")
    json.dump({"R_imu_to_cam": R_ci.round(6).tolist(), "frames": len(a),
               "residual_deg_median": round(float(np.median(res)), 3)}, open("imu_axes.json", "w"), indent=1)

    # 1b. lag while nodding: tilt residual vs tilt rate (residual = -lag * rate)
    nod = [r for r in data.get("sync_nod", []) if r["sols"]]
    if len(nod) > 20:
        t = np.array([r["cap_ns"] for r in nod]) / 1e9
        pnp = np.array([math.degrees(math.atan2((r["sols"][0][0] @ UP)[2], -(r["sols"][0][0] @ UP)[1])) for r in nod])
        imu = np.array([math.degrees(math.atan2((R_ci @ r["g"])[2], -(R_ci @ r["g"])[1])) for r in nod])
        rate = np.gradient(pnp, t)
        resid = imu - pnp
        m = np.abs(rate) > 5
        lag = -float(np.sum(resid[m] * rate[m]) / np.sum(rate[m] ** 2)) if m.sum() > 5 else float("nan")
        print(f"[sync] nod: tilt range {pnp.max() - pnp.min():.0f} deg, IMU lags the camera by about {lag * 1000:.0f} ms, "
              f"residual while moving {np.sqrt(np.mean(resid[m] ** 2)) if m.any() else float('nan'):.1f} deg rms")

    # 3. head-on: without IMU (lowest error) vs with IMU (up axis closest to gravity)
    out = []
    for name, rows in data.items():
        mm = re.match(r"d(\d+)_a(-?\d+)_r(\d+)$", name)
        if not mm:
            continue
        d, a_deg = int(mm[1]) / 100, int(mm[2])
        h = args.lens_above_cm / 100
        flat = d                                      # d = floor distance from the wall
        gt = np.array([flat * math.sin(math.radians(a_deg)), h, flat * math.cos(math.radians(a_deg))])
        for r in rows:
            s = r["sols"]
            if not s:
                out.append({"pos": name, "d_cm": int(mm[1]), "file": r["file"], "detected": 0})
                continue
            up_imu = R_ci @ r["g"]
            k = min(range(len(s)), key=lambda i: angle(s[i][0] @ UP, up_imu))
            row = {"pos": name, "d_cm": int(mm[1]), "file": r["file"], "detected": 1, "n_sol": len(s),
                   "chose_other": int(k != 0)}
            fixed = gravity_pnp(board, r["img"], up_imu / np.linalg.norm(up_imu), s[k][0], s[k][1])
            for tag, (R, tv, err) in (("plain", s[0]), ("imu", s[k]), ("imufix", fixed)):
                p = -R.T @ tv
                row[f"{tag}_err_cm"] = round(float(np.linalg.norm(p - gt)) * 100, 2)
                row[f"{tag}_tilt_vs_gravity_deg"] = round(angle(R @ UP, up_imu), 2)
                row[f"{tag}_reproj_px"] = round(err, 3)
            out.append(row)
    if not out:
        print("[eval] no d<cm>_a0_r<k> folders")
        return
    keys = sorted({k for r in out for k in r}, key=lambda k: list(out[-1]).index(k) if k in out[-1] else 99)
    with open("imu_frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(out)
    groups = defaultdict(list)
    for r in out:
        groups[r["d_cm"]].append(r)
    summary = []
    print("[eval] plain = lowest reprojection error; IMU pick = solution closest to gravity; IMU fix = tilt fixed by gravity")
    print(f"[eval] {'dist':>6} {'n':>4} {'det':>5} | {'plain err cm':>14} {'max':>6} | {'IMU pick cm':>14} {'max':>6} |"
          f" {'IMU fix cm':>14} {'max':>6} | {'pick changed':>12}")
    for d, rs in sorted(groups.items()):
        ok = [r for r in rs if r["detected"]]
        if not ok:
            print(f"[eval] {d:>5}cm {len(rs):>4} {0:>5.2f} | no detections")
            continue
        p = np.array([r["plain_err_cm"] for r in ok])
        q = np.array([r["imu_err_cm"] for r in ok])
        f = np.array([r["imufix_err_cm"] for r in ok])
        ch = sum(r["chose_other"] for r in ok)
        summary.append({"d_cm": d, "frames": len(rs), "detected": len(ok),
                        "plain_err_cm_mean": round(p.mean(), 2), "plain_err_cm_sd": round(p.std(), 2),
                        "plain_err_cm_max": round(p.max(), 2), "imu_err_cm_mean": round(q.mean(), 2),
                        "imu_err_cm_sd": round(q.std(), 2), "imu_err_cm_max": round(q.max(), 2),
                        "imufix_err_cm_mean": round(f.mean(), 2), "imufix_err_cm_sd": round(f.std(), 2),
                        "imufix_err_cm_max": round(f.max(), 2), "imu_changed_frames": ch})
        print(f"[eval] {d:>5}cm {len(rs):>4} {len(ok) / len(rs):>5.2f} | {p.mean():>7.1f}±{p.std():<6.1f} {p.max():>6.1f} |"
              f" {q.mean():>7.1f}±{q.std():<6.1f} {q.max():>6.1f} | {f.mean():>7.1f}±{f.std():<6.1f} {f.max():>6.1f} |"
              f" {ch:>6}/{len(ok)}")
    with open("imu_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("wrote imu_axes.json, imu_frames.csv, imu_summary.csv")


if __name__ == "__main__":
    main()

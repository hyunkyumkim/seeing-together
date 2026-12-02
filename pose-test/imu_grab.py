"""Record frames + IMU gravity from the glasses for the IMU tilt test (pairs with FrameStreamActivity, imu=1).

Same board as grab.py: tag 0 (left), tag 1 (right), 15 cm, centers 20 cm apart, upright on a wall.
Each item saves --frames frames to poses_imu/<label>/frame_##.jpg and poses_imu/<label>/imu.csv.

  1. sync_nod   : about 70 cm from the board, nod your head slowly up and down while it records (150 frames)
  2. axis_*     : about 70 cm from the board, hold each head pose still, then press g
  3. d<cm>_a0_r<k>: head-on at 100 / 200 / 300 cm (lens at tag height), 3 repeats, as in grab.py

Keys: g = grab, n = skip, b = back, q = quit.   Mouse on the window: left click = grab, right click = skip.
Hands-free:  python imu_grab.py --auto
  After each item you get --wait seconds to move (beeps count down). Then, as soon as both tags are
  in view for 1 s, it beeps once and records; two beeps = item saved. So: walk to the next mark,
  look at the board, keep still until the double beep.
Usage: python imu_grab.py            (options: --port 5006 --rotate cw --frames 20 --repeats 3 --auto --wait 8)
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stream-test"))
from stream_receiver import Receiver  # noqa: E402

try:
    import winsound

    def beep(n=1, hz=1200):
        for _ in range(n):
            winsound.Beep(hz, 120)
except ImportError:
    def beep(n=1, hz=1200):
        print("\a" * n, end="", flush=True)

ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}
AXIS = [
    ("axis_front", "look straight at the board"),
    ("axis_down", "tilt head DOWN about 20 deg (board still in view)"),
    ("axis_up", "tilt head UP about 20 deg"),
    ("axis_left", "tilt head toward LEFT shoulder about 20 deg"),
    ("axis_right", "tilt head toward RIGHT shoulder about 20 deg"),
    ("axis_down_left", "DOWN + toward LEFT shoulder"),
    ("axis_up_right", "UP + toward RIGHT shoulder"),
]


def items(repeats):
    out = [("sync_nod", "70 cm: press g, then nod slowly up/down until it finishes", 150)]
    out += [(label, f"70 cm: {text}", None) for label, text in AXIS]
    out += [(f"d{d}_a0_r{r}", f"head-on {d} cm (lens at tag height), repeat {r}", None)
            for d in (100, 200, 300) for r in range(1, repeats + 1)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5006)
    ap.add_argument("--rotate", choices=["cw", "ccw", "180", "none"], default="cw")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="poses_imu")
    ap.add_argument("--auto", action="store_true", help="hands-free: start each item by itself (see above)")
    ap.add_argument("--wait", type=float, default=8.0, help="seconds to move between items in --auto")
    ap.add_argument("--tags", type=int, nargs=2, default=None, metavar=("LEFT", "RIGHT"),
                    help="board tag IDs for --auto (default: any two tags)")
    args = ap.parse_args()
    clicks = []
    cv2.namedWindow("imu_grab")
    cv2.setMouseCallback("imu_grab", lambda ev, x, y, f, p: clicks.append(
        "g" if ev == cv2.EVENT_LBUTTONDOWN else "n" if ev == cv2.EVENT_RBUTTONDOWN else None))
    ready_at = time.time() + args.wait       # --auto: no recording before this
    seen_since = None
    last_count = None

    rx = Receiver(args.port)
    rx.start()
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
    todo = items(args.repeats)
    idx, grabbing, writer, fh, saved, need, last_seq = 0, None, None, None, 0, 0, None
    while True:
        with rx.lock:
            latest, imu = rx.latest, rx.latest_imu
        if latest is None or latest[0] == last_seq:
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break
            continue
        last_seq = latest[0]
        frame = cv2.imdecode(np.frombuffer(latest[2], np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        if args.rotate in ROT:
            frame = cv2.rotate(frame, ROT[args.rotate])
        imu_ok = imu is not None and imu[0] == latest[0] and imu[1] != -1
        if grabbing and imu_ok:
            cv2.imwrite(os.path.join(grabbing, f"frame_{saved:03d}.jpg"), frame)
            writer.writerow([f"frame_{saved:03d}.jpg", latest[0], latest[3], imu[1], *imu[2:]])
            saved += 1
            if saved >= need:
                fh.close()
                print(f"saved {saved} frames to {grabbing}")
                grabbing, idx = None, idx + 1
                beep(2, 1500)
                ready_at, seen_since = time.time() + args.wait, None

        view = frame.copy()
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(view, corners, ids)
        seen = [] if ids is None else sorted(ids.flatten().tolist())
        if imu_ok:
            g = np.array(imu[2:])
            line2 = f"g=({g[0]:+.2f},{g[1]:+.2f},{g[2]:+.2f}) |g|={np.linalg.norm(g):.2f}  dt={(imu[1] - latest[3]) / 1e6:+.1f} ms"
        else:
            line2 = "NO IMU (start the app with --ei imu 1)"
        if idx >= len(todo):
            line1 = "all done   q=quit"
        else:
            label, text, n = todo[idx]
            if grabbing:
                state = f"saving {saved}/{need}"
            elif args.auto:
                left = ready_at - time.time()
                state = f"AUTO: move now, {left:.0f} s" if left > 0 else "AUTO: look at the board and keep still"
            else:
                state = "g/left click=grab n/right click=skip b=back q=quit"
            line1 = f"[{idx + 1}/{len(todo)}] {text}   tags {seen}   {state}"
        cv2.putText(view, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
        cv2.putText(view, line2, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 160, 0) if imu_ok else (0, 0, 255), 1)
        cv2.imshow("imu_grab", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        click = clicks.pop(0) if clicks else None
        if click:
            key = ord(click)
        if args.auto and not grabbing and idx < len(todo):
            now = time.time()
            left = ready_at - now
            if left > 0:
                if last_count != int(left) and int(left) < 3:
                    beep(1, 800)               # last 3 seconds of moving time
                last_count = int(left)
            else:
                want = set(args.tags) if args.tags else None
                board_ok = (want <= set(seen)) if want else len(seen) >= 2
                if board_ok and imu_ok:
                    seen_since = seen_since or now
                    if now - seen_since >= 1.0:
                        key = ord("g")
                        beep(1, 1200)
                else:
                    seen_since = None
        if not grabbing and idx < len(todo):
            if key == ord("g"):
                label, _, n = todo[idx]
                grabbing = os.path.join(args.out, label)
                os.makedirs(grabbing, exist_ok=True)
                fh = open(os.path.join(grabbing, "imu.csv"), "w", newline="")
                writer = csv.writer(fh)
                writer.writerow(["file", "seq", "cap_ns", "imu_ns", "gx", "gy", "gz"])
                saved, need = 0, n or args.frames
            elif key == ord("n"):
                idx += 1
            elif key == ord("b") and idx > 0:
                idx -= 1
    if fh and not fh.closed:
        fh.close()
    rx.stop = True
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

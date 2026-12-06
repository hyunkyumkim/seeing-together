"""Run the glasses writer on the live stream (or on saved images).

  python -m glasses_memory.live --scene demo_scene.json                 # live, port 5006
  python -m glasses_memory.live --scene demo_scene.json --images DIR    # offline, *.jpg already rotated
  options: --out FILE (default: overwrite --scene)  --dry-run  --confirm 5  --log events.jsonl
           --imu-fix [imu_axes.json]  tilt from the glasses IMU (app sends FRM2; default file
                                      pose-test/imu_axes.json from pose-test/imu_tilt.py)

Timestamps are laptop time (time.time()) when the frame is processed.
The scene file is written atomically at most once per --save-every seconds and on exit.
Keys in the window: q = quit, s = save now.
"""

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

from .writer import DEFAULT_CAMERA, DEFAULT_IMU_AXES, DEFAULT_TAG_MAP, GlassesMemoryWriter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stream-test"))

ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


def draw(view, found, writer, events):
    for tag_id, c in found.items():
        color = (0, 200, 255) if tag_id in writer.tags.anchors else (0, 255, 0) if tag_id in writer.tags.objects else (128, 128, 128)
        cv2.polylines(view, [c.astype(np.int32)], True, color, 2)
        label = writer.tags.anchors[tag_id].place_id if tag_id in writer.tags.anchors else writer.tags.objects.get(tag_id, "?")
        cv2.putText(view, f"{tag_id} {label}", tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    y = 18
    for e in events:
        if e["type"] == "moved":
            txt = f"{e['object_id']} -> {e['to']}"
        elif e["type"] == "candidate":
            txt = f"{e['object_id']} -> {e['to']}? (checking)"
        else:
            txt = f"{e['object_id']} @ {e.get('place_id')} ({e.get('rule')}{', imu' if e.get('imu') else ''})"
        cv2.putText(view, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255) if e["type"] == "moved" else (255, 255, 0), 1)
        y += 16


def frames_from_stream(port, rotate):
    from stream_receiver import Receiver
    rx = Receiver(port)
    rx.start()
    last = None
    while True:
        with rx.lock:
            latest, imu = rx.latest, rx.latest_imu
            if len(rx.frames) > 1000:
                del rx.frames[:-100]          # the writer does not need latency logs
        if latest is None or latest[0] == last:
            yield None, None, None
            continue
        last = latest[0]
        frame = cv2.imdecode(np.frombuffer(latest[2], np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        if rotate in ROT:
            frame = cv2.rotate(frame, ROT[rotate])
        gravity = imu[2:] if imu is not None and imu[0] == latest[0] and imu[1] != -1 else None
        yield frame, time.time(), gravity


def frames_from_images(folder):
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True)):
        yield cv2.imread(path), os.path.getmtime(path), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="scene graph JSON to read (and write unless --out/--dry-run)")
    ap.add_argument("--out")
    ap.add_argument("--tag-map", default=str(DEFAULT_TAG_MAP))
    ap.add_argument("--camera", default=str(DEFAULT_CAMERA))
    ap.add_argument("--images", help="process saved images instead of the stream")
    ap.add_argument("--port", type=int, default=5006)
    ap.add_argument("--rotate", choices=["cw", "ccw", "180", "none"], default="cw")
    ap.add_argument("--confirm", type=int, default=5)
    ap.add_argument("--save-every", type=float, default=1.0)
    ap.add_argument("--log", default="glasses_events.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--imu-fix", nargs="?", const=str(DEFAULT_IMU_AXES), default=None, metavar="IMU_AXES_JSON",
                    help="use the glasses IMU to fix camera tilt (default file: pose-test/imu_axes.json)")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    out = args.out or args.scene
    imu_axes = None
    if args.imu_fix:
        with open(args.imu_fix) as f:
            imu_axes = json.load(f)
        print(f"IMU fix on ({args.imu_fix})")
    w = GlassesMemoryWriter.from_files(args.scene, args.tag_map, args.camera, confirm_frames=args.confirm,
                                       imu_axes=imu_axes)
    log = open(args.log, "a", encoding="utf-8")
    source = frames_from_images(args.images) if args.images else frames_from_stream(args.port, args.rotate)
    last_save, recent = 0.0, []
    no_imu_warned = False
    try:
        for frame, ts, gravity in source:
            if frame is not None:
                if imu_axes and gravity is None and not no_imu_warned:
                    print("WARNING: --imu-fix but no IMU in the stream; using plain PnP (start the app with imu=1)")
                    no_imu_warned = True
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found = w.detect(gray)
                events = w.process_frame(gray, ts, gravity)   # detects again; cheap at 480x640
                for e in events:
                    log.write(json.dumps(e) + "\n")
                    if e["type"] == "moved":
                        print(f"[{time.strftime('%H:%M:%S')}] MOVED {e['object_id']}: {e['from']} -> {e['to']}")
                if events:
                    recent = events[-6:]
                    log.flush()
                if w.dirty and not args.dry_run and time.time() - last_save >= args.save_every:
                    try:
                        w.save(out)
                    except OSError as err:          # file busy: keep the change, try again next frame
                        print(f"save failed ({err}); retrying")
                    last_save = time.time()
                if not args.no_window:
                    view = frame.copy()
                    draw(view, found, w, recent)
                    cv2.imshow("glasses_memory", view)
            if not args.no_window:
                k = cv2.waitKey(1 if args.images is None else 30) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s") and not args.dry_run:
                    try:
                        w.save(out)
                        print(f"saved {out}")
                    except OSError as err:
                        print(f"save failed ({err})")
            elif frame is None:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        if w.dirty and not args.dry_run:
            try:
                w.save(out)
                print(f"saved {out}")
            except OSError as err:
                print(f"final save failed ({err}); the last changes are only in {args.log}")
        log.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Make tag_map.json and a demo scene graph for the glasses writer.

  python -m glasses_memory.setup_demo tagmap   [--board-z 0.95]       -> glasses_memory/tag_map.json
  python -m glasses_memory.setup_demo scene    [--out demo_scene.json] -> scene graph with the demo objects

Anchors. Each desk gets one board with two 15 cm tags (centers 20 cm apart, the
geometry tested in pose-test). Until the boards are measured in the lab, the board
center is placed at the desk ``target`` from lab.places.json, at height --board-z,
facing the dog's stand pose. Edit the numbers in tag_map.json after measuring.

Objects. Khang's six lab objects (memory_unmerge/fixtures/initial_scene.json), one
10 cm tag each. For the live run, copy that fixture and pass the copy as --scene;
``scene`` here only builds a stand-alone scene for tests.
"""

import argparse
import json
import math
from pathlib import Path

from memory_unmerge.models import ObjectRecord, Observation, Pose2D, Pose3D
from memory_unmerge.scene_graph import DEFAULT_PLACES, SceneGraphManager

HERE = Path(__file__).resolve().parent
DESKS = ("desk_khang", "desk_oliver", "desk_kang", "desk_joseph")
SPACING_M = 0.20
DEMO_OBJECTS = [   # tag id, object id, category, name, first desk  (ids match memory_unmerge/fixtures/initial_scene.json)
    (10, "grey_car", "toy", "grey car toy", "desk_khang"),
    (11, "orange_bottle", "bottle", "orange bottle", "desk_khang"),
    (12, "red_box", "box", "red rectangular box", "desk_oliver"),
    (13, "macbook", "computer", "macbook computer", "desk_oliver"),
    (14, "wooden_bottle", "bottle", "wooden bottle", "desk_kang"),
    (15, "green_bottle", "bottle", "green bottle", "desk_joseph"),
]


def make_tag_map(board_z):
    with open(DEFAULT_PLACES, encoding="utf-8") as f:
        raw = json.load(f)
    anchors = {}
    for i, desk in enumerate(DESKS):
        p = raw[desk]
        tx, ty = p["target"]["x"], p["target"]["y"]
        yaw = math.degrees(math.atan2(p["y"] - ty, p["x"] - tx))      # face the stand pose
        rx, ry = -math.sin(math.radians(yaw)), math.cos(math.radians(yaw))   # viewer's right
        for k, sign in ((0, -1), (1, +1)):                           # left tag, right tag
            anchors[str(2 * i + k)] = {
                "place_id": desk,
                "center": [round(tx + sign * SPACING_M / 2 * rx, 4), round(ty + sign * SPACING_M / 2 * ry, 4), board_z],
                "yaw_deg": round(yaw, 2),
                "measured": False,
            }
    objects = {str(t): oid for t, oid, *_ in DEMO_OBJECTS}
    return {"anchor_size_m": 0.15, "object_size_m": 0.10, "anchors": anchors, "objects": objects,
            "note": "Anchor centers are placeholders at each desk target until measured in the lab."}


def make_scene(tag_map, t0=0.0):
    g = SceneGraphManager().load_places(DEFAULT_PLACES)   # the four desks (place_ids=None)
    for tag, oid, cat, name, desk in DEMO_OBJECTS:
        if str(tag) not in tag_map["objects"]:
            continue
        place = g.places[desk]
        pose = Pose3D(place.pose.x, place.pose.y, 0.75, place.pose.yaw_deg)
        obs = Observation(f"init_{oid}", oid, t0, "go2", place.navigation_goal, pose, source="initial")
        g.register_object(ObjectRecord(oid, cat, name, pose, desk, t0, "observed", [obs.observation_id]), obs)
    return g


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tagmap")
    a.add_argument("--board-z", type=float, default=0.95)
    a.add_argument("--out", default=str(HERE / "tag_map.json"))
    b = sub.add_parser("scene")
    b.add_argument("--tag-map", default=str(HERE / "tag_map.json"))
    b.add_argument("--out", default="demo_scene.json")
    args = ap.parse_args()
    if args.cmd == "tagmap":
        with open(args.out, "w") as f:
            json.dump(make_tag_map(args.board_z), f, indent=1)
        print(f"wrote {args.out}")
    else:
        with open(args.tag_map) as f:
            g = make_scene(json.load(f))
        g.save(args.out)
        print(f"wrote {args.out}: {len(g.objects)} objects on {len(g.places)} desks")


if __name__ == "__main__":
    main()

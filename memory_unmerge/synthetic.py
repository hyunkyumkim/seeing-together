"""The four desks, and the objects expected on them.

Nobody has measured where each object sits. The initial graph records the desk
to scan and leaves the object pose empty. A later observation, after the robot
looks, is what fills the pose in.
"""

from .models import ObjectRecord, Place, Pose2D

# Same ids the console and Planner.plan already use.
DESKS = (
    ("desk_khang", "Khang's desk"),
    ("desk_oliver", "Oliver's desk"),
    ("desk_kang", "Kang's desk"),
    ("desk_joseph", "Joseph's desk"),
)
# object_id, category, name, desk to scan. Poses are not measured.
EXPECTED = (
    ("grey_car", "toy", "grey car toy", "desk_khang"),
    ("orange_bottle", "bottle", "orange bottle", "desk_khang"),
    ("red_box", "box", "red rectangular box", "desk_oliver"),
    ("macbook", "computer", "macbook computer", "desk_oliver"),
    ("wooden_bottle", "bottle", "wooden bottle", "desk_kang"),
    ("green_bottle", "bottle", "green bottle", "desk_joseph"),
)
REGION_HALF_M = 0.40


def _region(tx, ty):
    h = REGION_HALF_M
    return [[tx - h, ty - h], [tx + h, ty - h], [tx + h, ty + h], [tx - h, ty + h]]


def places_from_file(raw):
    """The four desks, using the stand pose as the navigation goal and the target as the place pose."""
    places = {}
    for place_id, name in DESKS:
        if place_id not in raw:
            raise KeyError(f"{place_id} is not in the places file")
        p = raw[place_id]
        target = p.get("target") or {"x": p["x"], "y": p["y"]}
        stand = Pose2D(float(p["x"]), float(p["y"]), float(p.get("yaw_deg", 0.0)))
        center = Pose2D(float(target["x"]), float(target["y"]), stand.yaw_deg)
        places[place_id] = Place(
            place_id, name, center, stand, _region(center.x, center.y), [],
        )
        places[place_id].saved_at = p.get("saved_at", "")
    return places


def build_objects(places):
    """The six expected objects. No pose and no observation: the robot still has to look."""
    objects = []
    for object_id, category, name, place_id in EXPECTED:
        if place_id not in places:
            raise KeyError(f"{place_id} is not loaded")
        objects.append(ObjectRecord(
            object_id, category, name, None, place_id, 0.0, "unknown", [],
        ))
    return objects

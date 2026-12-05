#!/usr/bin/env python3
"""Robot tools for the local VLM agent: plain Python calls to the console's agent API
(http://localhost:8080/agent/...). Same rules as go2_claude/go2_tools_mcp.py: a person at the
console always wins, one tool runs at a time, and the dog refuses to move if it has fallen or its
sensors are stale.

Each tool returns (text, images): text the model reads, and PIL images it looks at (each image
comes with a caption in the text). TOOLS lists the schemas the model is shown; run(name, args)
executes one of them.
"""
import base64
import io
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CONSOLE = os.environ.get("GO2_CONSOLE", "http://127.0.0.1:8080")
CLIENT = os.environ.get("GO2_AGENT_NAME", "qwen-agent")
PHOTO_W = int(os.environ.get("GO2_PHOTO_W", "896"))     # photos are shrunk to this width for the model


# ---------- console I/O ----------
def call(tool, timeout=60, **args):
    """POST /agent/<tool>; returns the JSON reply (also for refusals and errors)."""
    req = urllib.request.Request(f"{CONSOLE}/agent/{tool}", data=json.dumps({"client": CLIENT, **args}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except ValueError:
            return {"result": "error", "reason": f"HTTP {e.code}"}
    except (urllib.error.URLError, OSError) as e:
        return {"result": "error", "reason": f"console not reachable: {e}"}


def get(path, timeout=10):
    with urllib.request.urlopen(CONSOLE + path, timeout=timeout) as r:
        return r.read()


def console_up():
    try:
        get("/control", timeout=2)
        return True
    except (urllib.error.URLError, OSError):
        return False


def pose_text(out):
    mp = out.get("map_pose")
    if not mp:
        return "map pose: unknown (not lined up with the map)"
    return f"map pose: x={mp['x']:.2f} y={mp['y']:.2f} heading={math.degrees(mp['yaw']):.0f}°"


def brief(out, skip=("map_pose", "odom", "photo", "photos", "t", "notes", "log")):
    return json.dumps({k: v for k, v in out.items() if k not in skip})


def shrink(raw, width):
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)))
    return img


def photo_images(out):
    """(captions-and-images) for every photo in a tool reply: [(caption, PIL image), ...]."""
    metas = out.get("photos") or ([out["photo"]] if out.get("photo") else [])
    items = []
    for m in metas:
        raw = base64.b64decode(m["jpeg_b64"]) if m.get("jpeg_b64") else get(m["url"])
        mp = m.get("map_pose") or {}
        cap = f"photo {m['id']}" + (f" taken from x={mp['x']:.2f} y={mp['y']:.2f} facing {math.degrees(mp['yaw']):.0f}°"
                                    if mp else "") + (f", camera tilted {m['look_deg']}°" if m.get("look_deg") else "")
        items.append((cap, shrink(raw, PHOTO_W)))
    return items


# ---------- tools ----------
def robot_status():
    s = json.loads(get("/agent/status"))
    owner = s.get("owner")
    lines = [
        f"safe: {s.get('safe')}",
        f"in control: {owner['kind'] + ' ' + owner['client'] if owner else 'nobody (free)'}",
        f"running now: {s['current']['call'] if s.get('current') else 'nothing'}",
        pose_text(s),
    ]
    if not s.get("map_pose"):
        lines.append("not lined up with the lab map yet. Call relocalize(mode='tag') when a printed marker is in "
                     "view, or have someone use Set dog position on the console, before go_to.")
    b = s.get("battery") or {}
    if b.get("soc") is not None:
        lines.append(f"battery: {b['soc']}% {b.get('voltage')} V" + (" (reading is stale)" if b.get("stale") else ""))
    marks = s.get("markers") or []
    if marks:
        lines.append("markers in view: " + ", ".join(
            f"{m.get('mark') or m.get('id')} at {m.get('z')} m" for m in marks))
    else:
        lines.append("markers in view: none")
    return "\n".join(lines), []


def list_places():
    places = json.loads(get("/places"))
    if not places:
        return "No places saved yet.", []
    rows = []
    for p in places.values():
        t = p.get("target")
        rows.append(f"- {p['id']}: {p.get('description') or '(no description)'}; "
                    + (f"thing at ({t['x']:.1f}, {t['y']:.1f}); " if t else "")
                    + f"stand at ({p['x']:.1f}, {p['y']:.1f}) facing {p['yaw_deg']:.0f}°")
    return "\n".join(rows), []


def view_map():
    st = json.loads(get("/state.json"))
    m, pose = st.get("map"), st.get("map_pose")
    if not m:
        return "No map.", []
    places = json.loads(get("/places"))
    img = Image.open(io.BytesIO(get("/map.png"))).convert("RGB")
    S = 4
    img = img.resize((img.width * S, img.height * S), Image.NEAREST)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    res, (ox, oy), H = m["resolution"], m["origin"], m["height"]

    def px(x, y):
        return (x - ox) / res * S, (H - (y - oy) / res) * S

    for gx in range(math.ceil(ox), math.floor(ox + m["width"] * res) + 1):
        x0, _ = px(gx, 0)
        d.line([(x0, 0), (x0, img.height)], fill=(170, 190, 230) if gx else (90, 120, 220), width=1)
        d.text((x0 + 2, 2), str(gx), fill=(40, 60, 160), font=font)
    for gy in range(math.ceil(oy), math.floor(oy + H * res) + 1):
        _, y0 = px(0, gy)
        d.line([(0, y0), (img.width, y0)], fill=(170, 190, 230) if gy else (90, 120, 220), width=1)
        d.text((2, y0 + 1), str(gy), fill=(40, 60, 160), font=font)
    try:
        zones = json.loads(get("/map/keepout")).get("zones") or []
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        zones = []
    try:
        objects = json.loads(get("/map/objects")).get("objects") or []
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        objects = []
    for z in zones:
        if z.get("kind") != "circle":
            continue
        cx, cy = px(z["x"], z["y"])
        rr = float(z["r"]) / res * S
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(200, 80, 20), width=2)
        d.text((cx + 4, cy + 4), "keepout", fill=(160, 60, 0), font=font)
    for o in objects:
        ox_, oy_ = px(o["x"], o["y"])
        d.rectangle([ox_ - 4, oy_ - 4, ox_ + 4, oy_ + 4], outline=(20, 140, 60))
        label = o.get("name") or o.get("label") or o.get("id") or ""
        d.text((ox_ + 6, oy_ - 6), str(label), fill=(10, 90, 40), font=font)
    for p in places.values():
        t = p.get("target") or {"x": p["x"], "y": p["y"]}
        tx, ty = px(t["x"], t["y"])
        d.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], fill=(30, 120, 220))
        d.text((tx + 7, ty - 6), p["id"], fill=(10, 60, 160), font=font)
    if pose:
        x, y = px(pose["x"], pose["y"])
        a = pose["yaw"]
        pts = [(x + 22 * math.cos(a), y - 22 * math.sin(a)),
               (x + 12 * math.cos(a + 2.4), y - 12 * math.sin(a + 2.4)),
               (x + 12 * math.cos(a - 2.4), y - 12 * math.sin(a - 2.4))]
        d.polygon(pts, fill=(220, 30, 30), outline=(120, 0, 0))
        d.text((x + 14, y + 8), "dog", fill=(160, 0, 0), font=font)
    text = (f"Map {m['width'] * res:.0f} x {H * res:.0f} m. White = open floor, black = walls/furniture, "
            f"grey = unmapped. Grid every metre. Blue dots = places to stand, green marks = labelled objects, "
            f"orange circles = keep-out (do not enter). Red arrow = the dog. "
            + pose_text({"map_pose": pose}))
    return text, [("lab map", img)]


# The desk and object from the last where_is or go_to(place=...). At the four object desks the
# head camera looks under the desktop, so checks and scans there use the L515.
REPO = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = REPO / "live_scene.json"
OBJECTS = REPO / "objects"
L515_DESKS = frozenset({"desk_khang", "desk_oliver", "desk_kang", "desk_joseph"})
_PLACE = ""
_OBJECT = ""
_SCENE = ""
L515_HINT = ("At this desk the head camera looks under the desktop. "
             "Check the object with depth_view (L515 colour) and compare it with the reference photo. "
             "If it is not clearly in that frame, look_around: that scan uses the L515 too.")


def _aim(place_id):
    global _PLACE
    _PLACE = place_id or ""


def _seek(object_id, scene=""):
    global _OBJECT, _SCENE
    _OBJECT = object_id or ""
    _SCENE = scene or ""


def _at_l515_desk():
    return _PLACE in L515_DESKS


def reference_file(folder, object_id, name, place_id=""):
    """The saved photo in objects/ for this object, or None."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    oid = str(object_id or "").lower()
    slug = str(name or "").lower().replace(" ", "_")
    person = str(place_id or "").removeprefix("desk_")
    hits = []
    for path in folder.glob("*.jpg"):
        stem = path.stem.lower()
        if (oid and oid in stem) or (slug and slug in stem):
            hits.append(path)
    if not hits:
        return None
    hits.sort(key=lambda p: (not p.stem.lower().startswith(person), p.name))
    return hits[0]


def _reference_image():
    """(caption, image) for the object where_is is looking for, or None."""
    if not _OBJECT:
        return None
    try:
        graph, _missing = _load_scene(_SCENE)
        obj, _why = _match_object(graph, _OBJECT)
    except (FileNotFoundError, OSError, ValueError):
        return None
    if obj is None:
        return None
    path = reference_file(OBJECTS, obj.object_id, obj.name, obj.place_id)
    if path is None:
        return None
    try:
        img = shrink(path.read_bytes(), PHOTO_W)
    except (OSError, ValueError):
        return None
    return f"reference photo of {obj.name} ({path.name}). Match this object, not a similar one.", img


def _attach_reference(text, images):
    ref = _reference_image()
    if ref is None:
        return text, images
    note = ("The first image is the saved reference from objects/. "
            "Later images are the live camera. found=true only if the live view shows that same object.")
    if "saved reference" not in text:
        text = text + "\n" + note
    return text, [ref] + list(images)


def take_photo(note=""):
    if _at_l515_desk():
        return depth_view(note=note or "L515 check at the desk")
    out = call("photo", timeout=30, inline=True, note=note)
    if out.get("result") != "done":
        return _attach_reference(brief(out), [])
    return _attach_reference(pose_text(out), photo_images(out))


def look_around(n=4, note=""):
    n = max(1, min(12, int(n)))
    if _at_l515_desk():
        return l515_scan(n, note)
    out = call("look_around", timeout=150, n=n, inline=True, note=note, timeout_s=120)
    return _attach_reference(brief(out) + "\n" + pose_text(out), photo_images(out))


def _l515_color(label):
    try:
        with urllib.request.urlopen(L515 + "/color.jpg", timeout=3) as r:
            if r.status != 200:
                return None
            return label, shrink(r.read(), PHOTO_W)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def l515_scan(n=4, note=""):
    """Turn in place and grab an L515 colour frame at each heading. Does not use the head camera."""
    n = max(1, min(12, int(n)))
    lines = ["Scanning with the L515. The head camera is not used."]
    if note:
        lines.append(f"note: {note}")
    images = []
    step = 360.0 / n
    for i in range(n):
        frame = _l515_color(f"L515 view {i + 1}/{n}")
        if frame is None:
            lines.append(f"view {i + 1}/{n}: no L515 frame")
        else:
            images.append(frame)
            lines.append(f"view {i + 1}/{n}: L515 colour")
        if i + 1 == n:
            break
        turned, _imgs = turn(step)
        lines.append(turned.replace("\n", " | "))
        if any(word in turned for word in ("refused", "blocked", "error", "failed")):
            lines.append("Stopped the scan because the turn did not finish.")
            break
    if not images:
        lines.append("No L515 frames. The bridge on port 8081 may be down.")
    return _attach_reference("\n".join(lines), images)


def _scene_path(scene):
    """The shared scene file. GO2_SCENE overrides live_scene.json."""
    if scene:
        return Path(scene)
    env = os.environ.get("GO2_SCENE")
    if env:
        return Path(env)
    return DEFAULT_SCENE


def _load_scene(scene):
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from memory_unmerge.scene_graph import SceneGraphError, SceneGraphManager
    path = _scene_path(scene)
    if not path.is_file():
        raise FileNotFoundError(path)
    return SceneGraphManager.load(path), SceneGraphError


def _match_object(graph, query):
    """One object by id, or by a unique name or category. Several matches stay unresolved."""
    if query in graph.objects:
        return graph.objects[query], None
    q = str(query).strip().lower()
    hits = [o for o in graph.objects.values()
            if q in (o.object_id.lower(), o.name.lower(), o.category.lower())]
    if len(hits) == 1:
        return hits[0], None
    if not hits:
        known = ", ".join(f"{o.object_id} ({o.category} @ {o.place_id})" for o in graph.objects.values())
        return None, f"no object {query!r} in the scene. Known: {known or 'none'}"
    rows = ", ".join(f"{o.object_id} ({o.name}, {o.category} @ {o.place_id})" for o in hits)
    return None, f"{query!r} matches more than one object. Pass an object id: {rows}"


def where_is(object_id, scene="", note=""):
    """Read the scene file and drive to that object's stand pose.

    The goal is ``goal_for_planner``: where the dog stands to see the object,
    not the object's own pose. The console planner is ``go_to``.
    """
    try:
        graph, missing = _load_scene(scene)
    except FileNotFoundError as e:
        return (f"no scene file at {e}. The glasses writer saves one; set GO2_SCENE or pass scene.", []), []
    obj, why = _match_object(graph, object_id)
    if obj is None:
        return why, []
    path = _scene_path(scene)
    try:
        x, y, yaw = graph.goal_for_planner(obj.object_id)
    except missing as e:
        return f"scene has no goal for {e}", []
    yaw_deg = math.degrees(yaw)
    place = graph.get_place(obj.place_id)
    _aim(place.place_id)
    _seek(obj.object_id, scene)
    ref = reference_file(OBJECTS, obj.object_id, obj.name, obj.place_id)
    ref_line = (f"Reference photo: {ref.name}." if ref
                else "No reference photo in objects/ for this object.")
    if place.place_id in L515_DESKS:
        stand = (f"Stand at x={x:.2f} y={y:.2f} facing {yaw_deg:.0f}°. {L515_HINT} {ref_line}")
    else:
        stand = (f"Stand at x={x:.2f} y={y:.2f} facing {yaw_deg:.0f}° and take a photo "
                 f"before reporting it is there. {ref_line}")
    if obj.pose_3d is None or obj.status == "unknown":
        header = (f"{obj.object_id} ({obj.name}) is at {place.place_id} in {path.name}. "
                  f"Its pose was not measured, so this drives to that desk to scan it, "
                  f"not to a known object coordinate. {stand}")
    else:
        header = (f"{obj.object_id} ({obj.name}, {obj.category}) is at {place.place_id} in {path.name}, "
                  f"last seen {obj.last_seen:.0f}, status {obj.status}. "
                  f"Object is at ({obj.pose_3d.x:.2f}, {obj.pose_3d.y:.2f}). {stand}")
    drive, images = go_to(x=x, y=y, yaw_deg=yaw_deg, note=note or f"where_is {obj.object_id}")
    return _attach_reference(header + "\n" + drive, images)


def go_to(place="", x=None, y=None, yaw_deg=None, note=""):
    args = {"timeout_s": 120, "note": note}
    if place:
        args["place"] = place
    elif x is not None and y is not None:
        args.update(x=float(x), y=float(y))
        if yaw_deg is not None:
            args["yaw_deg"] = float(yaw_deg)
    else:
        return "give place, or x and y", []
    if place:
        _aim(place)
    out = call("go_to", timeout=140, **args)
    text = brief(out) + "\n" + pose_text(out)
    if place in L515_DESKS:
        text += "\n" + L515_HINT
    return text, []


def move(metres, note=""):
    out = call("move", timeout=40, m=float(metres), note=note)
    return brief(out) + "\n" + pose_text(out), []


def turn(degrees, note=""):
    out = call("turn", timeout=40, deg=float(degrees), note=note)
    return brief(out) + "\n" + pose_text(out), []


def tilt_camera(degrees):
    out = call("look", timeout=20, deg=float(degrees))
    return brief(out), []


L515 = os.environ.get("GO2_L515", "http://127.0.0.1:8081")


def depth_view(note=""):
    """Colour, depth, and nearest distances from the RealSense L515. Does not move the dog."""
    lines, images = [], []
    if note:
        lines.append(f"note: {note}")
    try:
        st = json.loads(urllib.request.urlopen(L515 + "/status.json", timeout=3).read()).get("camera") or {}
    except (urllib.error.URLError, OSError, ValueError):
        return "The L515 depth camera is offline (its bridge is not running). Use take_photo instead.", []
    for kind, label in (("color", "L515 colour"), ("depth", "L515 depth (red near, blue 5 m+, black none)")):
        try:
            with urllib.request.urlopen(f"{L515}/{kind}.jpg", timeout=3) as r:
                if r.status == 200:
                    images.append((label, shrink(r.read(), 640)))
        except (urllib.error.URLError, OSError):
            pass
    try:
        b = urllib.request.urlopen(L515 + "/cloud.bin", timeout=3).read()
        n = struct.unpack_from("<I", b, 0)[0]
        xyz = struct.unpack_from(f"<{n * 3}f", b, 4)
        best = {"left": None, "ahead": None, "right": None}
        for i in range(n):
            x, y, z = xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]
            if z <= 0.1 or y > 0.2 or y < -0.6:
                continue
            a = math.degrees(math.atan2(x, z))
            k = "left" if a < -12 else "right" if a > 12 else "ahead"
            dist = math.hypot(x, z)
            if best[k] is None or dist < best[k]:
                best[k] = dist
        lines.append("Nearest returns at body height (floor and overhead removed): " + ", ".join(
            f"{k} {v:.2f} m" if v is not None else f"{k} nothing within range" for k, v in best.items())
            + ". Distances are from the camera; the mount offset is unmeasured, so treat them as about ±10 cm.")
    except (urllib.error.URLError, OSError, struct.error, ValueError):
        lines.append("No point cloud from the L515 right now, so no distances.")
    if st.get("fps"):
        lines.append(f"L515 streaming at {st['fps']:.1f} fps.")
    if not lines:
        lines.append("L515 answered, but no frames or distances came back.")
    return _attach_reference("\n".join(lines), images)


def list_objects():
    data = json.loads(get("/map/objects"))
    objs = data.get("objects") or []
    if not objs:
        return "No labelled objects on the map.", []
    rows = []
    for o in objs:
        tag = f", marker {o['aruco_id']}" if o.get("aruco_id") is not None else ""
        rows.append(f"- {o.get('name') or o.get('id')}: {o.get('label') or 'unlabelled'} at "
                    f"({o['x']:.2f}, {o['y']:.2f}) {o.get('w', 0):.2f}x{o.get('h', 0):.2f} m{tag}")
    return "\n".join(rows), []


def list_keepout():
    data = json.loads(get("/map/keepout"))
    zones = data.get("zones") or []
    if not zones:
        return "No keep-out zones.", []
    rows = []
    for z in zones:
        if z.get("kind") == "circle":
            where = f"circle centre ({z['x']:.2f}, {z['y']:.2f}) radius {z['r']:.2f} m"
        else:
            where = z.get("kind") or "zone"
        rows.append(f"- {z.get('id')}: {where}. {z.get('why') or ''}".rstrip())
    return "The dog must not enter these zones.\n" + "\n".join(rows), []


def clearance(bins=12):
    bins = max(8, min(36, int(bins)))
    out = json.loads(get(f"/agent/surround?bins={bins}"))
    if out.get("note"):
        return out["note"], []
    margins = out.get("margins") or {}
    rows = [f"standing: {out.get('standing')}", pose_text(out)]
    if margins:
        rows.append("free space past the body (m): " + ", ".join(f"{k} {v}" for k, v in margins.items()))
    nearest = []
    for centre, dist in out.get("bins") or []:
        if dist is None:
            continue
        nearest.append((dist, centre))
    nearest.sort()
    if nearest:
        rows.append("closest obstacles: " + ", ".join(
            f"{d:.2f} m at {b:.0f}°" for d, b in nearest[:4]) + " (0° is ahead, + is left)")
    else:
        rows.append("no obstacle cells within range")
    return "\n".join(rows), []


def posture(pose):
    pose = str(pose)
    if pose not in ("stand", "lie"):
        return "pose must be stand or lie", []
    out = call("posture", timeout=20, pose=pose)
    return brief(out) + "\n" + pose_text(out), []


def relocalize(mode="tag", x=None, y=None, yaw_deg=None, radius_m=None, force=False):
    """Line the dog up with the lab map. tag uses a printed marker; search/global only report candidates."""
    mode = str(mode or "tag")
    args = {"mode": mode}
    if x is not None and y is not None:
        args.update(x=float(x), y=float(y))
    if yaw_deg is not None:
        args["yaw_deg"] = float(yaw_deg)
    if radius_m is not None:
        args["radius_m"] = float(radius_m)
    if force:
        args["force"] = True
    out = call("relocalize", timeout=40, **args)
    text = brief(out) + "\n" + pose_text(out)
    cands = out.get("candidates") or []
    if cands:
        text += "\ncandidates: " + "; ".join(
            f"({c.get('x', c.get('pose', {}).get('x', '?'))}, {c.get('y', c.get('pose', {}).get('y', '?'))})"
            for c in cands[:5])
    return text, []


def save_place(id, description, x=None, y=None):
    body = {"id": id, "description": description, "client": CLIENT}
    if x is not None and y is not None:
        body["target"] = {"x": float(x), "y": float(y)}
    req = urllib.request.Request(f"{CONSOLE}/places", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode(), []
    except urllib.error.HTTPError as e:
        return e.read().decode(), []


def note(text):
    return brief(call("say", timeout=10, text=text)), []


def stop():
    return brief(call("stop", timeout=10)), []


def release_control():
    return brief(call("release", timeout=10)), []


def finish(found, summary, place="", x=None, y=None):
    """Terminal tool: the agent loop ends the task when it sees this. Control is released here."""
    call("release", timeout=10)
    where = place or (f"x={x} y={y}" if x is not None and y is not None else "")
    return f"task finished. found={found}" + (f" at {where}" if where else "") + f"\n{summary}", []


# ---------- registry ----------
def _p(**props):
    required = [k for k, v in props.items() if v.pop("required", False)]
    return {"type": "object", "properties": props, "required": required}


TOOLS = [
    {"name": "robot_status", "description": "Who controls the dog, whether it is safe to move, its pose on the map "
     "and what it is doing. Call this first. Map coordinates are metres; heading 0° = +x (east on the map), 90° = +y (north).",
     "parameters": _p()},
    {"name": "list_places", "description": "The named places on the map that people marked: id, description, where the "
     "thing is and where the dog stands to see it. go_to(place=id) drives to the standing spot and faces the thing.",
     "parameters": _p()},
    {"name": "view_map", "description": "The lab map as an image: white = open floor, black = walls and furniture, grey = "
     "not mapped, grid lines every metre, blue dots = places, green marks = labelled objects, orange circles = "
     "keep-out, red arrow = the dog. Use it to plan where to go and to pick x/y for go_to.", "parameters": _p()},
    {"name": "take_photo", "description": "Stop, wait until the dog is still, and take one photo. "
     "Returns the image and where it was taken. At desk_khang, desk_oliver, desk_kang, and desk_joseph "
     "this is the L515 colour camera, because the head camera looks under those desks. "
     "If a reference photo exists in objects/, it is the first image; later images are the live camera.",
     "parameters": _p(note={"type": "string", "description": "short note for the people watching"})},
    {"name": "look_around", "description": "Take n photos (1-12) while turning a full circle in place, in n equal steps. "
     "Good for getting oriented or searching a spot. At desk_khang, desk_oliver, desk_kang, and desk_joseph "
     "each frame is from the L515. The saved reference photo, if any, is included first.",
     "parameters": _p(n={"type": "integer", "description": "number of photos, default 4"},
                      note={"type": "string"})},
    {"name": "where_is", "description": "Look up an object in live_scene.json (the file the glasses update) and drive "
     "to that desk's stand pose. That is where the dog stops to see the object, not the object's own coordinates. "
     "Then take_photo and compare the live view with the reference photo from objects/.",
     "parameters": _p(object_id={"type": "string", "required": True,
                                "description": "object id, or a unique name or category"},
                      scene={"type": "string", "description": "scene JSON path; default is GO2_SCENE or live_scene.json"},
                      note={"type": "string"})},
    {"name": "go_to", "description": "Drive to a saved place (place=id) or a map point (x, y in metres, optional yaw_deg "
     "to face after). Plans a route around furniture and keep-out zones, re-plans around new obstacles, stops if "
     "blocked or if the map pose is lost. Up to ~2 minutes. Result: done, blocked, no_route, aborted (a person took "
     "over) or error, with the final pose.",
     "parameters": _p(place={"type": "string", "description": "place id from list_places"},
                      x={"type": "number"}, y={"type": "number"}, yaw_deg={"type": "number"},
                      note={"type": "string"})},
    {"name": "move", "description": "Walk straight forward (+) or back (-), at most 3 m. Stops early if something is in the way.",
     "parameters": _p(metres={"type": "number", "required": True}, note={"type": "string"})},
    {"name": "turn", "description": "Turn in place: + = left (counter-clockwise), - = right, in degrees.",
     "parameters": _p(degrees={"type": "number", "required": True}, note={"type": "string"})},
    {"name": "tilt_camera", "description": "Tilt the body to point the camera up (+, up to ~15°) or down (-, a few degrees). "
     "0 = level. Walking levels it again. Then take_photo.",
     "parameters": _p(degrees={"type": "number", "required": True})},
    {"name": "depth_view", "description": "Look with the RealSense L515 on the dog: colour, a depth image (red = near, "
     "blue = 5 m or more), and distances ahead, left and right. At the four object desks this is how you check "
     "an object, and the reference photo from objects/ is included when one exists. Does not move the dog. "
     "If the bridge is offline, the reply says so.",
     "parameters": _p(note={"type": "string"})},
    {"name": "list_objects", "description": "Labelled things on the lab map (desks, doors, the water cooler, and printed "
     "markers) with map coordinates. These are the things, not the standing spots; go_to uses place ids from list_places.",
     "parameters": _p()},
    {"name": "list_keepout", "description": "Zones the dog must not enter. The stairwell door is one of them: do not "
     "drive the dog out of the lab.",
     "parameters": _p()},
    {"name": "clearance", "description": "How much free space the lidar sees around the body right now, without moving. "
     "Call it before a tight move or turn. 0° is ahead, positive is left.",
     "parameters": _p(bins={"type": "integer", "description": "direction bins, 8-36, default 12"})},
    {"name": "posture", "description": "Stand the dog up or lie it down. go_to and move need it standing. "
     "pose is 'stand' or 'lie'.",
     "parameters": _p(pose={"type": "string", "required": True, "description": "stand or lie"})},
    {"name": "relocalize", "description": "Line the dog up with the lab map before driving if robot_status has no map "
     "pose, or if go_to reports lost. mode='tag' uses a printed marker in view. mode='search' or 'global' only lists "
     "candidate poses and does not move the estimate unless you also pass mode='set' with x, y and yaw_deg.",
     "parameters": _p(mode={"type": "string", "description": "tag, search, global, or set"},
                      x={"type": "number"}, y={"type": "number"}, yaw_deg={"type": "number"},
                      radius_m={"type": "number"}, force={"type": "boolean"})},
    {"name": "save_place", "description": "Name a place so people and other agents can find it later (id: a-z, 0-9, _). "
     "Without x/y: the dog's current spot, with the thing taken to be the first obstacle straight ahead.",
     "parameters": _p(id={"type": "string", "required": True}, description={"type": "string", "required": True},
                      x={"type": "number"}, y={"type": "number"})},
    {"name": "note", "description": "Tell the people watching what you are doing or what you found (shown on the console).",
     "parameters": _p(text={"type": "string", "required": True})},
    {"name": "stop", "description": "Stop the dog now.", "parameters": _p()},
    {"name": "release_control", "description": "Give up control of the dog without finishing the task.", "parameters": _p()},
    {"name": "finish", "description": "End the task and report. Use when the object is found and confirmed, when every "
     "likely place was checked without finding it, or when you cannot continue (blocked twice, person took over).",
     "parameters": _p(found={"type": "boolean", "required": True},
                      summary={"type": "string", "required": True,
                               "description": "what you did, what you saw, where the object is (place or map x/y), problems"},
                      place={"type": "string", "description": "place id where it was found"},
                      x={"type": "number"}, y={"type": "number"})},
]

_FN = {t["name"]: globals()[t["name"]] for t in TOOLS}


def run(name, args):
    """Execute one tool. Unknown names and bad arguments come back as text, so the model can recover."""
    fn = _FN.get(name)
    if fn is None:
        return f"unknown tool {name!r}; available: {', '.join(_FN)}", []
    try:
        return fn(**(args or {}))
    except TypeError as e:
        return f"bad arguments for {name}: {e}", []
    except (urllib.error.URLError, OSError, ValueError) as e:
        return f"{name} failed: {e}", []


if __name__ == "__main__":      # quick check against the console, no motion
    print("console up:", console_up())
    print(robot_status()[0])
    print(list_places()[0])
    t, imgs = view_map()
    print(t, "| map image:", imgs[0][1].size if imgs else None)

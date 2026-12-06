"""Turn glasses frames into scene-graph observations.

The writer never changes ``memory_unmerge``; it only calls its public methods
(``add_observation``, ``move_object``, ``place_containing``, ``save``).

Desk decision for an object seen in a frame:
  1. If anchor tags of a desk are in the same frame and the object is within
     ``near_anchor_m`` of that desk's anchors, the object is on that desk.
  2. Otherwise the desk whose region contains the object's map (x, y).
  3. Otherwise the nearest desk within ``snap_m`` (the "snap to nearest saved
     place" fallback). If none, the position is recorded but the desk is unchanged.

A move is committed only after ``confirm_frames`` consecutive frames agree on the
same new desk, so one bad frame cannot move an object (cf. Assignment 3, Q3.1).
"""

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from memory_unmerge.models import Observation, Pose2D, Pose3D
from memory_unmerge.scene_graph import SceneGraphManager

from . import geometry as geo

HERE = Path(__file__).resolve().parent
DEFAULT_TAG_MAP = HERE / "tag_map.json"
DEFAULT_CAMERA = HERE.parent / "pose-test" / "camera.json"
DEFAULT_IMU_AXES = HERE.parent / "pose-test" / "imu_axes.json"   # from pose-test/imu_tilt.py
DICT = cv2.aruco.DICT_APRILTAG_36h11
MAX_RANGE_M = 6.0      # tags farther than this (or behind the camera) are bad solves, not sightings


@dataclass
class Anchor:
    tag_id: int
    place_id: str
    center: tuple          # map x, y, z of the tag center (m)
    yaw_deg: float         # direction the tag face points in the map


@dataclass
class TagMap:
    anchor_size_m: float
    object_size_m: float
    anchors: dict = field(default_factory=dict)      # tag_id -> Anchor
    objects: dict = field(default_factory=dict)      # tag_id -> object_id

    @classmethod
    def load(cls, path=DEFAULT_TAG_MAP):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        anchors = {int(k): Anchor(int(k), v["place_id"], tuple(v["center"]), float(v["yaw_deg"]))
                   for k, v in d["anchors"].items()}
        objects = {int(k): v for k, v in d["objects"].items()}
        return cls(float(d["anchor_size_m"]), float(d["object_size_m"]), anchors, objects)


@dataclass
class Sighting:
    object_id: str
    position: np.ndarray        # map frame, m
    place_id: str               # desk decided for this frame (or None)
    rule: str                   # "anchor", "region", "snap", "none"
    camera_center: np.ndarray   # map frame, m
    anchors_used: list
    reproj_px: float
    imu_used: bool = False


class GlassesMemoryWriter:
    def __init__(self, graph, tag_map, camera, *, near_anchor_m=1.0, snap_m=1.0,
                 confirm_frames=5, min_obs_interval_s=1.0, observer_id="glasses", imu_axes=None):
        self.graph = graph
        self.tags = tag_map
        self.K = np.array(camera["K"], dtype=np.float64)
        self.dist = np.array(camera["dist"], dtype=np.float64)
        self.near_anchor_m = near_anchor_m
        self.snap_m = snap_m
        self.confirm_frames = confirm_frames
        self.min_obs_interval_s = min_obs_interval_s
        self.observer_id = observer_id
        # IMU fix: rotation from the IMU's device axes to the (rotated) camera axes, or None = off
        self.R_ci = None if imu_axes is None else np.array(imu_axes["R_imu_to_cam"], dtype=np.float64)
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT))
        self._pending = {}       # object_id -> (place_id, count, first_t)
        self._last_obs = {}      # object_id -> timestamp of last stored observation
        self._seq = 0
        self.dirty = False

    @classmethod
    def from_files(cls, graph_path, tag_map_path=DEFAULT_TAG_MAP, camera_path=DEFAULT_CAMERA, **kw):
        graph = SceneGraphManager.load(graph_path)
        with open(camera_path) as f:
            camera = json.load(f)
        return cls(graph, TagMap.load(tag_map_path), camera, **kw)

    # ----- per frame -------------------------------------------------------
    def detect(self, gray):
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}

    def locate(self, found, gravity=None):
        """Sightings for every object tag in view, using all anchors in view.

        gravity: IMU gravity sample for this frame (device axes, points up), used only when the
        writer was created with imu_axes (IMU fix). Without it, the plain PnP pose is used."""
        anchors = [self.tags.anchors[i] for i in found if i in self.tags.anchors]
        if not anchors:
            return []
        obj = np.vstack([geo.anchor_corners_map(a.center, a.yaw_deg, self.tags.anchor_size_m) for a in anchors])
        img = np.vstack([found[a.tag_id] for a in anchors])
        sol = geo.solve_camera_pose(obj, img, self.K, self.dist)
        if sol is None:
            return []
        R, t, sols = sol
        err = sols[0][2]
        imu_used = False
        if self.R_ci is not None and gravity is not None and np.linalg.norm(gravity) > 5.0:
            Rg, tg, eg = geo.gravity_pose(obj, img, self.K, self.dist, self.R_ci @ np.asarray(gravity, float), sols)
            # keep the IMU pose only if it still fits the image (the IMU can lag a fast head turn)
            if self._sane(Rg, tg, obj) and eg <= max(3.0, 3 * err):
                R, t, err, imu_used = Rg, tg, eg, True
        if not self._sane(R, t, obj):
            return []
        cam = geo.camera_center_map(R, t)
        out = []
        for tag_id, object_id in self.tags.objects.items():
            if tag_id not in found:
                continue
            p_cam = geo.tag_position_camera(found[tag_id], self.tags.object_size_m, self.K, self.dist)
            if p_cam is None:
                continue
            if not (np.all(np.isfinite(p_cam)) and 0 < p_cam[2] < MAX_RANGE_M):
                continue
            p = geo.camera_to_map(p_cam, R, t)
            place_id, rule = self.decide_place(p, anchors)
            out.append(Sighting(object_id, p, place_id, rule, cam, [a.tag_id for a in anchors], err, imu_used))
        return out

    @staticmethod
    def _sane(R, t, obj):
        """Anchors in front of the camera and within range."""
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            return False
        z = (R @ obj.T).T[:, 2] + t[2]
        return bool(np.all(z > 0.05) and np.all(z < MAX_RANGE_M))

    def decide_place(self, p, anchors_in_view):
        best = None
        for a in anchors_in_view:
            d = float(np.linalg.norm(p - np.asarray(a.center)))
            if d <= self.near_anchor_m and (best is None or d < best[1]):
                best = (a.place_id, d)
        if best:
            return best[0], "anchor"
        place = self.graph.place_containing(float(p[0]), float(p[1]))
        if place is not None:
            return place.place_id, "region"
        near = None
        for pl in self.graph.places.values():
            d = math.hypot(pl.pose.x - p[0], pl.pose.y - p[1])
            if d <= self.snap_m and (near is None or d < near[1]):
                near = (pl.place_id, d)
        if near:
            return near[0], "snap"
        return None, "none"

    def process_frame(self, gray, timestamp=None, gravity=None):
        """Detect, locate, update the graph. Returns a list of event dicts."""
        timestamp = time.time() if timestamp is None else float(timestamp)
        events = []
        for s in self.locate(self.detect(gray), gravity):
            obj = self.graph.objects.get(s.object_id)
            if obj is None:
                continue
            moved_to, started, pend = self._confirm(s.object_id, s.place_id, obj.place_id, timestamp)
            if started:
                # first frame that puts the object on another desk: start of the confirmation delay
                events.append({"type": "candidate", "object_id": s.object_id, "t": timestamp,
                               "from": obj.place_id, "to": s.place_id, "rule": s.rule})
            due = timestamp - self._last_obs.get(s.object_id, -1e18) >= self.min_obs_interval_s
            if due or moved_to:
                self._store(s, timestamp)
                events.append({"type": "observation", "object_id": s.object_id, "t": timestamp,
                               "xyz": [round(float(v), 3) for v in s.position], "place_id": s.place_id,
                               "rule": s.rule, "imu": s.imu_used})
            if moved_to:
                old = obj.place_id
                self.graph.move_object(s.object_id, moved_to)
                self.dirty = True
                events.append({"type": "moved", "object_id": s.object_id, "t": timestamp,
                               "from": old, "to": moved_to, "frames": pend[1],
                               "confirm_s": round(timestamp - pend[2], 3)})
        return events

    def _confirm(self, object_id, place_id, current, timestamp):
        """Track a possible desk change; commit it after confirm_frames frames in a row.

        Returns (moved_to, started, pending): moved_to is the new desk on the committing frame
        (else None), started is True on the first frame of a new candidate desk, pending is
        (place_id, count, first_t) of the candidate just updated or committed."""
        if place_id is None or place_id == current:
            self._pending.pop(object_id, None)
            return None, False, None
        prev, n, t0 = self._pending.get(object_id, (None, 0, timestamp))
        started = prev != place_id
        if started:
            n, t0 = 0, timestamp
        n += 1
        self._pending[object_id] = (place_id, n, t0)
        if n >= self.confirm_frames:
            self._pending.pop(object_id, None)
            return place_id, started, (place_id, n, t0)
        return None, started, (place_id, n, t0)

    def _store(self, s, timestamp):
        self._seq += 1
        obs_id = f"glasses_{int(timestamp * 1000)}_{self._seq}"
        cam = s.camera_center
        observation = Observation(
            observation_id=obs_id, object_id=s.object_id, timestamp=timestamp,
            observer_id=self.observer_id, observer_pose=Pose2D(float(cam[0]), float(cam[1]), 0.0),
            observed_pose=Pose3D(float(s.position[0]), float(s.position[1]), float(s.position[2]), 0.0),
            source="glasses_apriltag_imu" if s.imu_used else "glasses_apriltag")
        self.graph.add_observation(observation)
        self._last_obs[s.object_id] = timestamp
        self.dirty = True

    # ----- persistence -----------------------------------------------------
    def save(self, path, retries=40, wait_s=0.05):
        """Write atomically so a reader (the Go2 agent) never sees a half-written file.

        On Windows the rename fails while another program (e.g. push_scene.ps1 copying the file)
        has it open, so retry for up to retries * wait_s seconds."""
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.graph.to_dict(), f, indent=1)
        for k in range(retries):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if k == retries - 1:
                    raise
                time.sleep(wait_s)
        self.dirty = False
        return path

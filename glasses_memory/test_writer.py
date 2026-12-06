"""Tests:  python -m unittest glasses_memory.test_writer      (from the repo root)

Frames are rendered synthetically with the real calibration (pose-test/camera.json)
and the real desk poses, so no hardware is needed.
"""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from memory_unmerge.scene_graph import SceneGraphManager

from . import geometry as geo
from .setup_demo import make_scene, make_tag_map
from .writer import DEFAULT_CAMERA, GlassesMemoryWriter, TagMap

with open(DEFAULT_CAMERA) as _f:
    CAM = json.load(_f)
K = np.array(CAM["K"])
W, H = CAM["image_size"]
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def look_at(cam, target):
    z = np.asarray(target, float) - cam
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ cam


def render(tags, R_cm, t_cm, rng=None):
    """tags: list of (tag_id, size_m, center_map, R_map_from_tag)."""
    img = np.full((H, W), 175, np.uint8)
    cell = 24
    for tag_id, size, center, R_mt in tags:
        tex = cv2.aruco.generateImageMarker(DICT, tag_id, 8 * cell)
        tex = cv2.copyMakeBorder(tex, cell, cell, cell, cell, cv2.BORDER_CONSTANT, value=255)
        n = tex.shape[0]
        mpp = size / (8 * cell)
        A = np.array([[mpp, 0, -n / 2 * mpp], [0, -mpp, n / 2 * mpp], [0, 0, 1.0]])
        R_ct = R_cm @ R_mt
        t_ct = R_cm @ np.asarray(center, float) + t_cm
        Hm = K @ np.column_stack([R_ct[:, 0], R_ct[:, 1], t_ct]) @ A
        warped = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(tex, 255), Hm, (W, H), flags=cv2.INTER_NEAREST)
        img[mask > 0] = warped[mask > 0]
    img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng is not None:
        img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    return img


class Scene:
    def __init__(self):
        self.tag_map_dict = make_tag_map(0.95)
        tmp = Path(tempfile.mkdtemp()) / "tag_map.json"
        with open(tmp, "w") as f:
            json.dump(self.tag_map_dict, f)
        self.tags = TagMap.load(tmp)
        self.graph = make_scene(self.tag_map_dict)

    def desk_view(self, desk, objects, dist=0.9, rng=None):
        """Frame of a desk's two anchors plus the given object tags.

        objects: list of (tag_id, offset_right_m, offset_up_m, offset_toward_viewer_m) from the board center.
        Returns (image, true object map positions)."""
        anchors = [a for a in self.tags.anchors.values() if a.place_id == desk]
        board = np.mean([a.center for a in anchors], axis=0)
        R_mt = geo.anchor_rotation(anchors[0].yaw_deg)
        normal, right, up = R_mt[:, 2], R_mt[:, 0], R_mt[:, 1]
        cam = board + normal * dist + up * 0.35 + right * 0.1
        R_cm, t_cm = look_at(cam, board - up * 0.1)
        self.last_R = R_cm
        tags = [(a.tag_id, 0.15, a.center, R_mt) for a in anchors]
        truth = {}
        for tag_id, dr, du, dn in objects:
            c = board + right * dr + up * du + normal * dn
            tags.append((tag_id, 0.10, c, R_mt))
            truth[self.tags.objects[tag_id]] = c
        return render(tags, R_cm, t_cm, rng), truth


class Locate(unittest.TestCase):
    def setUp(self):
        self.s = Scene()
        self.w = GlassesMemoryWriter(self.s.graph, self.s.tags, CAM)

    def test_object_position_and_desk(self):
        img, truth = self.s.desk_view("desk_khang", [(10, 0.30, -0.20, 0.10)])
        sightings = self.w.locate(self.w.detect(img))
        self.assertEqual(len(sightings), 1)
        s = sightings[0]
        self.assertEqual((s.object_id, s.place_id, s.rule), ("grey_car", "desk_khang", "anchor"))
        err = np.linalg.norm(s.position - truth["grey_car"])
        self.assertLess(err, 0.05, f"position error {err:.3f} m")

    def test_no_anchor_no_update(self):
        img, _ = self.s.desk_view("desk_khang", [(10, 0.30, -0.20, 0.10)])
        found = {k: v for k, v in self.w.detect(img).items() if k == 10}
        self.assertEqual(self.w.locate(found), [])


class ImuFix(unittest.TestCase):
    R_CI = cv2.Rodrigues(np.array([0.3, 1.0, 0.2]) / np.linalg.norm([0.3, 1.0, 0.2]) * 1.9)[0]

    def setUp(self):
        self.s = Scene()
        self.w = GlassesMemoryWriter(self.s.graph, self.s.tags, CAM, imu_axes={"R_imu_to_cam": self.R_CI.tolist()})

    def gravity(self):
        """What the IMU would read: map up in device axes, 9.81 m/s^2."""
        return self.R_CI.T @ (self.s.last_R @ np.array([0, 0, 1.0])) * 9.81

    def test_imu_fix_position(self):
        img, truth = self.s.desk_view("desk_kang", [(14, 0.30, -0.20, 0.10)], dist=1.2)
        s = self.w.locate(self.w.detect(img), self.gravity())[0]
        self.assertTrue(s.imu_used)
        self.assertEqual((s.object_id, s.place_id), ("wooden_bottle", "desk_kang"))
        self.assertLess(np.linalg.norm(s.position - truth["wooden_bottle"]), 0.05)

    def test_without_gravity_falls_back(self):
        img, truth = self.s.desk_view("desk_kang", [(14, 0.30, -0.20, 0.10)])
        s = self.w.locate(self.w.detect(img), None)[0]
        self.assertFalse(s.imu_used)
        self.assertLess(np.linalg.norm(s.position - truth["wooden_bottle"]), 0.05)

    def test_source_marks_imu(self):
        img, _ = self.s.desk_view("desk_kang", [(14, 0.30, -0.20, 0.10)])
        self.w.process_frame(img, 5000.0, self.gravity())
        obs = [self.s.graph.observations[i] for i in self.s.graph.get_object("wooden_bottle").observation_ids]
        self.assertEqual(obs[-1].source, "glasses_apriltag_imu")


class Moves(unittest.TestCase):
    def setUp(self):
        self.s = Scene()
        self.w = GlassesMemoryWriter(self.s.graph, self.s.tags, CAM, confirm_frames=5, min_obs_interval_s=0.0)
        self.rng = np.random.default_rng(1)

    def frames_at(self, desk, n):
        return [self.s.desk_view(desk, [(10, -0.25, -0.20, 0.10)], rng=self.rng)[0] for _ in range(n)]

    def test_move_needs_confirmation(self):
        self.assertEqual(self.s.graph.get_object("grey_car").place_id, "desk_khang")
        events = []
        for k, img in enumerate(self.frames_at("desk_oliver", 5)):
            ev = self.w.process_frame(img, timestamp=1000.0 + k)
            events += ev
            moved = [e for e in ev if e["type"] == "moved"]
            if k < 4:
                self.assertFalse(moved, f"moved too early at frame {k}")
        moved = [e for e in events if e["type"] == "moved"]
        self.assertEqual(len(moved), 1)
        self.assertEqual((moved[0]["from"], moved[0]["to"]), ("desk_khang", "desk_oliver"))
        cand = [e for e in events if e["type"] == "candidate"]
        self.assertEqual(len(cand), 1)
        self.assertEqual(cand[0]["t"], 1000.0)
        self.assertEqual((moved[0]["frames"], moved[0]["confirm_s"]), (5, 4.0))
        found = self.s.graph.where_is("grey_car")
        self.assertEqual(found["place"].place_id, "desk_oliver")
        self.assertEqual(found["object"].last_seen, 1004.0)

    def test_single_wrong_frame_does_not_move(self):
        imgs = self.frames_at("desk_oliver", 1) + self.frames_at("desk_khang", 3)
        for k, img in enumerate(imgs):
            for e in self.w.process_frame(img, timestamp=2000.0 + k):
                self.assertNotEqual(e["type"], "moved")
        self.assertEqual(self.s.graph.get_object("grey_car").place_id, "desk_khang")

    def test_observation_rate_limit(self):
        w = GlassesMemoryWriter(self.s.graph, self.s.tags, CAM, min_obs_interval_s=1.0)
        img = self.frames_at("desk_khang", 1)[0]
        n0 = len(self.s.graph.observations)
        for k in range(10):
            w.process_frame(img, timestamp=3000.0 + 0.1 * k)
        self.assertEqual(len(self.s.graph.observations) - n0, 1)

    def test_save_and_reload(self):
        for k, img in enumerate(self.frames_at("desk_oliver", 5)):
            self.w.process_frame(img, timestamp=4000.0 + k)
        path = Path(tempfile.mkdtemp()) / "scene.json"
        self.w.save(path)
        g = SceneGraphManager.load(path)
        self.assertEqual(g.get_object("grey_car").place_id, "desk_oliver")
        sources = {g.observations[i].source for i in g.get_object("grey_car").observation_ids}
        self.assertIn("glasses_apriltag", sources)
        self.assertFalse(path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()

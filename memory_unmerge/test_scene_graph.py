"""Tests:  python -m unittest memory_unmerge.test_scene_graph"""

import math
import tempfile
import unittest
from pathlib import Path

from memory_unmerge.models import Observation, Pose2D, Pose3D
from memory_unmerge.scene_graph import (
    DEFAULT_PLACES,
    SceneGraphError,
    SceneGraphManager,
    legacy_object_labels,
)

LEGACY = Path(__file__).resolve().parents[1] / "memory" / "examples" / "obs_example.jsonl"


class InitialGraph(unittest.TestCase):
    def setUp(self):
        self.g = SceneGraphManager().load_initial(DEFAULT_PLACES)

    def test_four_desks_and_the_expected_objects(self):
        self.assertEqual(set(self.g.places), {"desk_khang", "desk_oliver", "desk_kang", "desk_joseph"})
        self.assertEqual(set(self.g.objects), {
            "grey_car", "orange_bottle", "red_box", "white_bottle", "wooden_bottle", "green_bottle",
        })
        self.assertEqual(self.g.observations, {})
        self.assertEqual(
            {o.object_id for o in self.g.objects_in_place("desk_khang")},
            {"grey_car", "orange_bottle"},
        )
        self.assertEqual(
            {o.object_id for o in self.g.objects_in_place("desk_oliver")},
            {"red_box", "white_bottle"},
        )
        self.assertEqual([o.object_id for o in self.g.objects_in_place("desk_kang")], ["wooden_bottle"])
        self.assertEqual([o.object_id for o in self.g.objects_in_place("desk_joseph")], ["green_bottle"])

    def test_poses_are_unmeasured(self):
        for obj in self.g.objects.values():
            self.assertEqual(obj.status, "unknown")
            self.assertIsNone(obj.pose_3d)
            self.assertEqual(obj.observation_ids, [])

    def test_goal_is_the_desk_stand_pose(self):
        found = self.g.where_is("wooden_bottle")
        self.assertEqual(found["place"].place_id, "desk_kang")
        goal = found["navigation_goal"]
        self.assertEqual((goal.x, goal.y), (4.171, 1.25))
        self.assertIsNone(found["object"].pose_3d)
        x, y, yaw = self.g.goal_for_planner("wooden_bottle")
        self.assertEqual((x, y), (goal.x, goal.y))
        self.assertAlmostEqual(yaw, goal.yaw_rad())

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"
            self.g.save(path)
            loaded = SceneGraphManager.load(path)
        self.assertEqual(loaded.to_dict(), self.g.to_dict())
        self.assertEqual(loaded.goal_for_planner("grey_car")[:2], self.g.goal_for_planner("grey_car")[:2])

    def test_planner_receives_the_stand_pose(self):
        class FakePlanner:
            def plan(self, sx, sy, gx, gy):
                return {"path": [[sx, sy], [gx, gy]], "goal": [gx, gy], "length_m": 0.0}

        out = self.g.plan_to_object(FakePlanner(), (0.0, 0.0), "grey_car")
        gx, gy, _yaw = self.g.goal_for_planner("grey_car")
        self.assertEqual(out["goal"], [gx, gy])
        self.assertEqual(out["path"][0], [0.0, 0.0])

    def test_a_scan_records_the_first_pose(self):
        obj = self.g.get_object("grey_car")
        stand = self.g.get_place(obj.place_id).navigation_goal
        later = Observation(
            "obs_grey_car", "grey_car", 10.0, "go2",
            Pose2D(stand.x, stand.y, stand.yaw_deg),
            Pose3D(stand.x + 0.4, stand.y, 0.75, stand.yaw_deg),
        )
        self.g.add_observation(later)
        seen = self.g.get_object("grey_car")
        self.assertEqual(seen.pose_3d.x, later.observed_pose.x)
        self.assertEqual(seen.status, "observed")
        self.assertEqual(seen.observation_ids, ["obs_grey_car"])
        self.assertEqual(seen.place_id, "desk_khang")

    def test_legacy_memory_is_not_copied_in_as_instances(self):
        labels = legacy_object_labels(LEGACY)
        self.assertEqual(labels, ["backpack", "mug"])
        self.assertEqual(self.g.find_category("mug"), [])


class LoadPlaces(unittest.TestCase):
    def test_place_ids_build_stand_poses(self):
        g = SceneGraphManager().load_places(DEFAULT_PLACES, ["sofa", "workbench"])
        self.assertEqual(set(g.places), {"sofa", "workbench"})
        sofa = g.places["sofa"]
        self.assertAlmostEqual(sofa.navigation_goal.x, -0.69)
        self.assertAlmostEqual(sofa.navigation_goal.y, 2.606)
        self.assertAlmostEqual(sofa.pose.x, -1.294)
        self.assertAlmostEqual(sofa.pose.y, 3.268)

    def test_unknown_place_id(self):
        with self.assertRaises(SceneGraphError):
            SceneGraphManager().load_places(DEFAULT_PLACES, ["not_a_place"])


class WhereIsTool(unittest.TestCase):
    def test_sends_stand_pose_to_the_planner(self):
        try:
            import PIL  # noqa: F401  the agent tools import Pillow at load time
        except ImportError:
            self.skipTest("Pillow is required to import the Go2 agent tools")
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot_stack" / "qwen_agent"))
        import go2_tools

        graph = SceneGraphManager().load_initial(DEFAULT_PLACES)
        sent = {}

        def fake_go_to(place="", x=None, y=None, yaw_deg=None, note=""):
            sent.update(place=place, x=x, y=y, yaw_deg=yaw_deg, note=note)
            return "result: done", []

        go2_tools.go_to = fake_go_to
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"
            graph.save(path)
            text, images = go2_tools.where_is("wooden_bottle", scene=str(path))
        x, y, yaw = graph.goal_for_planner("wooden_bottle")
        self.assertAlmostEqual(sent["x"], x)
        self.assertAlmostEqual(sent["y"], y)
        self.assertAlmostEqual(sent["yaw_deg"], math.degrees(yaw))
        self.assertEqual(sent["place"], "")
        self.assertIn("not measured", text)
        self.assertIn("desk_kang", text)
        self.assertTrue(images == [] or "reference" in images[0][0])


class Rejects(unittest.TestCase):
    def test_unknown_object(self):
        g = SceneGraphManager().load_initial()
        with self.assertRaises(SceneGraphError):
            g.where_is("object_99")

    def test_duplicate_registration(self):
        g = SceneGraphManager().load_initial()
        obj = g.get_object("grey_car")
        obs = Observation("obs_dup", obj.object_id, obj.last_seen, "go2", Pose2D(0, 0), obj.pose_3d)
        with self.assertRaises(SceneGraphError):
            g.register_object(obj, obs)


if __name__ == "__main__":
    unittest.main()

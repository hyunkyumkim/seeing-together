"""Tests:  python -m unittest test_find_moved     (from robot_stack/qwen_agent)"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from memory_unmerge.models import Observation, Pose2D, Pose3D
from memory_unmerge.scene_graph import SceneGraphManager

import find_moved


class Plan(unittest.TestCase):
    def test_glasses_move_gives_two_desks(self):
        g = SceneGraphManager().load_initial()
        g.move_object("white_bottle", "desk_kang")
        g.add_observation(Observation(
            "g1", "white_bottle", 100.0, "glasses",
            Pose2D(4.6, 2.0), Pose3D(4.6, 2.0, 0.8), source="glasses_apriltag",
        ))
        initial = find_moved.initial_desks()
        obj, latest = find_moved.select_object(g, initial)
        self.assertEqual(obj.object_id, "white_bottle")
        self.assertEqual(latest.observation_id, "g1")
        plan = find_moved.make_plan(obj, initial[obj.object_id], latest)
        self.assertEqual(plan["locations"], ["desk_kang", "desk_oliver"])
        text = find_moved.task_text(plan)
        self.assertIn("white bottle", text)
        self.assertIn("desk_kang", text)
        self.assertIn("desk_oliver", text)

    def test_same_desk_is_one_inspection(self):
        g = SceneGraphManager().load_initial()
        obj = g.get_object("green_bottle")
        stand = g.get_place(obj.place_id).navigation_goal
        g.add_observation(Observation(
            "g2", "green_bottle", 50.0, "glasses",
            Pose2D(stand.x, stand.y), Pose3D(stand.x, stand.y, 0.7), source="glasses_apriltag",
        ))
        initial = find_moved.initial_desks()
        chosen, latest = find_moved.select_object(g, initial)
        plan = find_moved.make_plan(chosen, initial[chosen.object_id], latest)
        self.assertEqual(plan["locations"], ["desk_joseph"])

    def test_no_glasses_update(self):
        g = SceneGraphManager().load_initial()
        obj, latest = find_moved.select_object(g, find_moved.initial_desks())
        self.assertIsNone(obj)
        self.assertIsNone(latest)


class TwoLocations(unittest.TestCase):
    def setUp(self):
        self.budget = find_moved.Budget(["desk_kang", "desk_oliver"])

    def test_order_and_the_second_desk(self):
        self.assertIn("inspect desk_kang", self.budget.check("go_to", {"place": "desk_oliver"}, "desk_oliver"))
        self.assertEqual(self.budget.visited, [])
        self.assertIsNone(self.budget.check("where_is", {"object_id": "white_bottle"}, "desk_kang"))
        self.assertIsNone(self.budget.check("go_to", {"place": "desk_oliver"}, "desk_oliver"))
        self.assertEqual(self.budget.visited, ["desk_kang", "desk_oliver"])
        self.assertIn("not one of the inspection desks",
                      self.budget.check("go_to", {"place": "desk_joseph"}, "desk_joseph"))

    def test_coordinates_are_refused(self):
        why = self.budget.check("go_to", {"x": 1, "y": 2}, "coordinates")
        self.assertIn("where_is", why)
        self.assertEqual(self.budget.visited, [])

    def test_score_requires_the_updated_desk(self):
        plan = {"object_id": "white_bottle", "name": "white bottle",
                "updated_desk": "desk_kang", "previous_desk": "desk_oliver",
                "locations": ["desk_kang", "desk_oliver"]}
        hit = find_moved.score(plan, ["desk_kang"], {"found": True, "place": "desk_kang", "summary": "saw it"}, 10, 25)
        self.assertTrue(hit["success"])
        self.assertEqual(hit["search_time_s"], 15)
        miss = find_moved.score(plan, ["desk_kang", "desk_oliver"],
                                {"found": True, "place": "desk_oliver", "summary": "old desk"}, 10, 40)
        self.assertFalse(miss["success"])
        self.assertTrue(miss["found"])
        self.assertEqual(miss["n_locations"], 2)


if __name__ == "__main__":
    unittest.main()

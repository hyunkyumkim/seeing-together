#!/usr/bin/env python3
"""Timed two-desk search for the object the glasses just moved.

The glasses writer saves the new desk into the scene JSON. This script reads that
file, picks the object whose latest glasses observation put it on a different desk
from the initial list, and asks the agent to inspect two places:

  1. the desk in the updated scene graph
  2. the desk that object started on, if it is different

A third desk is refused. The run writes result.json with the search time and
whether the agent reported the object at the updated desk.

  ./find_moved.sh                         # needs the console and the glasses update
  ./find_moved.sh --object white_bottle
  ./find_moved.sh --dry-plan              # print the task, do not drive
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROMPT = HERE / "search_prompt.md"
DEFAULT_SCENE = REPO / "live_scene.json"
MAX_LOCATIONS = 2


def scene_path(explicit):
    if explicit:
        return Path(explicit)
    env = os.environ.get("GO2_SCENE")
    return Path(env) if env else DEFAULT_SCENE


def initial_desks():
    """object id -> desk it was given before any glasses update."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from memory_unmerge.synthetic import EXPECTED
    return {object_id: desk for object_id, _category, _name, desk in EXPECTED}


def load_graph(path):
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from memory_unmerge.scene_graph import SceneGraphManager
    return SceneGraphManager.load(path)


def glasses_observations(graph, obj):
    found = []
    for obs_id in obj.observation_ids:
        obs = graph.observations.get(obs_id)
        if obs is None:
            continue
        if obs.source == "glasses_apriltag" or obs.observer_id == "glasses":
            found.append(obs)
    return found


def select_object(graph, initial, object_id=None):
    """The changed object, and its latest glasses observation.

    With object_id set, that object is returned when the graph has it.
    Otherwise the newest glasses update that changed desks wins. If the glasses
    updated a pose but not the desk, the newest of those is used.
    """
    if object_id:
        obj = _find(graph, object_id)
        if obj is None:
            raise KeyError(object_id)
        glasses = glasses_observations(graph, obj)
        latest = max(glasses, key=lambda o: o.timestamp) if glasses else None
        return obj, latest

    ranked = []
    for obj in graph.objects.values():
        glasses = glasses_observations(graph, obj)
        if not glasses:
            continue
        latest = max(glasses, key=lambda o: o.timestamp)
        moved = initial.get(obj.object_id) not in (None, obj.place_id)
        ranked.append((moved, latest.timestamp, obj, latest))
    if not ranked:
        return None, None
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    _moved, _ts, obj, latest = ranked[0]
    return obj, latest


def _find(graph, query):
    if query in graph.objects:
        return graph.objects[query]
    q = str(query).strip().lower()
    hits = [o for o in graph.objects.values()
            if q in (o.object_id.lower(), o.name.lower())]
    if len(hits) == 1:
        return hits[0]
    return None


def make_plan(obj, initial_desk, latest):
    """At most two desks: the updated one, then the initial one."""
    updated = obj.place_id
    locations = [updated]
    if initial_desk and initial_desk != updated:
        locations.append(initial_desk)
    locations = locations[:MAX_LOCATIONS]
    pose = None if obj.pose_3d is None else obj.pose_3d.to_dict()
    return {
        "object_id": obj.object_id,
        "name": obj.name,
        "category": obj.category,
        "updated_desk": updated,
        "previous_desk": initial_desk or "",
        "locations": locations,
        "status": obj.status,
        "pose_3d": pose,
        "glasses_time": None if latest is None else latest.timestamp,
    }


def task_text(plan):
    locs = plan["locations"]
    lines = [
        f"Find the {plan['name']} (object id {plan['object_id']}).",
        f"The glasses updated the scene graph. The object is now at {plan['updated_desk']}.",
    ]
    if len(locs) == 2:
        lines.append(
            f"Before that update it was at {plan['previous_desk']}. "
            f"You have two inspections, in this order: {locs[0]}, then {locs[1]}."
        )
    else:
        lines.append(
            f"The glasses left it on {locs[0]}, the same desk as before. "
            "Inspect that one desk and do not drive to any other."
        )
    lines.append(
        "Trial 1: where_is with this object id, then take_photo, and look_around only if "
        "that photo does not show it. If you see it, finish with found=true and place set "
        "to that desk. If you do not, and a second desk is listed above, go_to that place "
        "and scan once. Then finish. Do not inspect a third location."
    )
    return "\n".join(lines)


class Budget:
    """Allow only the planned desks, in order, and at most two of them."""

    def __init__(self, locations):
        self.allowed = list(locations[:MAX_LOCATIONS])
        self.visited = []

    def destination(self, name, args, place_of):
        args = args or {}
        if name == "where_is":
            return place_of(args.get("object_id", ""))
        if name == "go_to":
            place = str(args.get("place") or "")
            if place:
                return place
            if args.get("x") is not None or args.get("y") is not None:
                return "coordinates"
        return None

    def check(self, name, args, dest):
        """None means the tool may run. A string is the refusal the model reads."""
        if dest is None:
            return None
        if dest == "coordinates":
            return ("refused: this search drives only to the desks named in the task. "
                    "Use where_is or go_to(place=<desk id>).")
        if dest not in self.allowed:
            return (f"refused: {dest} is not one of the inspection desks "
                    f"({', '.join(self.allowed)}). Scan the current desk, or finish.")
        if dest in self.visited:
            return None
        if len(self.visited) >= len(self.allowed):
            return (f"refused: already inspected {', '.join(self.visited)}. "
                    "The two-location limit is reached. Call finish with what you saw.")
        nxt = self.allowed[len(self.visited)]
        if dest != nxt:
            return f"refused: inspect {nxt} next. You asked for {dest}."
        self.visited.append(dest)
        return None


def score(plan, visited, finish_args, t0, t1):
    finish_args = finish_args or {}
    found = bool(finish_args.get("found"))
    place = str(finish_args.get("place") or "")
    return {
        "object_id": plan["object_id"],
        "name": plan["name"],
        "updated_desk": plan["updated_desk"],
        "previous_desk": plan["previous_desk"],
        "locations_allowed": plan["locations"],
        "locations_inspected": list(visited),
        "n_locations": len(visited),
        "found": found,
        "reported_place": place,
        "success": found and place == plan["updated_desk"],
        "search_time_s": None if t0 is None or t1 is None else round(t1 - t0, 2),
        "summary": finish_args.get("summary", ""),
    }


def result_from_transcript(path, plan, visited):
    t0 = t1 = None
    finish = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            if ev.get("event") == "task" and t0 is None:
                t0 = ev.get("t")
            if ev.get("tool") == "finish":
                t1 = ev.get("t")
                finish = ev.get("args") or {}
            elif ev.get("event") in ("step_limit", "final") and t1 is None:
                t1 = ev.get("t")
    return score(plan, visited, finish, t0, t1)


def _print_plan(path, plan, text):
    print(f"Scene: {path}")
    print(f"Object: {plan['name']} ({plan['object_id']})")
    print(f"Updated desk: {plan['updated_desk']}")
    if plan["previous_desk"] and plan["previous_desk"] != plan["updated_desk"]:
        print(f"Previous desk: {plan['previous_desk']}")
    print(f"Inspections allowed: {', '.join(plan['locations'])}")
    print()
    print(text)


def main():
    ap = argparse.ArgumentParser(description="Find the object the glasses moved, with two desk inspections")
    ap.add_argument("--scene", help="scene JSON the glasses writer updates; default GO2_SCENE or the lab fixture")
    ap.add_argument("--object", help="object id or name; default is the newest glasses move")
    ap.add_argument("--allow-initial", action="store_true",
                    help="run even when that object has no glasses observation yet")
    ap.add_argument("--dry-plan", action="store_true", help="print the task and do not drive")
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--keep-images", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    a = ap.parse_args()

    path = scene_path(a.scene)
    if not path.is_file():
        sys.exit(f"No scene file at {path}. Point --scene at the file the glasses writer saves.")
    graph = load_graph(path)
    initial = initial_desks()
    try:
        obj, latest = select_object(graph, initial, a.object)
    except KeyError:
        known = ", ".join(sorted(graph.objects))
        sys.exit(f"No object {a.object!r} in {path}. Known: {known}")
    if obj is None:
        sys.exit("The glasses have not updated any object in this scene file yet. "
                 "Run glasses_memory.live --scene on this file first.")
    if latest is None and not a.allow_initial:
        sys.exit(f"{obj.object_id} is in the scene file, but no glasses observation is stored on it. "
                 "Wait for the glasses writer, or pass --allow-initial.")
    plan = make_plan(obj, initial.get(obj.object_id, ""), latest)
    text = task_text(plan)
    _print_plan(path, plan, text)
    if a.dry_plan:
        return

    import go2_tools as tools
    if not tools.console_up():
        sys.exit(f"The console isn't running at {tools.CONSOLE}: start it with ./start_console.sh")

    def place_of(object_id):
        found, _why = tools._match_object(graph, object_id)
        if found is None:
            return "unknown"
        return found.place_id

    budget = Budget(plan["locations"])
    original = tools.run

    def guarded(name, args):
        dest = budget.destination(name, args, place_of)
        why = budget.check(name, args, dest)
        if why:
            return why, []
        return original(name, args)

    tools.run = guarded

    backend = os.environ.get("QWEN_BACKEND", "openai")
    model = os.environ.get("QWEN_MODEL") or ("gpt-4o" if backend == "openai" else "Qwen/Qwen3-VL-8B-Instruct")
    url = os.environ.get("QWEN_URL") or ("https://api.openai.com/v1" if backend == "openai" else None)
    if backend == "openai" and "api.openai.com" in (url or "") and not os.environ.get("GO2_AGENT_NAME"):
        tools.CLIENT = "gpt-agent"

    from agent import Session, openai_tools
    from vlm import make_backend
    vlm = make_backend(backend, model, url, "cuda:0", a.max_new_tokens, tools=openai_tools())
    run_dir = os.path.join(a.runs, time.strftime("%Y%m%d_%H%M%S") + "_find_moved")
    session = Session(vlm, a.max_steps, a.keep_images, run_dir,
                      native_tools=getattr(vlm, "native_tools", False), prompt_path=str(PROMPT))
    print(f"[log] {run_dir}", flush=True)
    try:
        session.run_task(text)
    except KeyboardInterrupt:
        print("\n[interrupted: stopping the dog]", flush=True)
    finally:
        tools.stop()
        tools.release_control()
        result = result_from_transcript(os.path.join(run_dir, "transcript.jsonl"), plan, budget.visited)
        result["scene"] = str(path)
        out = os.path.join(run_dir, "result.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
        print(f"search_time_s={result['search_time_s']}  success={result['success']}  "
              f"found={result['found']}  place={result['reported_place'] or '-'}  "
              f"inspected={', '.join(result['locations_inspected']) or '-'}")
        print(f"[result] {out}", flush=True)


if __name__ == "__main__":
    main()

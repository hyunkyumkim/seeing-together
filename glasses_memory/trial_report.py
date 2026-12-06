"""Score the lab scenarios from the glasses event logs and the push log.

  python -m glasses_memory.trial_report                      # all trials/*.jsonl, push_log.csv
  python -m glasses_memory.trial_report --trials trials --push push_log.csv --out trial_report.csv

One log per scenario: trials/<ID>.jsonl (ID from SCENARIOS, e.g. E1, M3; a suffix like E1_r2 is a repeat).
For every expected move it reports
  confirm_s : first frame on the new desk (candidate) -> desk change committed (MOVED)
  push_s    : MOVED -> the next push to Khang's machine finished (file readable by where_is)
  total_s   : candidate -> on Khang's machine
and it flags missed moves and unexpected moves. All times are the laptop clock.
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics

D = {"khang": "desk_khang", "oliver": "desk_oliver", "kang": "desk_kang", "joseph": "desk_joseph"}

# scenario id -> list of (object, desk) moves in order (start = initial_scene: car/orange on khang,
# red_box/white_bottle on oliver, wooden on kang, green on joseph)
SCENARIOS = {
    "E1": [("grey_car", "oliver")],
    "E2": [("orange_bottle", "kang")],
    "E3": [("red_box", "joseph")],
    "E4": [("white_bottle", "khang")],
    "E5": [("wooden_bottle", "joseph")],
    "E6": [("green_bottle", "khang")],
    "M1": [("grey_car", "oliver"), ("grey_car", "kang")],
    "M2": [("orange_bottle", "joseph"), ("green_bottle", "khang")],
    "M3": [("red_box", "kang"), ("white_bottle", "kang")],
    "M4": [("wooden_bottle", "khang"), ("wooden_bottle", "kang")],
    "M5": [("grey_car", "joseph"), ("red_box", "kang")],
    "M6": [("orange_bottle", "kang"), ("wooden_bottle", "oliver")],
    "M7": [("green_bottle", "oliver"), ("green_bottle", "khang")],
    "M8": [("grey_car", "kang"), ("orange_bottle", "joseph")],
}


def load_pushes(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return sorted(float(r["epoch"]) for r in csv.DictReader(f) if r["event"] == "push")


def scenario_of(name):
    m = re.match(r"([EM]\d+)", name)
    return m.group(1) if m else None


def score(log_path, pushes):
    name = os.path.splitext(os.path.basename(log_path))[0]
    sid = scenario_of(name)
    with open(log_path, encoding="utf-8") as f:
        events = [json.loads(l) for l in f if l.strip()]
    moved = [e for e in events if e["type"] == "moved"]
    cands = [e for e in events if e["type"] == "candidate"]
    rows, used = [], set()
    for k, (obj, desk) in enumerate(SCENARIOS.get(sid, [])):
        to = D[desk]
        hit = next((i for i, e in enumerate(moved) if i not in used and e["object_id"] == obj and e["to"] == to), None)
        row = {"trial": name, "scenario": sid, "step": k + 1, "object": obj, "expected_to": to}
        if hit is None:
            row.update(result="MISSED")
            rows.append(row)
            continue
        used.add(hit)
        e = moved[hit]
        t_c = e["t"] - e.get("confirm_s", 0.0)
        cand = [c for c in cands if c["object_id"] == obj and c["to"] == to and c["t"] <= e["t"]]
        if cand:
            t_c = cand[-1]["t"]
        push = next((p for p in pushes if p >= e["t"]), None)
        row.update(result="OK", moved_from=e["from"], frames=e.get("frames", ""),
                   confirm_s=round(e["t"] - t_c, 3),
                   push_s=round(push - e["t"], 3) if push else "",
                   total_s=round(push - t_c, 3) if push else "")
        rows.append(row)
    for i, e in enumerate(moved):
        if i not in used:
            rows.append({"trial": name, "scenario": sid, "step": "-", "object": e["object_id"],
                         "expected_to": "", "result": "UNEXPECTED", "moved_from": e["from"],
                         "moved_to": e["to"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default="trials")
    ap.add_argument("--push", default="push_log.csv")
    ap.add_argument("--out", default="trial_report.csv")
    args = ap.parse_args()
    pushes = load_pushes(args.push)
    rows = []
    for path in sorted(glob.glob(os.path.join(args.trials, "*.jsonl"))):
        rows += score(path, pushes)
    if not rows:
        raise SystemExit(f"no logs in {args.trials}/")
    keys = ["trial", "scenario", "step", "object", "expected_to", "result", "moved_from", "moved_to",
            "frames", "confirm_s", "push_s", "total_s"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{'trial':10s} {'step':>4s} {'object':14s} {'to':12s} {'result':10s} {'confirm_s':>9s} {'push_s':>7s} {'total_s':>8s}")
    for r in rows:
        print(f"{r['trial']:10s} {str(r['step']):>4s} {r['object']:14s} {r.get('expected_to') or r.get('moved_to',''):12s} "
              f"{r['result']:10s} {str(r.get('confirm_s','')):>9s} {str(r.get('push_s','')):>7s} {str(r.get('total_s','')):>8s}")
    ok = [r for r in rows if r["result"] == "OK"]
    exp = [r for r in rows if r["result"] in ("OK", "MISSED")]
    print(f"\nmoves detected: {len(ok)}/{len(exp)}   unexpected moves: {sum(r['result'] == 'UNEXPECTED' for r in rows)}")
    for k in ("confirm_s", "push_s", "total_s"):
        v = [r[k] for r in ok if r.get(k) != ""]
        if v:
            v = sorted(v)
            p95 = v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]
            print(f"{k:10s} median {statistics.median(v):.2f} s   p95 {p95:.2f} s   max {v[-1]:.2f} s   (n={len(v)})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

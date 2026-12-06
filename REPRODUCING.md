# Reproducing Seeing Together

This file explains how to rerun every result in the README and the final presentation, from the
checks that need no hardware up to the full lab comparison. Run every command from the repository
root unless a step says otherwise.

| Level | What you reproduce | Hardware |
|---|---|---|
| 1 | Unit tests and the statistics from the saved results | None |
| 2 | Glasses localization and the glasses → scene graph writer | RayNeo X3 Pro glasses, laptop |
| 3 | Robot search from a scene file | Unitree Go2, robot PC |
| 4 | The full robot-only vs shared-memory comparison | Glasses, Go2, lab with tags |

## 0. Setup

- Python 3.10 or newer on the laptop.
- `pip install -r requirements.txt` (OpenCV with contrib, NumPy).
- To recompute the statistics in Level 1, also run `pip install scipy`.
- The agent runs in its own conda environment on the robot PC. Create it once with
  `robot_stack/qwen_agent/setup_env.sh`.
- The robot stack runs in Docker (ROS 2 Humble). See `robot_stack/README.md`.
- On Windows, set `$env:ADB_LIBUSB="1"` before you control the glasses over adb.

## 1. No hardware

### 1.1 Unit tests (35 tests)

```bash
python -m unittest memory_unmerge.test_scene_graph                   # 12 tests
python -m unittest glasses_memory.test_writer                        # 9 tests
(cd memory && python -m unittest test_store)                         # 8 tests
(cd robot_stack/qwen_agent && python -m unittest test_find_moved)    # 6 tests
```

Run the `glasses_memory` tests as a module (`python -m ...`). `python glasses_memory/test_writer.py`
fails with `No module named 'memory_unmerge'`.

### 1.2 Statistics from the saved per-question results

The table and p-values in the README and on slides 10–11 come from
`assets/results/per_question_results.csv` (one row per object question: success and search time for
both conditions). To recompute them:

```bash
python - <<'EOF'
import csv
from scipy import stats
rows = list(csv.DictReader(open("assets/results/per_question_results.csv")))
for name in ["Easy", "Hard", "All"]:
    sub = rows if name == "All" else [r for r in rows if r["scenario"] == name]
    rs = sum(int(r["robot_success"]) for r in sub); os_ = sum(int(r["ours_success"]) for r in sub)
    rt = [float(r["robot_time_s"]) for r in sub];  ot = [float(r["ours_time_s"]) for r in sub]
    p = stats.wilcoxon(rt, ot).pvalue
    print(f"{name}: success {rs}/{len(sub)} vs {os_}/{len(sub)}, "
          f"time {sum(rt)/len(rt):.1f} vs {sum(ot)/len(ot):.1f} s, Wilcoxon p = {p:.4f}")
b = sum(1 for r in rows if r["ours_success"] == "1" and r["robot_success"] == "0")
c = sum(1 for r in rows if r["ours_success"] == "0" and r["robot_success"] == "1")
print(f"discordant: ours only {b}, robot only {c}, exact McNemar p = {stats.binomtest(b, b + c).pvalue:.3f}")
EOF
```

Expected output: success 4/18 vs 13/18, mean time 81.4 vs 48.3 s, Wilcoxon p = 0.094 (easy),
0.005 (hard) and < 0.001 (all), McNemar p = 0.022.

## 2. Glasses side

### 2.1 Streaming and component tests

Each folder has its own README with the commands and the saved results:

| Folder | Test | Saved result |
|---|---|---|
| `imu-test/` | IMU over Wi-Fi | ≈110 Hz, 0% loss |
| `camera-test/` | Tag detection in stills | 18/18 at 0.5–3 m |
| `stream-test/` | 640×480 JPEG over TCP | 29.8 fps, median 106 ms, 0.8% dropped (`stream-test/results/`) |
| `pose-test/` | Calibration, one vs two tags, IMU tilt fix | `pose_summary.csv`, `imu_summary.csv` |

Start the glasses app over adb as described in `stream-test/README.md`. The command looks like this
(use the laptop's IP address):

```bash
adb shell am force-stop com.example.imustream
adb shell am start -n com.example.imustream/.FrameStreamActivity --es ip <laptop-ip> --ei port 5006 --ei w 640 --ei h 480 --ei q 80
```

Taking the glasses off turns the screen off, and that stops the stream. Keep the glasses on during a run.

### 2.2 Glasses → scene graph

1. Print the tags: `glasses_memory/print/anchors_150mm_id0-7.pdf` (two per desk) and
   `glasses_memory/print/objects_100mm_id10-15.pdf` (one per object).
2. Check that the anchor poses in `glasses_memory/tag_map.json` match where the boards sit in the lab.
   They are measured in the robot's LiDAR map frame.
3. Run the writer:

```bash
cp memory_unmerge/fixtures/initial_scene.json live_scene.json
python -m glasses_memory.live --scene live_scene.json --imu-fix
```

Without a lab, `glasses_memory/screen_tags.html` shows the anchors and an object tag at true size on a
monitor (keys 1–4 switch desks). This is the Dec 1 monitor test at 1 m: 1.0 cm mean object error and
no false moves.

### 2.3 Sending the scene to the robot PC

`glasses_memory/push_scene.ps1` checks `live_scene.json` every 0.5 s. When the file changes, it copies
the file to the robot PC over SSH: first to a `.tmp` name, then it renames the file, so `where_is` never
reads a half-copied file. It needs key-based SSH to the robot PC. Change `-Remote` and `-RemotePath`
for your setup.

```powershell
.\glasses_memory\push_scene.ps1 -Remote <user>@<robot-pc> -RemotePath ~/seeing-together/live_scene.json
```

On the robot PC, set `GO2_SCENE` to that path.

## 3. Robot side

Follow `robot_stack/README.md`:

```bash
cd robot_stack
./start_console.sh                       # dashboard at http://localhost:8080, tick "Enable driving"
./go2_goto.sh                            # lists the 17 places; checks navigation without a model
GO2_SCENE=/path/to/live_scene.json ./find_moved.sh --dry-plan   # print the search plan, do not drive
GO2_SCENE=/path/to/live_scene.json ./find_moved.sh              # timed two-desk search
```

`find_moved.sh` uses GPT-4o by default, so it needs `OPENAI_API_KEY` in the environment or in
`robot_stack/.env`. Do not commit that file. Each run writes a transcript, photos and `result.json`
under `robot_stack/qwen_agent/runs/<time>_find_moved/`.

## 4. Full lab comparison (Dec 3–4)

- **Setup.** 4 desks with two anchor tags each and 6 tagged objects: grey car, orange bottle, red box,
  white bottle, wooden bottle and green bottle (tags 10–15).
- **Starting layout.** `initial_scene_khang.json`.
- **Tasks.** 14 tasks with 18 object questions:
  - Easy: 1 object moved to 1 desk (6 tasks).
  - Hard: 2–3 objects moved, or 1 object moved twice (8 tasks, 12 questions).
- **Conditions.** Both use the same agent, map, robot and tasks.
  - Robot-only: the agent reads the scene graph recorded during mapping, never updated.
  - Ours: the agent reads the scene graph updated live by the glasses.

  > TODO (Khang): give the exact scene file or `GO2_SCENE` value used for the robot-only runs.
- **Runs.** One physical run per question and condition.

For each task:

1. Reset the scene and start the glasses writer with a log for that task:
   ```powershell
   .\glasses_memory\run_trial.ps1 E1          # copies initial_scene_khang.json to live_scene.json
   ```
2. In a second terminal, keep `push_scene.ps1` running (section 2.3).
3. While the robot is not looking, move the objects as the task says, wearing the glasses.
   The writer prints `MOVED <object>: <from> -> <to>`.
4. On the robot PC, run `./find_moved.sh` (ours), or the same search with the robot-only scene.
5. Record success and search time from `result.json`. `assets/results/per_question_results.csv` holds
   these values for all 18 questions.

To check the glasses side of each task, run the trial report:

```bash
python -m glasses_memory.trial_report --trials trials --push push_log.csv --out trial_report.csv
```

For every expected move, it reports `confirm_s` (first frame on the new desk → move committed),
`push_s` (commit → file on the robot PC) and `total_s`. It also flags missed and unexpected moves.

## Known limits on reproducing

- The anchor poses in `tag_map.json` are for our lab. In another room, measure each board in the
  robot's map first.
- The robot side assumes our lab network (dog at `172.17.39.82`) and the Docker image described in
  `robot_stack/README.md`.
- The agent runs behind the reported numbers (`robot_stack/qwen_agent/runs/`) are not in the repository.

  > TODO (Khang): add them or say where they are kept.
- With one run per question, the results carry no run-to-run variance.

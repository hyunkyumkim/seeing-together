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

### Tested environment

| Machine | OS | Runtime | Used for |
|---|---|---|---|
| Laptop (glasses side) | Windows, PowerShell | Python 3.10+ in a venv, `requirements.txt` (OpenCV with contrib, NumPy); adb from Android platform tools | Glasses receivers, localization, scene-graph writer, push script, unit tests |
| Robot PC | Linux host with Docker image `rosrobot:latest` (Ubuntu 22.04, ROS 2 Humble) | Conda env `qwen_agent` (Python 3.10, PyTorch with CUDA 12.6, transformers) | Go2 driver, console, mapping, navigation, agent |
| Glasses | RayNeo X3 Pro (Android) | Kotlin activities built in Android Studio (project `ImuStream`) | Camera and IMU streaming |
| Robot | Unitree Go2 (WebRTC); optional RealSense L515 on a Raspberry Pi 4 | `go2_robot_sdk` in Docker | Mapping, driving, camera check |

The unit tests and the replays in section 1 were also run on Linux with Python 3 and OpenCV 5.0.
macOS is untested.

### Install

- `pip install -r requirements.txt` (OpenCV with contrib, NumPy).
- To recompute the statistics in Level 1, also run `pip install scipy`.
- The agent runs in its own conda environment on the robot PC. Create it once with
  `robot_stack/qwen_agent/setup_env.sh`. It downloads the Qwen3-VL-8B-Instruct weights from
  Hugging Face (about 17 GB) and needs an NVIDIA GPU to run them locally.
- GPT-4o (the model used in the lab runs) is a paid OpenAI API. It needs `OPENAI_API_KEY` in the
  environment or in `robot_stack/.env`, which is not committed.
- The robot stack runs in Docker (ROS 2 Humble). See `robot_stack/README.md`.
- On Windows, set `$env:ADB_LIBUSB="1"` before you control the glasses over adb.

### Physical runs vs replay

Sections 1.1–1.3 need no hardware: they run unit tests or recompute results from data saved in
this repository. Sections 2–4 are physical-device experiments. Their saved outputs are listed in
"Where each result comes from" below, so they can be inspected without the hardware.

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

The table and p-values in the README and on slides 12–13 come from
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

### 1.3 Replay the tag-pose and IMU-tilt measurements from saved frames

The frames captured with the glasses are in `pose-test/poses/` (9 positions × 3 placements × 20
frames) and `pose-test/poses_imu/`, with the camera intrinsics in `pose-test/camera.json`. These
commands recompute the tables from them, without the glasses (about 1 minute each):

```bash
cd pose-test
python tag_pose.py --tag-mm 150 --spacing-cm 20          # writes pose_summary.csv, pose_frames.csv
python imu_tilt.py --tag-mm 150 --spacing-cm 20 --ids 2 3 # writes imu_summary.csv, imu_frames.csv
```

Expected: one tag vs two tags at 2 m / 30° gives 120.4 cm vs 6.1 cm mean position error; the IMU
fix gives 29.3 → 14.2 cm at 2 m and 72.7 → about 37 cm at 3 m. On Dec 8 the replay matched the
committed `pose_summary.csv` exactly. With OpenCV 5.0 the 3 m IMU-fix value came out 37.9 cm
instead of the committed 36.5 cm (the fit is iterative); all other values matched. Both commands
overwrite the committed CSVs, so run them in a copy if you want to compare.

## Where each result comes from

| Reported result | Code | Input data | Output | Kind |
|---|---|---|---|---|
| Success 4/18 vs 13/18, search time 81.4 vs 48.3 s, Wilcoxon and McNemar p-values (README, website, slides 12–13) | Section 1.2 snippet; robot runs: `robot_stack/find_moved.sh` | Lab runs Dec 3–4 | `assets/results/per_question_results.csv`, `fig1_success_rate.pdf`, `fig2_search_time.pdf`, `results_table.tex` | Physical; stats replayable |
| Streaming: 29.8 fps, 106 ms median, 0.8% dropped | `stream-test/stream_receiver.py` + `FrameStreamActivity.kt` | Live glasses stream, Nov 2 | `stream-test/results/` (per-frame logs and summaries) | Physical |
| IMU ≈110 Hz, 0% loss | `imu-test/` receiver + Kotlin app | Live glasses IMU, Nov 2 | `imu-test/test.csv` | Physical |
| One vs two tags (120 → 6 cm at 2 m / 30°) | `pose-test/tag_pose.py` | `pose-test/poses/` | `pose-test/pose_summary.csv` | Replayable (1.3) |
| IMU tilt fix (29.3 → 14.2 cm at 2 m) | `pose-test/imu_tilt.py` | `pose-test/poses_imu/` | `pose-test/imu_summary.csv` | Replayable (1.3) |
| Glasses → memory on the bench (1.0 cm, 0 false moves) | `glasses_memory/live.py`, `writer.py` | Tags on a monitor (`glasses_memory/screen_tags.html`) | `glasses_memory/README.md` | Physical |
| 1,650 glasses observations in the lab runs | `glasses_memory/writer.py` | Lab runs | `live_scene.json` | Saved output |
| Demo run (found in 51.7 s, first desk) | Full system | Lab run Dec 3 | `assets/video/demo.mp4` | Physical (video) |

Seeds and data splits do not apply: there is no training, and the agent ran once per question and
condition.

## Data in this repository

| File or folder | What it is | Format and units |
|---|---|---|
| `assets/results/per_question_results.csv` | One row per object question (18) | `question`, `task`, `object`, `scenario` (Easy/Hard), `robot_success`/`ours_success` (0/1), `robot_time_s`/`ours_time_s` (seconds, failed searches included) |
| `pose-test/poses/`, `poses_imu/` | Raw glasses frames for the pose and IMU tests | JPEG; folder names `d<cm>_a<deg>_r<k>` give distance (cm), angle (deg) and placement |
| `pose-test/pose_summary.csv`, `imu_summary.csv` | Per-position error summaries | Errors in cm and degrees (mean, SD, max) |
| `pose-test/camera.json` | Glasses camera intrinsics from `calibrate.py` | OpenCV camera matrix and distortion |
| `stream-test/results/` | Streaming and live-detection logs | CSV per frame (timestamps in ms), JSONL observations, text summaries |
| `glasses_memory/tag_map.json` | Anchor tag poses in the robot's map | Meters and degrees in the LiDAR map frame |
| `live_scene.json` | Shared scene graph written during the lab runs | JSON: places → objects → observations (who, time, map position in m) |
| `initial_scene_khang.json` | Starting layout used to reset each task | Same JSON format |
| `memory_unmerge/fixtures/initial_scene.json` | Lab fixture for the scene-graph tests | Same JSON format |
| `robot_stack/go2_maps/` | Lab occupancy grid (5 cm) and 17 places with photos | NumPy `.npz`, JSON, JPEG |
| `objects/` | Reference photos of the six tracked objects | JPEG |

Raw lab data that is **not** in the repository: the agent run folders
(`robot_stack/qwen_agent/runs/`, transcripts and photos; too large) and the per-task glasses logs
(`trials/*.jsonl`, `push_log.csv`). The success and time results can be checked only through
`per_question_results.csv` and the demo video, not re-derived from raw runs.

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
  - Robot-only: the agent reads the starting layout (`initial_scene_khang.json`), which the glasses never update.
  - Ours: the agent reads `live_scene.json`, which the glasses update during the task (`GO2_SCENE` on the robot PC).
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
- The agent runs behind the reported numbers (`robot_stack/qwen_agent/runs/`) are not in the repository because of the large storage consumption.
- With one run per question, the results carry no run-to-run variance.

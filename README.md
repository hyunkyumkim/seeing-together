# Seeing Together: Smart Glasses-Augmented Spatial Memory for Human-Robot Collaboration

**Khang Nguyen, Hyun Kyum Kim**
Collaborators: Gaofeng Dong, Oliver Wang · Advisor: Prof. Mani Srivastava
UCLA ECE M202A, Fall 2026 (Project 1)

**Project page:** [hyunkyumkim.github.io/seeing-together](https://hyunkyumkim.github.io/seeing-together/) (`index.html` in this repo)
**Demo video:** [assets/video/demo.mp4](assets/video/demo.mp4) (1 min, Dec 3, 2026)
**Slides:** [final presentation (Dec 8, 2026)](docs/slides/final-presentation.pdf) · [midterm checkpoint (Nov 10, 2026)](docs/slides/midterm-checkpoint.pdf) · PDFs and `.pptx` sources in [docs/slides/](docs/slides/)
**Reproducing:** [REPRODUCING.md](REPRODUCING.md) (install, smoke tests, replay from saved data, full lab runs, where each result comes from) · **Contributions:** [CONTRIBUTIONS.md](CONTRIBUTIONS.md)

![Seeing Together: one task, start to finish](assets/figures/teaser.gif)

## Summary

A robot only remembers what it has seen, but people move things when the robot isn't looking. In Seeing Together, a person wearing RayNeo X3 Pro smart glasses and a Unitree Go2 share one **time-stamped, object-level scene graph**. When the glasses see an object being moved, that move is written to the shared memory. When someone later asks the robot to find the object, a vision-language agent reads the memory, drives the Go2 to the right desk, and checks the object against a reference photo.

**Result:** across 18 object questions in the lab, the robot found the object **72.2%** of the time with shared memory, against **22.2%** with its own memory only. Mean search time dropped from **81.4 s to 48.3 s (−41%)**.

## Research question

Can a robot find objects more often, and faster, when it keeps a shared, time-aware, object-centric memory built from both human smart-glasses observations and its own observations?

## Final results

**Task.** Objects from a fixed set are moved while the robot is not looking; then the robot is asked to find them.
- **Easy:** 1 object moved to 1 place (6 tasks, 6 questions).
- **Hard:** 2–3 objects or places (8 tasks, 12 object questions).

Both conditions use the same agent, map, and tasks; only the memory differs.

| Condition | What the robot reads |
|---|---|
| Robot-only (baseline) | Static scene graph: only the initial scene it recorded while mapping |
| Seeing Together (ours) | Shared scene graph, updated live by the glasses with time-stamped observations |

| Scenario | #Q | Success, robot-only | Success, ours | Search time (s), robot-only | Search time (s), ours |
|---|---|---|---|---|---|
| Easy | 6 | 1/6 (16.7%) | **4/6 (66.7%)** | 83.66 ± 14.11 | **52.95 ± 15.47** |
| Hard | 12 | 3/12 (25.0%) | **9/12 (75.0%)** | 80.24 ± 27.51 | **46.03 ± 19.18** |
| **Overall** | 18 | 4/18 (22.2%) | **13/18 (72.2%)** | 81.38 ± 23.48 | **48.34 ± 17.88** |

- **Search-time difference:** not significant for Easy (p = 0.094); p = 0.005 for Hard and p < 0.001 overall.
- **Task-level success:** a hard task counts only if every object in it is found. Ours 9/14, robot-only 4/14.
- **Time over successful questions only:** ours 45.70 ± 15.64 s, robot-only 74.17 ± 25.63 s.

Files: [per-question results (CSV)](assets/results/per_question_results.csv), [success rate (PDF)](assets/results/fig1_success_rate.pdf), [search time (PDF)](assets/results/fig2_search_time.pdf), [LaTeX tables](assets/results/results_table.tex).

**Demo run (Dec 3, `robot_stack/qwen_agent/runs/20261203_143310/`).**
1. At 14:30:19 the glasses logged `MOVED orange_bottle: desk_khang -> desk_joseph`.
2. At 14:33:10 the robot was asked "Where is the orange bottle?".
3. `where_is` returned `desk_joseph`, and the robot drove 9.6 m with 0 replans.
4. `take_photo` showed the bottle and `finish(found=true)` closed the task: 51.7 s, first desk checked.

## How it works

![Architecture](assets/figures/fig_arch.svg)

1. **Map (robot).** The Go2 walks the lab once and builds a 5 cm LiDAR occupancy grid. People marked 17 named places on it (desks, sofa, podium, …), each with a stand pose. Every desk becomes a node in the scene graph.
2. **See (glasses).** The glasses stream camera frames and IMU to a laptop hub.
   - Two 15 cm AprilTags on each desk, surveyed in the robot's map, give the glasses' pose in the map frame. The glasses run no SLAM.
   - A 10 cm tag on each object gives the object's position.
   - A move is written after 5 agreeing frames.
3. **Ask.** A person asks in plain language with no location, for example "Find the orange bottle."
4. **Recall and plan (agent).** A VLM agent (Qwen3-VL-8B-Instruct locally, or GPT-4o) reads the memory and drives the robot through tools, one call per turn: `where_is → go_to → take_photo / depth_view → finish`.
5. **Go and check (robot).** A* plans to the desk's stand pose. The robot looks with its front camera or the L515 and compares the view with a reference photo before reporting.

**Memory rule:** every observation keeps its observer, timestamp, and pose. Nothing is overwritten, and the newest observation decides an object's current desk.

![System](assets/figures/fig_system.svg)

More detail (localization math, scene-graph update, navigation, agent loop): [assets/figures/fig_mechanisms.svg](assets/figures/fig_mechanisms.svg).

## Implementation and tech stack

| Part | Implementation | Code |
|---|---|---|
| Glasses app | RayNeo X3 Pro, Android/Kotlin, Camera2. 640×480 JPEG over TCP at 30 fps; IMU ≈110 Hz over UDP; gravity sample attached to each frame | `stream-test/`, `imu-test/`, `android/` |
| Glasses localization | OpenCV ArUco (tag36h11). `solvePnP` (IPPE, then refine) on all anchor corners; optional IMU fix (pitch/roll from gravity, solve heading and position only) | `glasses_memory/geometry.py`, `writer.py`, `live.py` |
| Desk assignment | Anchors in frame within 1 m → that desk; else the desk region containing (x, y); else the nearest desk within 1 m. Commit after 5 agreeing frames; at most 1 obs/s per object | `glasses_memory/writer.py` |
| Shared scene graph | Places → objects → observations (who / when / where; status observed, unknown, missing). `add_observation`, `move_object`, `where_is`, `goal_for_planner`. Saved atomically (`.tmp` + rename) to `live_scene.json` | `memory_unmerge/` |
| Robot driver | Unitree Go2 over WebRTC → ROS 2 Humble in Docker (`go2_robot_sdk`); RealSense L515 on a Raspberry Pi 4 over TCP | `robot_stack/controller/`, `robot_stack/l515/` |
| Mapping | 5 cm grid, height bands (obstacles 0.2–0.6 m, desk tops, shelves), scan-to-map line-up, ArUco re-anchor | `robot_stack/go2_mapper.py`, `go2_maps/` |
| Navigation | A* on a 10 cm grid, 0.28 m clearance, straight legs ≤ 2.5 m, live LiDAR overrides the saved map near the dog, goal = desk stand pose | `robot_stack/go2_nav.py` |
| Console and safety | Web dashboard (:8080), agent API with a 60 s lease, refuses to drive if fallen or sensors are stale; a person's STOP or takeover always wins | `robot_stack/go2_dashboard.py`, `go2_agent.py` |
| VLM agent | Qwen3-VL-8B-Instruct (transformers, local GPU) or GPT-4o (native function calls). 20 tools; full transcript and photos saved per run | `robot_stack/qwen_agent/` |
| Evaluation runner | Two-desk search for the moved object (updated desk, then original desk), with timing and `result.json` | `robot_stack/find_moved.sh`, `qwen_agent/find_moved.py` |

**Shared files**

| File | Contents |
|---|---|
| `glasses_memory/tag_map.json` | Anchor tag poses in the map |
| `pose-test/camera.json` | Glasses camera intrinsics |
| `robot_stack/go2_maps/lab.grid.npz` | Occupancy grid |
| `robot_stack/go2_maps/lab.places.json` | 17 places with photos |
| `live_scene.json` | The shared scene graph |
| `objects/*.jpg` | Reference photos for the six tracked objects (white, orange, green and wooden bottles, red box, grey car) |

**Coordinate frames.** Glasses camera {C} →(PnP)→ anchor tag {A} →(surveyed)→ LiDAR map {M} ←(scan line-up)← Go2 odometry {O}.
An object tag seen at p_C is placed at p_M = T_MA · T_CA⁻¹ · p_C.

## Running the system

All laptop scripts use Python 3.10+. Install the packages with `pip install -r requirements.txt` (OpenCV with contrib, NumPy). The agent has its own conda env: `robot_stack/qwen_agent/setup_env.sh`. On Windows, set `$env:ADB_LIBUSB="1"` before driving the glasses over adb.

1. **Robot console:** `cd robot_stack && ./start_console.sh`, then open http://localhost:8080 and tick **Enable driving**.
   - Use `./start_console.sh --share` if the lab console is already running.
   - Use **Set dog position** after a reboot.
2. **L515 (optional):** `./start_l515.sh`.
3. **Glasses:** start `FrameStreamActivity` on the glasses (see `stream-test/README.md`).
4. **Scene graph:** copy the robot's initial scene into the live file:
   ```bash
   cp memory_unmerge/fixtures/initial_scene.json live_scene.json
   python -m glasses_memory.live --scene live_scene.json --imu-fix
   ```
5. **Ask the robot:**
   ```bash
   ./robot_stack/find_moved.sh                       # timed search for the object the glasses moved
   ./robot_stack/ask_qwen.sh "where is the orange bottle?"
   OPENAI_API_KEY=sk-... ./robot_stack/ask_gpt.sh "where is the orange bottle?"
   ```
   `GO2_SCENE=/path/to/scene.json` points `where_is` at another scene file. Each run is saved under `robot_stack/qwen_agent/runs/<time>/`.

See `robot_stack/README.md` and `glasses_memory/README.md` for every option.

## Tests

**Unit tests (no hardware), 35 tests, all passing on Dec 4, 2026:**

```bash
python -m unittest memory_unmerge.test_scene_graph           # 12: scene graph, moves, history, save/load
python -m unittest glasses_memory.test_writer                # 9: rendered frames with the real calibration
(cd memory && python -m unittest test_store)                 # 8: first memory prototype
(cd robot_stack/qwen_agent && python -m unittest test_find_moved)   # 6: picking the moved object, 2-desk limit
```

**Component tests, from feasibility to integration:**

| Date | Test | Result |
|---|---|---|
| Nov 2 | IMU streaming over Wi-Fi (`imu-test/`) | 20 s runs: 0% loss at ≈109.5 Hz; the app recovers after a Wi-Fi drop |
| Nov 2 | Camera access and AprilTag detection (`camera-test/`) | Tag detected in 18/18 stills at 0.5–3 m and up to 60° |
| Nov 2 | Camera streaming latency (`stream-test/`) | 640×480 over Wi-Fi: 29.8 fps, 0.8% dropped, median/p95 latency 106/133 ms |
| Nov 2 | Live detection while worn | 15 cm tags found in 18–93% of frames at 2 m; 95–100% up to 3 m when the glasses are held still |
| Nov 18 | Calibration and tag pose (`pose-test/`); home test room, 9 positions × 3 placements × 20 frames, tape-measured | RMS 0.27 px. Distance error < 6 cm up to 3 m. Two tags fix the worst cases: 120 → 6 cm at 2 m / 30°, 17 → 5.5 cm at 1 m head-on. Head-on at 3 m still leaves ≈90 cm (tilt ambiguity) |
| Dec 1 | IMU tilt fix (`pose-test/imu_tilt.py`) | Head-on position error 29.3 → 14.2 cm at 2 m and 72.7 → 36.5 cm at 3 m. Vertical spread 26.5 → 0.3 cm at 2 m. IMU-to-frame sync 0.1 ms median |
| Dec 1 | Glasses → scene graph (`glasses_memory/`), monitor test at 1 m | Object position error 1.0 cm mean (1.5–2.0 cm with the IMU fix). Desk moves in both directions after 5 frames; no false moves; nothing written with the anchors hidden |
| Dec 3–4 | End-to-end lab evaluation | See [Final results](#final-results) |

What remains after the IMU fix is sideways (heading) error, which gravity cannot observe. About 6 cm of the 1 m error is a constant offset (the lens sits about 6 cm above the tag centers).

## Plan and timeline

| Task | Owner | Status |
|---|---|---|
| Feasibility: glasses IMU, camera, streaming; Go2 dashboard; lab places | Both | Done (Nov 2) |
| Checkpoint presentation | Both | Done (Nov 10) |
| Camera calibration; tag pose vs tape, one vs two tags | Hyun Kyum | Done (Nov 18) |
| Lab map, memory construction, LLM-controlled navigation | Khang | Done (Nov 24) |
| Persistent scene graph for the lab desks (`memory_unmerge/`) | Khang | Done (Nov 23) |
| Live glasses tag observations into the scene graph (`glasses_memory/`) | Hyun Kyum | Done (Nov 29; live test Dec 1) |
| IMU gravity fix for the head-on tilt ambiguity | Hyun Kyum | Done (Dec 1) |
| End-to-end integration; robot-only vs Seeing Together runs | Both | Done (Dec 3–4) |
| Final presentation and report | Both | Dec 5–11 |

**Scope changes since the proposal.**
- The evaluation compares two conditions, robot-only and Seeing Together. The planned "Naive human + robot" condition was not run.
- The predefined object set is six tagged objects on four desks.

## Response to checkpoint feedback

- **Which objects are recorded before the user asks?** A predefined set. The robot builds the initial memory while mapping, and the glasses update an object when it moves.
- **Compare one tag with two.** Added to the pose test. Two tags reduced the worst errors (120 → 6 cm at 2 m / 30°), so every desk has two anchor tags.
- **Validate in a home test room first?** Approved by the instructor. Tag pose and the IMU fix were measured there against tape; the lab was used for the end-to-end comparison.

## Limitations

- Objects carry AprilTags; there is no open-vocabulary detection.
- The glasses localize only from tags (no visual SLAM), so an observation needs an anchor in view.
- One room, one wearer, six objects.
- Heading error remains at long head-on distances; two tags per desk and oblique views keep it small in practice.
- Shared memory still missed 5 of the 18 questions (robot-only found 2 of those); we have not diagnosed each failure from the logs.
- One physical run per question and condition, so there is no run-to-run variance.

## Repository layout

| Path | Contents |
|---|---|
| `index.html`, `assets/` | Project page: CSS/JS, figures (`assets/figures/`), result files (`assets/results/`), demo video (`assets/video/`) |
| `stream-test/` | Glasses camera streaming (JPEG over TCP) and latency test: Kotlin activity, receiver, results |
| `imu-test/` | Glasses IMU streaming over Wi-Fi: Kotlin app, laptop receiver, 20 s logs |
| `camera-test/` | Glasses camera access and AprilTag detection: Kotlin capture activity, tag scripts, results |
| `pose-test/` | Camera calibration, tag pose accuracy (one vs two tags), and IMU tilt test, with ground truth and raw frames |
| `glasses_memory/` | Glasses → scene graph writer: geometry, live runner (`live.py`), tag map, printable tags, tests; push to the robot PC (`push_scene.ps1`) and lab trial tools (`run_trial.ps1`, `trial_report.py`) |
| `memory_unmerge/` | Persistent shared scene graph (places, objects, observations), lab fixture, tests |
| `memory/` | First shared-memory prototype (schema, store, tests) |
| `robot_stack/` | Go2 stack: driver (Docker/ROS 2), dashboard, mapper, navigation, L515 receiver, lab map and places |
| `robot_stack/qwen_agent/` | VLM agent (Qwen / GPT-4o), tools, prompts, `find_moved.py`; per-run transcripts go to `runs/` (not committed, too large) |
| `objects/` | Reference photos of the tracked objects |
| `map_vis/` | Lab map renders and the mapping animation |
| `live_scene.json` | Scene graph written during the lab runs |
| `evidence_milestone2/` | Feasibility evidence PDFs (Nov 2) |
| `android/` | `AndroidManifest.xml` of the glasses app (project `ImuStream`, package `com.example.imustream`) |
| `requirements.txt` | Python packages for the laptop scripts |
| `docs/slides/` | Midterm checkpoint and final presentation slides (PDF and `.pptx` source) |
| `REPRODUCING.md` | Setup, tested environment, smoke tests, replays, full lab procedure, data description |
| `CONTRIBUTIONS.md` | What each team member did, and the reused code and models |
| `initial_scene_khang.json` | Starting object layout used to reset each lab task |
| `P01_Checkpoint.pdf` | Same file as `docs/slides/midterm-checkpoint.pdf` (kept for an old link) |

All Kotlin files are activities of one Android app. To build it, copy them into the `ImuStream` project and declare them in its manifest.

## Citation

```bibtex
@misc{nguyen2026seeingtogether,
  title  = {Seeing Together: Smart Glasses-Augmented Spatial
            Memory for Human-Robot Collaboration},
  author = {Nguyen, Khang and Kim, Hyun Kyum and Dong, Gaofeng
            and Wang, Oliver and Srivastava, Mani},
  year   = {2026},
  note   = {UCLA ECE M202A, Project 1}
}
```

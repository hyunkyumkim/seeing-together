# Contributions

Team: Hyun Kyum Kim and Khang Nguyen (UCLA ECE M202A, Fall 2026, Project 1).
Collaborators: Gaofeng Dong, Oliver Wang. Advisor: Prof. Mani Srivastava.

> Draft. Each member should check their own section before submission.

## Hyun Kyum Kim — glasses side and the glasses → memory link

| Area | Work | Where |
|---|---|---|
| Glasses app | Android/Kotlin activities on the RayNeo X3 Pro: IMU streaming over UDP, camera capture, 640×480 JPEG streaming over TCP with a gravity sample attached to each frame | `imu-test/`, `camera-test/`, `stream-test/`, `android/` |
| Feasibility tests (Nov 2) | IMU rate and loss, tag detection in stills, streaming latency, live detection while worn | `imu-test/`, `camera-test/`, `stream-test/results/` |
| Calibration and tag pose (Nov 18) | Camera calibration; tag pose vs tape measure in a home test room, one tag vs two tags (9 positions × 3 placements × 20 frames) | `pose-test/` |
| IMU tilt fix (Dec 1) | Pitch and roll from gravity, solve only heading and position; halved head-on error at 2–3 m | `pose-test/imu_tilt.py`, `glasses_memory/geometry.py` |
| Glasses → scene graph writer | Anchor-based localization, desk decision, 5-frame confirmation, observation logging, atomic save with retry; live runner with overlay; synthetic tests | `glasses_memory/writer.py`, `live.py`, `geometry.py`, `test_writer.py` |
| Tags and lab setup | Tag sheets, tag map, monitor test page | `glasses_memory/make_tags.py`, `print/`, `tag_map.json`, `screen_tags.html` |
| Sync and trial tools | Automatic push of the scene file to the robot PC; per-task trial runner; trial report for confirmation and push delay | `glasses_memory/push_scene.ps1`, `run_trial.ps1`, `trial_report.py` |
| Lab runs (Dec 3–4) | Wore the glasses and moved the objects in the end-to-end runs | — |

## Khang Nguyen — robot side, shared memory and evaluation

> TODO (Khang): check and correct this section.

| Area | Work | Where |
|---|---|---|
| Robot stack | Go2 driver over WebRTC in Docker (ROS 2 Humble), web console with safety lease and STOP, L515 receiver | `robot_stack/`, `robot_stack/controller/`, `robot_stack/l515/` |
| Mapping and places | 5 cm LiDAR occupancy grid of the lab, 17 named places with stand poses and photos | `robot_stack/go2_mapper.py`, `go2_maps/` |
| Navigation | A* on a 10 cm grid with 0.28 m clearance, live LiDAR override, go-to-place | `robot_stack/go2_nav.py` |
| Shared scene graph | Places → objects → time-stamped observations; `add_observation`, `move_object`, `where_is`, atomic save; lab fixture; tests | `memory_unmerge/`, `memory/` |
| VLM agent | Qwen3-VL-8B / GPT-4o agent with 20 tools, transcripts per run; timed two-desk search for the moved object | `robot_stack/qwen_agent/`, `robot_stack/find_moved.sh` |
| Evaluation | Lab task design, robot runs for both conditions, per-question results and figures | `assets/results/` |
| Website and demo | Project page (final report), figures, demo video | `index.html`, `assets/` |

## Together

- Proposal, checkpoint presentation (Nov 10) and final presentation.
- Placing the tag boards and objects in the lab; end-to-end trials on Dec 3–4.
- README and final report text.

## Outside work we reused

Android Camera2, OpenCV (ArUco/AprilTag detection, `solvePnP`), NumPy, the Unitree Go2 WebRTC driver
(`robot_stack/controller/go2_robot_sdk`, see its LICENSE), ROS 2 Humble, Qwen3-VL-8B-Instruct
(Hugging Face transformers) and the OpenAI GPT-4o API.

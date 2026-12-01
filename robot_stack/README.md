# Go2 stack

This folder runs the Unitree Go2 in the NESL lab from Docker, and it is what the Seeing Together agent drives.

The dog is `172.17.39.82` on the lab LAN (`172.17.0.0/18`). It allows one WebRTC client. Close the Unitree phone app before starting a driver. The image on this machine is `khang/go2:dev`, which is the same image as `rosrobot:latest` (Ubuntu 22.04, ROS 2 Humble).

Navigation code and the lab map match `/home/nesl/oliver` as of 30 Nov 2026. The occupancy grid is the lab map saved 21 Nov 2026.

## 1. Web console

```bash
cd /home/khang/seeing-together/robot_stack
./start_console.sh
```

That creates container `go2_seeing`, mounts `go2_maps/` at `/maps`, and serves the dashboard at http://localhost:8080. Tick **Enable driving** before the keyboard or an agent can move the dog. STOP on that page always wins.

If the lab console (`go2_test`) is already running, do not start a second driver. Point this project at it:

```bash
./start_console.sh --share
```

`./start_console.sh --reset` restarts the driver in `go2_seeing`. `GO2_DOG`, `GO2_CONTAINER` and `GO2_IMAGE` override the dog address, container name and image.

On the page, **Set dog position** (or `./go2_map.sh here X Y`) lines the dog up with the map after a reboot. `./go2_goto.sh sofa` drives to a saved place without a language model. `./go2_goto.sh` lists the 17 places.

## 2. Ask Qwen or ask GPT

Leave the console running. The agent looks at the map and the camera, then calls `go_to` one step at a time. The route around furniture is the planner in `go2_nav.py`. The model only chooses the goal.

```bash
./ask_qwen.sh "go to the workbench and look for a screwdriver"
```

The first time on this machine, install that model once with `./qwen_agent/setup_env.sh`.

```bash
OPENAI_API_KEY=sk-... ./ask_gpt.sh "go to the workbench and look for a screwdriver"
```

Tools the agent can call: robot status, places, labelled objects, keep-out zones, the map image, `go_to`, `where_is` (read the shared scene JSON and drive to that object's stand pose), short `move`/`turn`, photos, a spin, camera tilt, the L515 depth view, clearance around the body, stand/lie, and relocalize from a printed marker. Point `where_is` at a scene file with `GO2_SCENE=/path/to/scene.json`. Both scripts talk only to http://localhost:8080.

## 3. L515 depth camera

The RealSense L515 on the Raspberry Pi is a second camera. The sender stays on the Pi (`/home/nesl/oliver/l515_go2_pi4_bridge`). This folder runs the receiver inside the driver container.

```bash
./start_l515.sh
```

When sharing the lab console, set the container: `GO2_CONTAINER=go2_test ./start_l515.sh`. The page is http://localhost:8081. `./start_l515.sh --status`, `--logs` and `--stop` check or stop it.

## The map

| File | What it is |
|---|---|
| `go2_maps/lab.grid.npz` | Occupancy grid the planner reads (5 cm cells) |
| `go2_maps/lab.places.json` | 17 standing places, with photos in `go2_maps/lab_places/` |

## The controller

`controller/go2_robot_sdk` is the WebRTC driver source. The running container uses the image already built on this machine. `controller/docker/Dockerfile` is the recipe for that image; building it needs a long download and tens of GB of disk. Prefer the image that is already loaded.

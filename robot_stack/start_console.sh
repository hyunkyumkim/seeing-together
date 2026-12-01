#!/usr/bin/env bash
# Web console for Seeing Together. The lidar driver runs in Docker (image khang/go2:dev,
# the same image as rosrobot). This folder's dashboard, planner and lab map are copied in.
#   ./start_console.sh           start this project's container, or reuse it
#   ./start_console.sh --reset   restart the driver, then the dashboard
#   ./start_console.sh --share   do not start a driver; use the console already on :8080
#
# The dog allows one WebRTC client. If go2_test (the lab console) is already running,
# this script will not start a second one. Use --share, or stop that container first.
set -u
STACK=$(dirname "$(readlink -f "$0")")
DOG=${GO2_DOG:-172.17.39.82}
C=${GO2_CONTAINER:-go2_seeing}
ROS='source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash'
MAP=$STACK/go2_maps/lab.grid.npz
PLACES=$STACK/go2_maps/lab.places.json
MODE=${1:-}

if [ -z "${GO2_IMAGE:-}" ]; then
    if docker image inspect khang/go2:dev >/dev/null 2>&1; then IMAGE=khang/go2:dev
    elif docker image inspect rosrobot:latest >/dev/null 2>&1; then IMAGE=rosrobot:latest
    else
        echo "No Go2 image. Need khang/go2:dev or rosrobot:latest (Ubuntu 22.04, ROS 2 Humble)."
        exit 1
    fi
else
    IMAGE=$GO2_IMAGE
fi

[ -f "$MAP" ] || { echo "No map at $MAP"; exit 1; }
[ -f "$PLACES" ] || { echo "No places at $PLACES"; exit 1; }
echo "Map: $MAP"
echo "     $(date -r "$MAP" '+%Y-%m-%d %H:%M:%S')"
echo "Image: $IMAGE    container: $C    dog: $DOG"

driver_ok() {
    docker exec "$C" bash -c "$ROS && timeout 4 ros2 topic hz /imu 2>/dev/null | grep -q average"
}

wait_for() {
    local secs=$1 what=$2; shift 2
    printf '%s' "$what"
    for _ in $(seq "$secs"); do
        if "$@" >/dev/null 2>&1; then echo " ok"; return 0; fi
        printf '.'; sleep 1
    done
    echo " timed out"; return 1
}

other_driver() {
    local name state
    for name in go2_test go2_khang go2_seeing; do
        [ "$name" = "$C" ] && continue
        state=$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null || true)
        if [ "$state" = "true" ]; then
            echo "$name"
            return 0
        fi
    done
    return 1
}

if [ "$MODE" = "--share" ]; then
    URL=http://localhost:8080
    curl -sf -o /dev/null "$URL/control" || { echo "No console on $URL. Start one with ./start_console.sh"; exit 1; }
    busy=$(other_driver || true)
    echo "Using the console already running at $URL${busy:+ (container $busy)}."
    echo "The dog allows one connection, so this script did not start $C."
    echo "Agent:  ./ask_qwen.sh \"go to the sofa\"     or     ./go2_goto.sh sofa"
    echo "Depth:  GO2_CONTAINER=${busy:-go2_test} ./start_l515.sh"
    exit 0
fi

if busy=$(other_driver); then
    echo "Container $busy is already connected to the dog."
    echo "A second driver cannot connect. Either share that console:"
    echo "  ./start_console.sh --share"
    echo "or stop it, then start this project's container:"
    echo "  docker stop $busy"
    echo "  ./start_console.sh"
    exit 1
fi

wait_for 90 "Waiting for the dog on the network ($DOG)" ping -c1 -W1 "$DOG" \
    || { echo "Dog not reachable. Is it on and on the lab Wi-Fi?"; exit 1; }
wait_for 60 "Waiting for the dog's WebRTC port" nc -z -w1 "$DOG" 9991 \
    || { echo "Dog is up but not accepting connections yet. Try again in a minute."; exit 1; }

if ! docker inspect "$C" >/dev/null 2>&1; then
    echo "Creating driver container $C from $IMAGE..."
    mkdir -p "$STACK/go2_recordings" "$STACK/go2_maps"
    docker run -d --name "$C" --net=host --entrypoint bash \
        -v "$STACK/go2_recordings:/recordings" -v /etc/localtime:/etc/localtime:ro \
        -v "$STACK/go2_maps:/maps" -e MAP_NAME=lab \
        -e ROBOT_IP="$DOG" -e CONN_TYPE=webrtc -e ROS_DOMAIN_ID=78 "$IMAGE" \
        -c "$ROS && ros2 launch go2_robot_sdk robot.launch.py rviz2:=false nav2:=false slam:=false foxglove:=false joystick:=false teleop:=false" >/dev/null
    echo "Patching the driver so the console can read the battery..."
    GO2_CONTAINER=$C "$STACK/patch_driver_battery.sh"
    echo "Restarting the driver so the battery patch loads..."
    docker restart "$C" >/dev/null
elif [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" != "true" ]; then
    echo "Starting driver..."; docker start "$C" >/dev/null
elif [ "$MODE" = "--reset" ]; then
    echo "Restarting driver..."; docker restart "$C" >/dev/null
elif ! driver_ok; then
    echo "Driver not receiving data; restarting it..."; docker restart "$C" >/dev/null
else
    echo "Driver already connected."
fi

wait_for 45 "Waiting for sensor data" driver_ok || {
    echo "Driver still has no data. Close the Unitree app on all phones (only one connection"
    echo "is allowed), then run this again with --reset."; exit 1; }

PY=(go2_keys.py go2_dashboard.py go2_agent.py go2_mapper.py go2_trail.py go2_nav.py
    go2_markers.py go2_examples.py go2_history.py go2_marker_table.py go2_patrol.py)
for f in "${PY[@]}"; do
    [ -f "$STACK/$f" ] || { echo "Missing $STACK/$f"; exit 1; }
    docker cp -q "$STACK/$f" "$C:/root/$f"
done
if docker exec "$C" pgrep -f go2_dashboard.py >/dev/null; then
    docker exec "$C" pkill -f go2_dashboard.py >/dev/null || true
    sleep 1
fi
docker exec -d "$C" bash -c "$ROS && exec python3 /root/go2_dashboard.py 8080 > /tmp/dash.log 2>&1"
URL=http://localhost:8080
wait_for 20 "Starting dashboard" curl -sf -o /dev/null "$URL/control" || {
    echo "Dashboard did not come up. Last lines of its log:"
    docker exec "$C" tail -n 40 /tmp/dash.log 2>/dev/null || true
    exit 1
}
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null; then
    xdg-open "$URL" >/dev/null 2>&1 &
    echo "Opened the dashboard in your browser: $URL (tick Enable driving there to drive)"
else
    echo "Dashboard: $URL (no desktop session here, so open it yourself)"
fi
echo "Line the dog up with the map (Set dog position) before a go_to. The stairwell door is a keep-out."
echo "Terminal keyboard control also works below. Press x to quit."

docker exec -it "$C" bash -c "$ROS && python3 /root/go2_keys.py"

# glasses_memory — glasses → shared memory

Adds what the glasses see to Khang's scene graph (`memory_unmerge`). No change to `memory_unmerge` itself;
only its public methods are used (`add_observation`, `move_object`, `place_containing`, `save/load`).

```
glasses (FrameStreamActivity) --JPEG/TCP--> live.py --> writer.py --> scene.json  <-- Go2 agent (where_is)
```

## How a position is found
1. Each desk has one board with **two 15 cm anchor tags** (IDs 0–7, centers 20 cm apart; the layout tested in `pose-test`).
   Their map poses are in `tag_map.json`.
2. When anchors are in the frame, `solvePnP` on all their corners gives the camera pose in the map frame.
3. Each object has **one 10 cm tag** (IDs 10–15). Its camera-frame position is moved into the map frame with that pose.
4. Desk: anchors of a desk in the same frame and within 1 m → that desk; else the desk region containing (x, y);
   else the nearest desk within 1 m; else position only.
5. A move is written only after **5 frames in a row** agree on the new desk. Observations are stored at most once
   per second per object (`source="glasses_apriltag"`, `observer_id="glasses"`, laptop time).
6. The file is written atomically (`.tmp` + rename), so the Go2 side never reads a half-written file.

No anchor in view → nothing is written (an object position without a map frame is not trusted).
A pose with anchors behind the camera or farther than 6 m is dropped.

`--imu-fix`: pitch and roll come from the glasses' gravity sensor and only heading and position are solved
(see pose-test, IMU tilt test). If that pose does not fit the image (fast head turn), the plain PnP pose is
used. Observations made with it have `source="glasses_apriltag_imu"`.

Home monitor test (Dec 1, `screen_tags.html`, 1 m): object position error 1.0 cm mean without IMU and
1.5–2.0 cm with IMU fix (max 8.7 cm while shaking the head); desk moves in both directions after 5 frames;
no records with anchors hidden; no false moves.

## Files
| File | What |
|---|---|
| `geometry.py` | tag corner models, anchor rotation, camera pose (IPPE/SQPNP + refine), frame changes |
| `writer.py` | `TagMap`, `GlassesMemoryWriter.process_frame(gray, t)`, `save()` |
| `live.py` | runs the writer on the glasses stream or on saved images, overlay window, event log |
| `setup_demo.py` | writes `tag_map.json` (placeholder anchor poses) and a demo scene (6 objects, 4 desks) |
| `make_tags.py` | print sheets: anchors 150 mm IDs 0–7, objects 100 mm IDs 10–15 |
| `screen_tags.html` | monitor test without printing: anchors + object tag at true size, keys 1–4 switch desks |
| `test_writer.py` | synthetic tests (rendered frames, real calibration) |

## Run
```bash
# from the repo root
python -m unittest glasses_memory.test_writer          # 6 tests, no hardware
python -m glasses_memory.setup_demo tagmap               # only if tag_map.json must be regenerated
python -m glasses_memory.setup_demo scene --out demo_scene.json
python -m glasses_memory.live --scene demo_scene.json   # start the glasses app first (see stream-test)
python -m glasses_memory.live --scene demo_scene.json --dry-run   # look only, write nothing

# against Khang's scene (objects grey_car, orange_bottle, red_box, macbook, wooden_bottle, green_bottle = tags 10-15)
copy memory_unmerge\fixtures\initial_scene.json live_scene.json
python -m glasses_memory.live --scene live_scene.json --imu-fix   # tilt from the glasses IMU (pose-test/imu_axes.json)
```

## Before the lab run
- Anchor poses in `tag_map.json` are **placeholders** (desk target from `lab.places.json`, height 0.95 m,
  facing the dog's stand pose, `"measured": false`). Measure each board in the lab and edit `center` / `yaw_deg`.
- `yaw_deg` = direction the tag face points in the map (degrees, counter-clockwise from +x).
- Object first desks in the demo scene are the "robot memory" for the demo; replace with what the Go2 recorded.

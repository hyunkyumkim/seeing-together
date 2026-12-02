# Tag pose accuracy test (home test room)

Measures how accurately the glasses' position is estimated from AprilTags, against tape-measured positions,
and compares one tag with two tags (P14 suggestion). Uses the same 640x480 stream as the live system.

## Setup
- Print `checkerboard_9x6_25mm_letter.pdf` and two pages of `apriltag36h11_id0-3_150mm_letter.pdf` (ID 0, ID 1)
  at 100%. Check the 100 mm scale line. Measure the checkerboard square and the tags' black-square side.
- Tape tag 0 (left) and tag 1 (right) flat on a wall, upright, centers 20 cm (7 7/8 in) apart, same height.
  Mark the midpoint between the two tag centers: this is the reference point.
- Put the glasses on a box so the camera lens is at the height of the reference point. Wear nothing.
- Even indoor light, no glare on the paper, no direct sun.

## Positions (12 x 3 repeats x 20 frames)
Distance d from the reference point to the lens, angle a to the right of the wall's normal (viewer's right).
On the floor: forward = d cos a (from the wall), sideways = d sin a (along the wall, to the right).
Distances 50, 100, 200, 300 cm; angles 0, 30, 60 deg. Re-place the glasses for each repeat.

## Run
```powershell
# 1. calibration: receiver first, then the stream app (640x480)
python grab.py calib
adb shell am start -n com.example.imustream/.FrameStreamActivity --es ip <laptop IP> --ei port 5006 --ei w 640 --ei h 480 --ei q 80
#    hold the checkerboard still, press c; about 20 frames, near/far, tilted, in all image areas; q to quit
python calibrate.py --square-mm <measured>          # RMS below ~0.5 px is good

# 2. pose frames: put the glasses on the mark shown, press g (20 frames), next mark ...
python grab.py pose

# 3. analysis
python tag_pose.py --tag-mm <measured> --spacing-cm <measured>
```
Outputs: `camera.json`, `pose_frames.csv` (every frame), `pose_summary.csv` (per position: detection rate,
distance / angle / position error for one tag and two tags, mean and SD).

Note: with nearly head-on views at 2-3 m, a flat target can give two similar poses (tilted up or down), so
the position error can be much larger than the distance error. Report both.

## Data in this folder
- `calib/`: the 22 checkerboard frames used for `camera.json` (640x480, rotated upright).
- `poses/d<cm>_a<deg>_r<k>/`: 20 frames per placement; 9 positions x 3 placements (Nov 18, home test room).
  200/60, 300/30 and 300/60 were not measured (not enough floor space).
- `pose_frames.csv`, `pose_summary.csv`: output of `tag_pose.py --tag-mm 150 --spacing-cm 20`.

## IMU tilt test (Dec 1, home test room)
The stream app (FrameStreamActivity, imu=1) now sends the gravity sample nearest each frame (magic `FRM2`).
Board: tags 2 (left) and 3 (right), 15 cm, centers 20 cm apart, upright on a wall.
```powershell
python imu_grab.py          # mouse: left click = record, right click = skip; or --auto (beeps, hands-free)
python imu_tilt.py --tag-mm 150 --spacing-cm 20 --ids 2 3
```
`imu_grab.py` records: nodding at 70 cm (sync), 7 head poses at 70 cm (IMU-to-camera axes), head-on 100/200/300 cm x 3.
`imu_tilt.py` compares three estimates of the glasses position:
plain (lowest reprojection error, as above), IMU pick (the PnP solution whose up axis agrees with gravity),
IMU fix (pitch and roll from gravity; only heading and position solved).

| Head-on | Plain | IMU pick | IMU fix | Detected |
|---|---|---|---|---|
| 100 cm | 7.8 ± 2.9 cm | 7.8 ± 2.9 cm | 6.6 ± 1.1 cm | 100% |
| 200 cm | 29.3 ± 12.2 cm | 28.6 ± 11.8 cm | 14.2 ± 8.3 cm | 100% |
| 300 cm | 72.7 ± 14.2 cm | 64.4 ± 13.9 cm | 36.5 ± 20.7 cm | 78% |

- Sync: IMU sample vs frame time median 0.1 ms (95% within 4.4 ms); while nodding the IMU lags about 14 ms.
- Axes: 200 frames, fit residual median 1.25 deg (`imu_axes.json`, used by `glasses_memory --imu-fix`).
- With IMU fix the vertical spread drops from 26.5 to 0.3 cm (200 cm) and from 68.8 to 0.7 cm (300 cm).
  The remaining error is sideways (heading), which gravity cannot observe.
- About 6 cm of the 100 cm error is a constant offset (lens about 6 cm above the tag centers).
- Files: `imu_axes.json`, `imu_frames.csv`, `imu_summary.csv`, and the raw frames with IMU samples in `poses_imu/<item>/` (`frame_###.jpg` + `imu.csv`).

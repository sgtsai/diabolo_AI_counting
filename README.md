# Diabolo Foot-Loop AI Counter

This project is a prototype for counting diabolo foot-loop rotations from a replay video as if the replay were live. The first goal is not offline analysis after the video ends. The score should update frame by frame while the replay plays, so the final count is ready immediately at the 60-second limit.

## Current Status

The project currently has:

- A browser UI for replay-real-time counting.
- A local static server.
- YOLO dataset tools for combining CVAT label exports with the original video.
- One generated YOLO dataset from the current sample video.
- A heuristic label-quality checker for finding suspicious diabolo boxes.

This is still an early prototype. The current dataset is useful for testing the training pipeline, not for final competition-level reliability.

## Project Structure

```text
.
├── index.html
├── app.js
├── styles.css
├── server.py
├── tools/
│   ├── build_yolo_dataset.py
│   └── check_diabolo_labels.py
├── datasets/
│   ├── track_foot_pass_try_yolo/
│   └── track_foot_pass_try_yolo_clean_auto/
├── track_foot_pass_try_local.zip
└── 錄製內容 2026-06-28 095445.mp4
```

## Run The Replay UI

```powershell
python server.py
```

Open:

```text
http://127.0.0.1:8000
```

Basic flow:

1. Load a replay video.
2. Click `Foot Center`, then click the foot/loop center.
3. Use the default gate lines first. They are initialized from the values that produced 19 counts on `reference_videos/train_video_15s.mp4`.
4. If needed, click `Line 1 Start` / `Line 1 End` and `Line 2 Start` / `Line 2 End` to fine-tune the gate.
5. Press `Reset` at the attempt start.
6. Press `Play`.
7. The counter updates while the replay plays.
8. At the time limit, the displayed count is the result.

The current UI uses motion and shape detection as a browser prototype. The count increments when the detected diabolo center crosses line 1, then line 2, then does not fall during the short confirmation window. The planned production path is to replace the browser detector with the trained YOLO model.

## Labeling Standard

For the first YOLO detector, label:

```text
diabolo
```

Use one bounding box around the visible diabolo body. Include motion blur if the blur clearly belongs to the diabolo, but do not include large empty space.

Later labels can add:

```text
front_leg
back_leg
right_stick
left_stick
foot_center
count_event
```

Important: `count_event` is not a box. It is a frame-level event label for the exact frame where a valid count should be added.

## Counting Rule

The score should be counted at the moment the **right stick catches/controls the diabolo**.

The leg-gate pass is not itself the count moment. Instead, it validates that the next right-stick catch belongs to a completed foot-loop cycle.

Example order:

```text
right stick catch  -> count +1
pass through leg gate
left stick throw / release
right stick catch  -> count +1
pass through leg gate
left stick throw / release
right stick catch  -> count +1
```

This means the last counted cycle may end at a right-stick catch without showing another leg-gate pass afterward. The algorithm must not require a leg-gate pass after the final catch.

Recommended state machine:

```text
WAIT_RIGHT_CATCH
  if right_stick_catch:
    count += 1
    state = NEED_LEG_PASS

NEED_LEG_PASS
  if diabolo passes through leg gate:
    state = NEED_RIGHT_CATCH

NEED_RIGHT_CATCH
  if right_stick_catch:
    count += 1
    state = NEED_LEG_PASS
```

Optional extra signal:

```text
NEED_LEG_PASS -> NEED_LEFT_THROW -> NEED_RIGHT_CATCH
```

Use the optional `NEED_LEFT_THROW` state only if the right-stick catch detector creates false counts.

For the first frame of an attempt, decide whether the player starts already eligible for a right-stick catch. In most replay workflows, set:

```text
initial_state = WAIT_RIGHT_CATCH
```

Then count the first right-stick catch shown after the attempt starts.

## Can Codex Help Label?

Yes, but the best workflow is assisted labeling, not fully manual frame-by-frame labeling.

Codex can help with:

- Checking whether labels are valid YOLO format.
- Extracting images from the original video.
- Creating preview images with boxes drawn on top.
- Finding suspicious/misaligned boxes.
- Producing a cleaner subset for training.
- Reviewing specific frames you point to.
- Generating correction scripts for obvious systematic issues.

Codex should not be the only judge for all labels. For official training data, you should still review uncertain frames in CVAT.

## Build Dataset From CVAT Labels + Video

CVAT free export may give labels without images. That is okay if you still have the original video.

## Download Reference Videos

Install dependencies:

```powershell
python -m pip install -r requirements-yolo.txt
```

Download a YouTube reference video:

```powershell
python tools\download_youtube_video.py "https://youtu.be/D13HBGcMa5Q?si=9EwAbKg3KLHjxVcc" --name foot2
```

Output goes to:

```text
reference_videos/
```

For labeling/training, use the default command above. Do not use `--audio-only`, because that downloads only audio and cannot be used for image labels.

The script downloads a ready-to-use `.mp4` video stream by default and avoids ffmpeg merging. If you install ffmpeg and want the best separate video/audio streams merged to MP4, use:

```powershell
python tools\download_youtube_video.py "https://youtu.be/D13HBGcMa5Q?si=9EwAbKg3KLHjxVcc" --name foot2 --merge-best
```

If you only want raw audio, use:

```powershell
python tools\download_youtube_video.py "https://youtu.be/D13HBGcMa5Q?si=9EwAbKg3KLHjxVcc" --name foot2 --audio-only
```

Run:

```powershell
C:\Python314\python.exe tools\build_yolo_dataset.py `
  --zip "track_foot_pass_try_local.zip" `
  --video "錄製內容 2026-06-28 095445.mp4" `
  --out "datasets\track_foot_pass_try_yolo"
```

Output:

```text
datasets/track_foot_pass_try_yolo/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
├── quality_samples/
├── quality_report.json
└── QUALITY_NOTES.md
```

Current generated dataset:

```text
Images: 441
Labels: 441
Class: diabolo
Video: 618 x 600, 30 fps
Duration: about 14.7 seconds
Train: 353 frames
Val: 88 frames
```

## Check Label Quality

Run:

```powershell
C:\Python314\python.exe tools\check_diabolo_labels.py `
  --dataset "datasets\track_foot_pass_try_yolo" `
  --max-distance 95
```

This creates:

```text
datasets/track_foot_pass_try_yolo/label_alignment_check.csv
datasets/track_foot_pass_try_yolo/label_alignment_summary.json
datasets/track_foot_pass_try_yolo/quality_samples/auto_check_bad/
datasets/track_foot_pass_try_yolo_clean_auto/
```

The checker uses a simple cyan-object heuristic for the current blue diabolo video. It is useful for finding obvious mistakes, but it can produce false positives.

Current result:

```text
Total frames checked: 441
Suspicious frames: 61
Clean auto subset: 380 frames
```

Use `datasets/track_foot_pass_try_yolo_clean_auto` for a safer first training test.

## Dataset Quality Notes

The current dataset is not enough for a strong model because:

- It is only about 14.7 seconds.
- It comes from one continuous clip.
- The background, player, clothing, camera angle, and diabolo color are not diverse.
- Some boxes need review.
- Box size varies very little, likely because of interpolation.

Recommended next dataset target:

```text
Phase 1:
10-20 minutes of video
800-1,500 good labeled frames
diabolo class only

Phase 2:
45-90 minutes of video
5,000-10,000 labeled frames
multiple players/backgrounds/colors

Phase 3:
3-5 hours of video
20,000-50,000 labeled frames
competition-level reliability
```

## Recommended Model Path

Start with YOLO detection for the diabolo only:

```text
Input frame
-> YOLO diabolo detector
-> bbox center
-> geometric tracking around foot center
-> count loops
```

Do not train a model to output the final count directly at first. Train object detection first, then keep counting as trajectory logic.

Recommended first model:

```text
YOLO nano/small detection model
class: diabolo
image size: 640 or 960
```

Use the smaller model if you need real-time speed on a laptop. Use a small/medium model if running on GPU or server.

## Easy YOLO Training

Install Ultralytics in a Python 3.10-3.12 environment:

```powershell
python -m pip install -r requirements-yolo.txt
```

Combine the current datasets:

```powershell
python tools\combine_yolo_datasets.py
```

Train on the combined dataset:

```powershell
python tools\train_yolo.py
```

Equivalent explicit command:

```powershell
python tools\train_yolo.py `
  --data datasets\diabolo_combined_yolo\data.yaml `
  --model models\pretrained\yolo11n.pt `
  --epochs 80 `
  --imgsz 640 `
  --name diabolo_yolo11n
```

If you have a CUDA GPU:

```powershell
python tools\train_yolo.py --device 0
```

If you only have CPU:

```powershell
python tools\train_yolo.py --device cpu --epochs 30
```

After training, the best model should be saved under:

```text
runs/detect/diabolo_yolo11n/weights/best.pt
```

Because the current dataset is small, use this first training run only to confirm the pipeline works. A high validation score on this dataset does not prove the model is ready for new videos.

Important: this YOLO training teaches the AI only:

```text
Where is the diabolo?
```

It does not directly teach:

```text
Was this a valid count?
Was this a failed catch?
Did the trace complete a cycle?
```

Counting is handled by a second layer: a trajectory/state-machine algorithm using the detected diabolo center over time.

## How To Teach Counting

The recommended architecture is:

```text
YOLO diabolo detector
-> one diabolo center per frame
-> trajectory smoothing / short missing-frame recovery
-> cycle state machine
-> count
```

For the first counting prototype, use only the diabolo trajectory:

```text
1. Detect diabolo center in each frame.
2. Manually set or estimate the foot/loop center.
3. Convert each diabolo center into an angle around that center.
4. Count when the angle completes a full cycle and returns to the expected catch side.
5. If the player fails to catch and the trajectory does not complete a cycle, do not count.
```

The failed-catch section in `foot2` is useful. It should teach/evaluate the counting logic that a broken/non-circular trace must not increase the count. For this, you do not necessarily need a new YOLO class. You need frame/event annotations or evaluation notes such as:

```text
valid_count_frame
failed_catch_range
attempt_start_frame
attempt_end_frame
```

Start simple:

```text
diabolo detection model + manual foot center + cycle algorithm
```

If the cycle algorithm fails often, then add more labels:

```text
front_leg or foot_center
right_catch_zone
```

## Two-Line Cycle Counter

Current proposed counting logic:

```text
1. Diabolo crosses the left-stick-to-leg line segment from below to above.
2. Then diabolo crosses the right-stick-to-leg line segment from above to below.
3. In the following frames, the diabolo must not fall below the ground threshold.
4. If all three conditions are true, count +1.
```

This uses only the diabolo prediction center plus three manually supplied points:

```text
left_stick point
right_stick point
leg point
```

Preferred mode: draw the two gate line segments directly, like the red lines in the reference image. Use normalized `x1,y1,x2,y2` coordinates:

```powershell
python tools\count_cycles_from_predictions.py `
  --labels runs\predict\diabolo\labels `
  --line1 0.34,0.38,0.43,0.58 `
  --line2 0.49,0.38,0.57,0.61 `
  --line1-direction below_to_above `
  --line2-direction above_to_below `
  --ground-y 0.92
```

Run prediction first:

```powershell
python tools\predict_yolo.py --source reference_videos\train_video_15s.mp4 --device cpu --conf 0.10 --iou 0.25 --max-det 1 --save-txt --save-conf
```

Older point-based mode is also supported. Points are normalized `0..1` coordinates:

```powershell
python tools\count_cycles_from_predictions.py `
  --labels runs\predict\diabolo\labels `
  --left-stick 0.30,0.40 `
  --right-stick 0.72,0.38 `
  --leg 0.50,0.78 `
  --ground-y 0.92
```

Outputs:

```text
runs/counting/cycle_events.json
runs/counting/cycle_trace.csv
```

Tune these values per video:

```text
--max-line-distance
--min-motion
--confirm-frames
--cooldown
--ground-y
--fill-gaps
```

If the true answer is higher than the algorithm output, common causes are missed YOLO detections during line crossing, line coordinates that are too tight, or cooldown/confirmation being too strict.

For example, if the true answer is `20` but the script outputs `13`, try:

```powershell
python tools\count_cycles_from_predictions.py `
  --labels runs\predict\diabolo\labels `
  --line1 0.34,0.38,0.43,0.58 `
  --line2 0.49,0.38,0.57,0.61 `
  --line1-direction below_to_above `
  --line2-direction above_to_below `
  --max-line-distance 0.28 `
  --min-motion 0.008 `
  --confirm-frames 3 `
  --cooldown 4 `
  --fill-gaps 5 `
  --ground-y 0.92
```

Then inspect:

```text
runs/counting/cycle_events.json
runs/counting/cycle_trace.csv
```

## Train On Google Colab

CPU training on a laptop is slow. For faster training, use Google Colab with a GPU.

Create the Colab-ready dataset zip locally:

```powershell
python tools\export_colab_dataset.py
```

This creates:

```text
exports/colab/diabolo_dataset_colab.zip
```

Upload this zip to Google Drive, usually:

```text
MyDrive/diabolo_dataset_colab.zip
```

Then open the notebook:

```text
notebooks/diabolo_yolo_colab.ipynb
```

In Colab:

1. `Runtime` -> `Change runtime type` -> choose `T4 GPU`.
2. Mount Google Drive.
3. Unzip `diabolo_dataset_colab.zip` to `/content`.
4. Install Ultralytics.
5. Train YOLO.
6. Copy `best.pt` back to Google Drive.

The important Colab training cell is:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model.train(
    data="/content/diabolo_dataset/data.yaml",
    epochs=30,
    imgsz=640,
    batch=16,
    device=0,
    project="/content/runs/detect",
    name="diabolo_yolo11n",
    patience=10,
    plots=True,
)
```

After training, save the model:

```python
!cp /content/runs/detect/diabolo_yolo11n/weights/best.pt /content/drive/MyDrive/diabolo_best.pt
```

Download `diabolo_best.pt` from Google Drive and place it in this project, for example:

```text
models/diabolo_best.pt
```

## Run Prediction

Put the trained model here:

```text
models/diabolo_best.pt
```

Run prediction on the validation images:

```powershell
python tools\predict_yolo.py --device cpu
```

Run prediction on a video:

```powershell
python tools\predict_yolo.py --source reference_videos\train_video_15s.mp4 --device cpu
```

Save YOLO-format prediction text files with confidence scores:

```powershell
python tools\predict_yolo.py --source reference_videos\train_video_15s.mp4 --device cpu --save-txt --save-conf
```

For this game there is only one active diabolo, so prediction defaults to:

```text
max_det = 1
iou = 0.45
```

If you see duplicate overlapping boxes, use a lower IoU threshold:

```powershell
python tools\predict_yolo.py --source reference_videos\train_video_15s.mp4 --device cpu --iou 0.25 --max-det 1
```

Prediction outputs are saved under:

```text
runs/predict/diabolo/
```

The prediction script deletes the previous `runs/predict/diabolo/` folder before each run, so the folder contains only the current prediction result. To keep older outputs, add:

```powershell
python tools\predict_yolo.py --keep-old
```

For each detection, YOLO provides:

```text
class id
class name
confidence score
xyxy pixel box: x1, y1, x2, y2
xywh pixel box: center_x, center_y, width, height
normalized xywh box: center_x, center_y, width, height in 0..1
```

For the counter, the most important values are the detected diabolo center:

```text
center_x = (x1 + x2) / 2
center_y = (y1 + y2) / 2
confidence
```

## Test One Box Per Image

For the counting pipeline, each frame should ideally provide exactly one active diabolo box. Run:

```powershell
python tools\test_one_box_per_image.py --device cpu
```

This prints:

```text
exactly one box
zero boxes
multiple boxes
```

and writes:

```text
runs/predict/one_box_report.csv
```

To reveal duplicate detections more aggressively:

```powershell
python tools\test_one_box_per_image.py --device cpu --conf 0.15 --max-det 10
```

To test the stricter counting setting:

```powershell
python tools\test_one_box_per_image.py --device cpu --conf 0.15 --max-det 1
```

## Training Data Rule

Avoid random train/val split on adjacent video frames. Consecutive frames are too similar, so random splitting can make validation look better than it really is.

Better:

- Split by video when you have multiple videos.
- For one video, use chronological split as this project currently does.
- Always test on a video not used for training.

## Next Steps

1. Review the suspicious frames in:

```text
datasets/track_foot_pass_try_yolo/quality_samples/auto_check_bad/
```

2. Fix bad boxes in CVAT.
3. Export labels again.
4. Rebuild the dataset with `tools/build_yolo_dataset.py`.
5. Train a first YOLO `diabolo` detector.
6. Plug the detector into the replay UI.
7. Add leg/stick/event labels only after diabolo detection is stable.

## Notes On Dependencies

This project installed OpenCV locally into:

```text
.deps/
```

The scripts add `.deps` to `sys.path`, so they can run without installing OpenCV globally.

## Virtual Environment

A local virtual environment can be created with:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install YOLO training dependencies:

```powershell
python -m pip install -r requirements-yolo.txt
```

The current `.venv` was created with Python 3.14. If PyTorch or Ultralytics installation fails, recreate the venv with Python 3.12 because YOLO training packages are usually most stable on Python 3.10-3.12.

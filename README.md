# Smart Parking with Ultralytics Region Counter

This project demonstrates vehicle and person detection in a parking-lot video using an Ultralytics YOLO model and the Ultralytics `RegionCounter` solution. It monitors two polygon regions, overlays the regions on each frame, and reports the number of tracked cars detected inside each region.

The repository includes the detection script, a coordinate-selection helper, a sample video, and several trained-model export formats.

## Project description

`smart-parking.py` reads `parkinglot.mp4`, runs object detection with `smart-parking-space.pt`, and tracks detections with ByteTrack. For each of the two configured regions, the script fills the polygon, draws its boundary, and displays a car count. People are shown with red boxes while other detections, primarily cars, use green boxes.

The processed frames are written to `region_counting_output.avi`, and the result is also displayed in an OpenCV window. Press `q` to stop processing.

The trained model is a YOLO26n detector with two classes:

| Class ID | Class name |
| --- | --- |
| 0 | car |
| 1 | person |

The repository also contains a TensorFlow SavedModel directory and FP16/FP32 TFLite exports in `best_saved_model/`.

## Files

| File | Purpose |
| --- | --- |
| `smart-parking.py` | Processes the sample video and counts cars in two regions. |
| `Click-to-Get_Coordinates_cv2.py` | Opens a video frame and lets you click polygon vertices. |
| `parkinglot.mp4` | Included sample parking-lot footage. |
| `smart-parking-space.pt` | Primary YOLO PyTorch model used by the counting script. |
| `best_saved_model/` | TensorFlow SavedModel and TFLite exports generated from the trained model. |

## Requirements

- Python 3.9 or later
- OpenCV (`opencv-python`)
- NumPy
- Ultralytics

Install the Python packages:

```bash
python -m pip install -U ultralytics opencv-python numpy
```

Run the scripts from the repository root so that relative paths resolve correctly.

## Quick start

Run the region-counting demo:

```bash
python smart-parking.py
```

The script will:

1. Open `parkinglot.mp4`.
2. Load `smart-parking-space.pt`.
3. Track detections with `bytetrack.yaml`.
4. Count tracked cars in `region-01` and `region-02`.
5. Display the annotated video and save `region_counting_output.avi`.

## Configure the counting regions

The current polygons are configured near the top of `smart-parking.py`:

```python
region_points = {
    "region-01": [(1918, 485), (1918, 499), (1919, 291), (1, 287), (0, 485)],
    "region-02": [(1918, 888), (1, 854), (2, 555), (1919, 569), (1919, 888)],
}
```

These coordinates correspond to a 1920-pixel-wide video frame. The region points must be expressed in the original video resolution, not scaled display dimensions.

To create or adjust polygons, run:

```bash
python Click-to-Get_Coordinates_cv2.py
```

The helper opens the first frame of `parkinglot.mp4` and accepts left-clicks on the video image:

- Left-click: add a point
- `u`: undo the last point
- `r`: reset all points
- `q` or `Esc`: finish and print the points

Copy the printed `region_points` list into `smart-parking.py`. Add multiple named regions to the dictionary if you need to count additional parking areas.

## Key settings

You can adjust these values in `smart-parking.py`:

| Setting | Default | Description |
| --- | --- | --- |
| `model` | `smart-parking-space.pt` | YOLO model used for detection. |
| `tracker` | `bytetrack.yaml` | Ultralytics/ByteTrack tracker configuration. |
| `conf` | `0.10` | Minimum detection confidence. |
| `iou` | `0.70` | IoU threshold for non-max suppression. |
| `imgsz` | `640` | Image size used for model inference. |
| `region_fill_opacity` | `0.3` | Transparency of the region overlay. |
| `line_width` | `2` | Thickness of boxes, region boundaries, and text elements. |

To process another video or webcam, change `parkinglot.mp4` in both scripts. For a webcam, use `0` as the video path in the coordinate helper.

## Output

- Annotated live preview: OpenCV window titled `Region Counting`
- Saved output: `region_counting_output.avi`
- Console output: video resolution and per-frame Ultralytics results

The helper script prints region coordinates in the Python-friendly format expected by `RegionCounter`.

## Model exports

`best_saved_model/` contains:

- TensorFlow SavedModel files
- `best_float16.tflite`
- `best_float32.tflite`
- Model metadata in `metadata.yaml`

The counting script currently uses the PyTorch `.pt` checkpoint; the other exports are available for deployments that support TensorFlow or TensorFlow Lite.

## License

The trained model metadata identifies the model license as [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.en.html). Review that license and Ultralytics licensing requirements before commercial or redistributive use.

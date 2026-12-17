import cv2                                                      # import cv2 for image processing
import numpy as np                                              # import numpy for numerical operations
from ultralytics import solutions                               # import solutions from ultralytics for object counting
from ultralytics.solutions.solutions import SolutionAnnotator   # import SolutionAnnotator from ultralytics for drawing annotations on the video frames

# Read the video file and get the first frame
cap = cv2.VideoCapture("parkinglot.mp4")

#  Check if the video file was opened successfully
assert cap.isOpened(), "Error reading video file"

# Define the region points for counting objects crossing a box
region_points = {
    "region-01": [(1918, 485), (1918, 499), (1919, 291), (1, 287), (0, 485)],
    "region-02": [(1918, 888), (1, 854), (2, 555), (1919, 569), (1919, 888)],
}

# Set the opacity for the region fill (0.0 to 1.0)
region_fill_opacity = 0.3

# Define colors for detections and people
detection_color = (0, 255, 0)  # Green in OpenCV's BGR format
person_color = (0, 0, 255)     # Red in OpenCV's BGR format

# Get the original video dimensions
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, 
                                       cv2.CAP_PROP_FRAME_HEIGHT, 
                                       cv2.CAP_PROP_FPS))
print(f"Video Resolution: {w}x{h}, FPS: {fps}")

# Create a VideoWriter object to save the output video
video_writer = cv2.VideoWriter("region_counting_output.avi",
                               cv2.VideoWriter_fourcc(*"mp4v"),
                               fps, (w, h))

# Fit video frame to screen size for display
try:
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()
    screen_w = ctypes.windll.user32.GetSystemMetrics(0)
    screen_h = ctypes.windll.user32.GetSystemMetrics(1)
except Exception:
    screen_w, screen_h = 1920, 1080 
    print("Failed to get screen metrics. Using default values.")

# Calculate the scaling factor to fit the video frame within the screen dimensions
scale = min(1.0, screen_w / w, screen_h / h)
display_size = (max(1, int(w * scale)), max(1, int(h * scale)))
window_name = "Region Counting"

# Initialize region counter object
regioncounter = solutions.RegionCounter(
    show=False,                     # display is handled below
    region=region_points,           # pass region points
    model="smart-parking-space.pt", # specify the YOLO model to use
    line_width=2,                   # Adjust the line width for bounding boxes and text display
    tracker="bytetrack.yaml",       # specify the tracker configuration
    conf=0.10,                      # confidence threshold for detections
    iou=0.70,                       # Intersection over Union threshold for non-max suppression
    show_labels=True,               # whether to show labels on detected objects
    imgsz=640,                      # image size for model inference
)

# Process video frames
while cap.isOpened():
    success, im0 = cap.read()

    # Check if the frame was read successfully
    if not success:
        print("Video frame is empty or processing is complete.")
        break

    # Keep an unannotated frame for drawing after the counter has run.
    display_image = im0.copy()
    results = regioncounter(im0)
    results.plot_im = display_image

    # Tint the regions after detection so the fill does not affect inference.
    overlay = results.plot_im.copy()
    for region in regioncounter.counting_regions:
        points = np.array(region["polygon"].exterior.coords, dtype=np.int32)
        cv2.fillPoly(overlay, [points], region["region_color"])
    cv2.addWeighted(overlay, region_fill_opacity, results.plot_im, 1 - region_fill_opacity, 0, results.plot_im)

    # Draw people in a different color from other detections.
    annotator = SolutionAnnotator(results.plot_im, line_width=regioncounter.line_width)
    for box, cls, track_id, conf in zip(
        regioncounter.boxes, regioncounter.clss, regioncounter.track_ids, regioncounter.confs
    ):
        annotator.box_label(
            box,
            label=regioncounter.adjust_box_label(cls, conf, track_id),
            color=person_color if regioncounter.names[int(cls)].lower() == "person" else detection_color,
        )

    # Draw the counting regions and their counts on the frame.
    for region in regioncounter.counting_regions:
        polygon = region["polygon"]
        annotator.draw_region(polygon.exterior.coords, region["region_color"], regioncounter.line_width * 2)
        centroid = polygon.centroid
        x, y = int(centroid.x), int(centroid.y)
        annotator.adaptive_label(
            (x, y, x, y),
            label=f"Cars Count: {results.region_counts[region['name']]}",
            color=region["region_color"],
            txt_color=region["text_color"],
            margin=regioncounter.line_width * 4,
            shape="rect",
        )
    
    # Update the results.plot_im with the annotated frame
    results.plot_im = annotator.result()

    # Display the results
    print(results)

    # Write the processed frame to the output video
    video_writer.write(results.plot_im)
    
    # Resize the frame for display if necessary and show it in a window
    display_frame = cv2.resize(results.plot_im, display_size) if scale < 1.0 else results.plot_im
    
    # Display the frame in a window
    cv2.imshow(window_name, display_frame)
    
    # Press 'q' to quit (adjust waitKey delay for playback speed)
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

# Release resources 
cap.release()
video_writer.release()
cv2.destroyAllWindows()
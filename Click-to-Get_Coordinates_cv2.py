import ctypes
import cv2

# Replace with your video path or 0 for webcam
video_path = "parkinglot.mp4"

# Window name for the coordinate selection
WINDOW = "Select Region Points"

# Read the video file and get the first frame
cap = cv2.VideoCapture(video_path)
success, original = cap.read()
cap.release()

# Check if the video was read successfully
if not success:
    print("Failed to read video.")
    raise SystemExit(1)

# Get the original video dimensions
h, w = original.shape[:2]
print(f"Video resolution: {w}x{h}")

# Fit the display to the screen (leaving room for title bar/taskbar)
try:
    ctypes.windll.user32.SetProcessDPIAware()
    screen_w = ctypes.windll.user32.GetSystemMetrics(0)
    screen_h = ctypes.windll.user32.GetSystemMetrics(1)
except Exception:
    screen_w, screen_h = 1920, 1080
scale = min(1.0, (screen_w * 0.95) / w, (screen_h * 0.85) / h)
disp_size = (int(w * scale), int(h * scale))

# List to store the selected points in original video coordinates
points = []

# Function to redraw the canvas with selected points and lines
def redraw():
    canvas = cv2.resize(original, disp_size) if scale < 1.0 else original.copy()
    pts = [(int(x * scale), int(y * scale)) for x, y in points]
    for i, (dx, dy) in enumerate(pts):
        cv2.circle(canvas, (dx, dy), 5, (0, 255, 0), -1)
        cv2.putText(canvas, f"{points[i][0]},{points[i][1]}", (dx + 10, dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if i > 0:
            cv2.line(canvas, pts[i - 1], (dx, dy), (255, 0, 0), 2)
    cv2.putText(canvas, "L-click: add | u: undo | r: reset | q/Esc: finish", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow(WINDOW, canvas)

# Mouse callback function to handle clicks
def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        ox = min(max(int(round(x / scale)), 0), w - 1)
        oy = min(max(int(round(y / scale)), 0), h - 1)
        points.append((ox, oy))
        print(f"Clicked: ({ox}, {oy}) | All points: {points}")
        redraw()

# Create a window for selecting points
cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

# Set the mouse callback for the window
cv2.setMouseCallback(WINDOW, click_event)
redraw()

# Main loop to handle user input
print("Click to select points. u=undo, r=reset, q/Esc=finish.")
while True:
    # Wait for a key press and handle actions
    key = cv2.waitKey(50) & 0xFF
    # Handle key actions
    if key in (ord("q"), 27):
        break
    # Handle undo and reset actions
    if key == ord("u") and points:
        points.pop()
        redraw()
    # Handle reset action
    elif key == ord("r"):
        points.clear()
        redraw()
    # Check if the window is still open
    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        break
# Close the window and clean up
cv2.destroyAllWindows()

# Print the selected points for use in the Ultralytics code
print("\nCopy this into your Ultralytics code:")
print(f"region_points = {points}")
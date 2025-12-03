import cv2
import cvzone
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8s.pt")  # Replace with your custom cow model if available

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Vertical line
line_x = 640
line_color = (0, 255, 255)  # Yellow
line_thickness = 3

# Entry counters
cow_count = 0
person_count = 0

# Track which IDs have crossed the line
crossed_ids = set()

while True:
    success, frame = cap.read()
    if not success:
        print("❌ Frame read error")
        break

    # Draw the vertical line
    cv2.line(frame, (line_x, 0), (line_x, 720), line_color, line_thickness)

    # YOLO tracking
    results = model.track(frame, persist=True, conf=0.5)

    # Count cows currently detected
    cows_current_frame = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # Object ID for individual tracking
            obj_id = int(box.id) if getattr(box, "id", None) is not None else None

            label = model.names[cls]

            # Only cows and persons
            if label not in ["cow", "person"]:
                continue

            # Draw bounding box
            cvzone.cornerRect(frame, (x1, y1, x2 - x1, y2 - y1), l=15, t=3, colorC=(0, 255, 255))
            cvzone.putTextRect(frame, f"{label} {conf:.2f}", (x1, y1 - 5),
                               scale=0.8, thickness=1, colorB=(0, 255, 255))

            # Center of object
            cx = (x1 + x2) // 2

            # Count each object individually when crossing the vertical line
            if obj_id and obj_id not in crossed_ids:
                if cx > line_x - 10 and cx < line_x + 10:
                    if label == "cow":
                        cow_count += 1
                    elif label == "person":
                        person_count += 1
                    crossed_ids.add(obj_id)

            # Add cow ID to the list for "walking together" display
            if label == "cow":
                cows_current_frame.append(obj_id if obj_id else f"{x1}_{y1}")

    # Display counts
    cv2.putText(frame, f"Cows Entered: {cow_count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
    cv2.putText(frame, f"Persons Entered: {person_count}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    # Display number of cows walking together (current frame)
    if len(cows_current_frame) > 1:
        cv2.putText(frame, f"Cows Walking Together: {len(cows_current_frame)}", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
    elif len(cows_current_frame) == 1:
        cv2.putText(frame, f"Cows Walking Alone: 1", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    # Show video
    cv2.imshow("Smart Cow Monitoring System", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
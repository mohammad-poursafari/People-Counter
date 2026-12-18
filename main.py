import os
os.environ["YOLO_VERBOSE"] = "False"

import cv2
from ultralytics import YOLO

# Load the YOLOv8n model (lightweight and fast version)
model = YOLO("yolov8n.pt")

# Disable verbose logging to keep the terminal clean
model.verbose = False

# Initialize the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("People Counter started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror the frame horizontally (like a selfie camera)
    frame = cv2.flip(frame, 1)

    # Run the model on the current frame
    # class 0 corresponds to 'person' in the COCO dataset
    results = model(frame, classes=[0], verbose=False)

    # Count the number of detected persons
    person_count = len(results[0].boxes)

    # Draw bounding boxes and labels on the frame
    annotated_frame = results[0].plot()

    # Display the person count on the frame
    cv2.putText(
        annotated_frame,
        f"People: {person_count}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )

    # Show the resulting frame
    cv2.imshow("People Counter", annotated_frame)

    # Exit the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
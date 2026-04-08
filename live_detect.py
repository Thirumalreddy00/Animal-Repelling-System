from ultralytics import YOLO
import cv2
import winsound
import time
from datetime import datetime
import csv
import os

# Load model
model = YOLO("yolov8n.pt")

# Allowed animals only
allowed_animals = {"dog", "cow", "horse", "elephant", "bear"}

def get_action(animal_name):
    animal_name = animal_name.lower()

    if animal_name == "dog":
        return "Ultrasonic Sound"
    elif animal_name == "cow":
        return "Flash Light"
    elif animal_name == "horse":
        return "Buzzer + Light"
    elif animal_name == "elephant":
        return "Water Spray + Siren"
    elif animal_name == "bear":
        return "Strong Alarm"
    else:
        return "No action"

# File setup
csv_file = "detection_history.csv"
screenshot_folder = "static/detected_frames"

# Create folders/files if not present
os.makedirs(screenshot_folder, exist_ok=True)

if not os.path.exists(csv_file):
    with open(csv_file, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Animal", "Confidence", "Action", "Date", "Time", "Screenshot"])

last_alert_time = 0
last_saved_time = 0
alert_gap_seconds = 2
save_gap_seconds = 3

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame")
        break

    results = model(frame)
    result = results[0]

    boxes = result.boxes
    names = result.names

    detected_animal = False

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = names[cls_id].lower()

            if conf < 0.60:
                continue

            if label not in allowed_animals:
                continue

            action = get_action(label)
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Action: {action}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                "ALERT: Animal Detected",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

            current_time = time.time()

            if current_time - last_alert_time > alert_gap_seconds:
                winsound.Beep(1000, 500)
                last_alert_time = current_time

            if current_time - last_saved_time > save_gap_seconds:
                now = datetime.now()
                date_str = now.strftime("%d-%m-%Y")
                time_str = now.strftime("%I-%M-%S_%p")
                display_time = now.strftime("%I:%M:%S %p")

                screenshot_name = f"{label}_{date_str}_{time_str}.jpg"
                screenshot_path = os.path.join(screenshot_folder, screenshot_name)

                cv2.imwrite(screenshot_path, frame)

                with open(csv_file, mode="a", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow([
                        label,
                        f"{conf:.2f}",
                        action,
                        date_str,
                        display_time,
                        screenshot_name
                    ])

                print(f"Saved: {label}, {conf:.2f}, {action}, {date_str}, {display_time}, {screenshot_name}")
                last_saved_time = current_time

            detected_animal = True
            break

    if not detected_animal:
        cv2.putText(
            frame,
            "Status: Monitoring... No valid animal",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

    cv2.imshow("Live Animal Repelling System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
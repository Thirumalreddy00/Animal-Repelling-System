from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8n.pt")

# Image path
image_path = "uploads/test.jpg"

# Function to decide repellent action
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
        return "General Warning Alert"

# Run detection
results = model(image_path)
result = results[0]

# Read image
img = cv2.imread(image_path)

names = result.names
boxes = result.boxes

found_valid = False
detected_animal = None
detected_conf = 0.0
action = "No action"

if boxes is not None and len(boxes) > 0:
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])

        if conf < 0.50:
            continue

        found_valid = True
        label = names[cls_id]
        detected_animal = label
        detected_conf = conf
        action = get_action(label)

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(
            img,
            f"{label} {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            img,
            f"Action: {action}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

        break

if not found_valid:
    cv2.putText(
        img,
        "No reliable detection",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

cv2.imshow("Animal Detection Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Detected objects:")
if found_valid:
    print(f"Animal: {detected_animal}")
    print(f"Confidence: {detected_conf:.2f}")
    print(f"Repellent Action: {action}")
else:
    print("No reliable detection found")
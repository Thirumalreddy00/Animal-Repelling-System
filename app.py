from flask import Flask, render_template, request, url_for, Response, jsonify, redirect, session
from ultralytics import YOLO
from database import init_db, get_connection
from authlib.integrations.flask_client import OAuth
from dotenv import load_dotenv
import os
import cv2
import time
import threading
from datetime import datetime

try:
    import winsound
except ImportError:
    winsound = None

load_dotenv()
app = Flask(__name__)
app.secret_key = "animal_repelling_secret_key"
oauth = OAuth(app)

google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={
        "scope": "openid email profile"
    }
)

UPLOAD_FOLDER = "static/uploads"
SCREENSHOT_FOLDER = "static/detected_frames"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(SCREENSHOT_FOLDER, exist_ok=True)

init_db()

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = YOLO("yolov8n.pt")
allowed_animals = {"dog", "cow", "horse", "elephant", "bear"}

camera = None
camera_running = False
camera_lock = threading.Lock()

latest_detection = None
last_alert_time = 0
last_saved_time = 0
alert_gap_seconds = 2
save_gap_seconds = 3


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


def save_detection(label, conf, action, frame):
    global last_saved_time, latest_detection

    current_time = time.time()
    if current_time - last_saved_time < save_gap_seconds:
        return

    now = datetime.now()
    date_str = now.strftime("%d-%m-%Y")
    time_str_file = now.strftime("%I-%M-%S_%p")
    display_time = now.strftime("%I:%M:%S %p")
    full_display_time = now.strftime("%d-%m-%Y %I:%M:%S %p")

    screenshot_name = f"{label}_{date_str}_{time_str_file}.jpg"
    screenshot_path = os.path.join(SCREENSHOT_FOLDER, screenshot_name)
    cv2.imwrite(screenshot_path, frame)

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO detections (animal, confidence, action, date, time, screenshot)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (label, float(f"{conf:.2f}"), action, date_str, display_time, screenshot_name))
    conn.commit()
    conn.close()

    latest_detection = {
        "animal": label,
        "confidence": f"{conf:.2f}",
        "action": action,
        "time": full_display_time,
        "image": url_for("static", filename=f"detected_frames/{screenshot_name}")
    }

    last_saved_time = current_time


def read_history():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT animal AS Animal,
               confidence AS Confidence,
               action AS Action,
               date AS Date,
               time AS Time,
               screenshot AS Screenshot
        FROM detections
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def is_logged_in():
    return "user" in session


def generate_frames():
    global camera, camera_running, last_alert_time

    with camera_lock:
        if camera is None:
            camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera_running = False
        return

    camera_running = True

    while camera_running:
        success, frame = camera.read()
        if not success:
            break

        results = model(frame)
        result = results[0]
        boxes = result.boxes
        names = result.names

        detected_valid_animal = False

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

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 118), 3)
                cv2.putText(
                    frame,
                    f"{label.upper()} {conf:.2f}",
                    (x1, max(y1 - 12, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 230, 118),
                    2
                )
                cv2.putText(
                    frame,
                    f"ACTION: {action}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 0, 255),
                    2
                )
                cv2.putText(
                    frame,
                    "ALERT: Animal Detected",
                    (20, 78),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 0, 255),
                    2
                )

                current_time = time.time()
                if current_time - last_alert_time > alert_gap_seconds:
                    if winsound:
                        winsound.Beep(1000, 500)
                    else:
                        print("Alert: Animal detected")
                    last_alert_time = current_time

                save_detection(label, conf, action, frame)
                detected_valid_animal = True
                break

        if not detected_valid_animal:
            cv2.putText(
                frame,
                "STATUS: Monitoring...",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 140, 0),
                2
            )

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None

@app.route("/google_login")
def google_login():
    redirect_uri = url_for("authorize", _external=True)
    return google.authorize_redirect(redirect_uri)


@app.route("/authorize")
def authorize():
    token = google.authorize_access_token()
    user_info = token.get("userinfo")

    if not user_info:
        return redirect(url_for("login"))

    email = user_info.get("email")

    if not email:
        return redirect(url_for("login"))

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE username = ?", (email,))
    user = cursor.fetchone()

    if not user:
        cursor.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            (email, "google_account")
        )
        conn.commit()

    conn.close()

    session["user"] = email
    return redirect(url_for("index"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if is_logged_in():
        return redirect(url_for("index"))

    error = None

    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM users
            WHERE username = ? AND password = ?
        """, (username, password))
        user = cursor.fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect(url_for("index"))
        else:
            error = "Invalid username or password"

    return render_template("login.html", error=error)
    
    
@app.route("/register", methods=["GET", "POST"])
def register():
    if is_logged_in():
        return redirect(url_for("index"))

    error = None

    if request.method == "POST":
        username = request.form.get("username")
        email = request.form.get("email")
        password = request.form.get("password")
        confirm = request.form.get("confirm_password")

        if not username or not email or not password or not confirm:
            error = "All fields are required"
        elif password != confirm:
            error = "Passwords do not match"
        else:
            conn = get_connection()
            cursor = conn.cursor()

            cursor.execute(
                "SELECT * FROM users WHERE username = ? OR email = ?",
                (username, email)
            )
            user = cursor.fetchone()

            if user:
                error = "Username or email already exists"
            else:
                cursor.execute(
                    "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                    (username, email, password)
                )
                conn.commit()
                conn.close()
                return redirect(url_for("login"))

            conn.close()

    return render_template("register.html", error=error)

@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if is_logged_in():
        return redirect(url_for("index"))

    error = None
    success = None

    if request.method == "POST":
        username = request.form.get("username")
        new_password = request.form.get("new_password")

        if not username or not new_password:
            error = "Username and new password are required"
        else:
            conn = get_connection()
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
            user = cursor.fetchone()

            if user:
                cursor.execute("""
                    UPDATE users
                    SET password = ?
                    WHERE username = ?
                """, (new_password, username))
                conn.commit()
                success = "Password updated successfully. You can now login."
            else:
                error = "Username not found"

            conn.close()

    return render_template("forget_password.html", error=error, success=success)


@app.route("/logout")
def logout():
    session.pop("user", None)
    global camera_running, camera
    camera_running = False
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
def index():
    global latest_detection

    if not is_logged_in():
        return redirect(url_for("login"))

    result = latest_detection

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            results = model(filepath)
            result_data = results[0]
            names = result_data.names
            boxes = result_data.boxes

            if boxes is not None and len(boxes) > 0:
                box = boxes[0]
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if conf >= 0.50:
                    animal = names[cls_id]
                    action = get_action(animal)
                    detected_time = datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")

                    result = {
                        "animal": animal,
                        "confidence": f"{conf:.2f}",
                        "action": action,
                        "time": detected_time,
                        "image": url_for("static", filename=f"uploads/{file.filename}")
                    }
                    latest_detection = result
                else:
                    result = {"error": "Low confidence detection"}
            else:
                result = {"error": "No animal detected"}

    history = read_history()
    return render_template(
        "index.html",
        result=result,
        history=history,
        camera_running=camera_running,
        username=session.get("user")
    )


@app.route("/video_feed")
def video_feed():
    if not is_logged_in():
        return redirect(url_for("login"))

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/start_camera")
def start_camera():
    if not is_logged_in():
        return jsonify({"status": "unauthorized"}), 401

    global camera_running
    camera_running = True
    return jsonify({"status": "started"})


@app.route("/stop_camera")
def stop_camera():
    if not is_logged_in():
        return jsonify({"status": "unauthorized"}), 401

    global camera_running, camera
    camera_running = False
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
    return jsonify({"status": "stopped"})

@app.route('/delete_record', methods=['POST'])
def delete_record():
    date = request.form.get('date')
    time = request.form.get('time')

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM detections
        WHERE date = ? AND time = ?
    """, (date, time))

    conn.commit()
    conn.close()

    return redirect(url_for('index'))   # ✅ correct route


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000, debug=True, threaded=True)
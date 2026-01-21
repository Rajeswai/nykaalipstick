import sys
import os
from flask import Flask, render_template, Response, request

# Add current directory to sys.path (for utils)
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import cv2
from utils.lipstick import apply_lipstick  # Lipstick filter function

app = Flask(__name__)

# -----------------------------
# Global variables
# -----------------------------
camera = None
selected_color = (0, 0, 255)  # Default RED (BGR)

# -----------------------------
# Camera Initialization
# -----------------------------
def init_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows fix
        if not camera.isOpened():
            raise RuntimeError("Could not open webcam!")

def release_camera():
    global camera
    if camera and camera.isOpened():
        camera.release()
        camera = None

# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

# 🔥 FIXED ROUTE (THIS WAS MISSING)
@app.route("/submit_contact", methods=["POST"])
def submit_contact():
    name = request.form.get("name")
    email = request.form.get("email")
    message = request.form.get("message")

    # for now just print (later you can save to DB)
    print("Name:", name)
    print("Email:", email)
    print("Message:", message)

    return "✅ Thank you! Your message has been sent."

# Lipstick trial route
@app.route("/lipstick-trial")
def lipstick_trial():
    init_camera()
    return render_template("lipsticktest.html")

@app.route("/setcolor/<int:r>/<int:g>/<int:b>")
def set_color(r, g, b):
    global selected_color
    selected_color = (b, g, r)  # Convert RGB -> BGR
    return "OK"

# -----------------------------
# Video Streaming
# -----------------------------
def gen_frames():
    global camera, selected_color
    init_camera()

    while True:
        success, frame = camera.read()
        if not success:
            init_camera()
            continue

        # Apply lipstick filter
        frame = apply_lipstick(frame, selected_color)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

@app.route("/video")
def video():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    try:
        app.run(debug=True)
    finally:
        release_camera()


from django.shortcuts import render
from django.http import StreamingHttpResponse, JsonResponse

import cv2
import tensorflow as tf
import numpy as np
import time
import threading
import winsound


# Trained model path
MODEL_PATH = r"C:\Users\ESC\Downloads\AI_Driver_Safety_and_Alert_System.keras"

model = None

# Dashboard status
detection_status = {
    "alert_count": 0,
    "history": [],
    "camera": "Connecting",
    "eye": "Waiting",
    "drowsiness": "Monitoring",
    "alert": False,
    "message": "No new alerts available."
}


def home(request):
    return render(request, 'dashboard/home.html')


def get_model():
    global model

    if model is None:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")

    return model


def play_alert():
    try:
        winsound.Beep(1500, 500)
    except Exception as e:
        print("Sound error:", e)


def generate_frames():

    global detection_status

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        detection_status["camera"] = "Not Connected"
        print("Camera could not be opened!")
        camera.release()
        return

    detection_status["camera"] = "Connected"

    try:
        trained_model = get_model()

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_eye.xml"
        )

        closed_frames = 0
        open_frames = 0
        alert_triggered = False

        while True:

            ret, frame = camera.read()

            if not ret:
                break

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            faces = face_cascade.detectMultiScale(
                gray,
                1.3,
                5,
                minSize=(80, 80)
            )

            eye_closed = False

            for (x, y, w, h) in faces:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (255, 0, 0),
                    2
                )

                roi_gray = gray[y:y+h, x:x+w]

                eyes = eye_cascade.detectMultiScale(
                    roi_gray,
                    1.1,
                    5,
                    minSize=(20, 20)
                )

                for (ex, ey, ew, eh) in eyes:

                    eye = roi_gray[
                        ey:ey+eh,
                        ex:ex+ew
                    ]

                    eye = cv2.convertScaleAbs(
                        eye,
                        alpha=1.5,
                        beta=30
                    )

                    eye = cv2.resize(eye, (64, 64))

                    eye = eye.astype("float32") / 255.0

                    eye = np.expand_dims(
                        eye,
                        axis=(0, -1)
                    )

                    prediction = trained_model.predict(
                        eye,
                        verbose=0
                    )[0][0]

                    if float(prediction) >= 0.5:

                        label = "Closed"
                        color = (0, 0, 255)
                        eye_closed = True

                    else:

                        label = "Open"
                        color = (0, 255, 0)

                    cv2.rectangle(
                        frame,
                        (x+ex, y+ey),
                        (x+ex+ew, y+ey+eh),
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x+ex, y+ey-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

            # Update eye status
            if len(faces) == 0:

                detection_status["eye"] = "Face Not Detected"

            elif eye_closed:

                detection_status["eye"] = "Closed"

            else:

                detection_status["eye"] = "Open"

            # Drowsiness frame counting
            if eye_closed and len(faces) > 0:

                closed_frames += 1
                open_frames = 0

            else:

                open_frames += 1
                closed_frames = 0

            # Drowsiness alert
            if closed_frames >= 30 and not alert_triggered:

                print("DROWSINESS ALERT!")

                alert_triggered = True
                detection_status["alert_count"] += 1
                detection_status["history"].insert(
                0, time.strftime("%I:%M:%S %p") + " — Drowsiness detected"
                )
                detection_status["history"] = detection_status["history"][:10]

                detection_status["alert"] = True
                detection_status["drowsiness"] = "Detected"
                detection_status["message"] = "Drowsiness detected!"

                threading.Thread(
                    target=play_alert,
                    daemon=True
                ).start()

            # Reset after eyes open
            if open_frames >= 10:

                alert_triggered = False

                detection_status["alert"] = False
                detection_status["drowsiness"] = "Monitoring"
                detection_status["message"] = "No new alerts available."

            # Show warning on camera
            if alert_triggered:

                cv2.putText(
                    frame,
                    "WARNING! DROWSINESS DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # Encode camera frame
            success, buffer = cv2.imencode(
                '.jpg',
                frame
            )

            if not success:
                continue

            frame_bytes = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                frame_bytes +
                b'\r\n'
            )

    except Exception as e:

        detection_status["camera"] = "Error"
        print("Detection Error:", e)

    finally:

        camera.release()
        print("Camera released!")


def camera_feed(request):

    return StreamingHttpResponse(
        generate_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )


def status_api(request):

    return JsonResponse(detection_status)

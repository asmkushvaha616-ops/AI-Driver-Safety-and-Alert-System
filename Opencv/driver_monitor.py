
import cv2
import tensorflow as tf
import numpy as np
import winsound
import time
from collections import deque
prediction_history = deque(maxlen=3)

# Load trained model
model = tf.keras.models.load_model(
    r"C:\Users\ESC\Downloads\AI_Driver_Safety_and_Alert_System.keras"
)

print("Model loaded successfully!")

# Load Haar Cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# Start webcam
cap = cv2.VideoCapture(0)

last_alert_time = 0

print("AI Driver Safety System Started!")
print("Press Q to exit.")


closed_frames = 0
open_frames = 0
alert_triggered = False
while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame not available!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, 1.3, 5, minSize=(80, 80)
    )

    eye_closed = False

    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame, (x, y), (x+w, y+h), (255, 0, 0), 2
        )

        roi_gray = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(
            roi_gray, 1.1, 5, minSize=(20, 20)
        )

        for (ex, ey, ew, eh) in eyes:

            eye = roi_gray[ey:ey+eh, ex:ex+ew]
            eye = cv2.convertScaleAbs(eye, alpha=1.5, beta=30)

            eye = cv2.resize(eye, (64, 64))
            eye = eye.astype("float32") / 255.0
            eye = np.expand_dims(eye, axis=(0, -1))

            prediction = model.predict(eye, verbose=0)[0][0]
            eye_display = (eye[0, :, :, 0] * 255).astype("uint8")
            cv2.imshow("Eye Image Given to Model", eye_display)

            avg_prediction = float(prediction)
           
            if avg_prediction >= 0.5:
                label = "Closed"
                color = (0, 0, 255)
                eye_closed = True
            else:
                label = "Open"
                color = (0, 255, 0)
            print("Eye Prediction:", round(float(prediction), 3),
                            "| Average:", round(float(avg_prediction), 3),
                            "| Status:", label)
                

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

    if eye_closed and len(faces) > 0:
        closed_frames += 1
        open_frames = 0
    else:
        open_frames += 1
        closed_frames = 0

    print("Eye Closed:", eye_closed,
        "| Faces:", len(faces),
        "| Closed Frames:", closed_frames)

    if closed_frames >= 30 and not alert_triggered:
        print("DROWSINESS ALERT!")
        winsound.Beep(1500, 500)
        alert_triggered = True

    if alert_triggered and open_frames < 10:
         cv2.putText(
            frame, "WARNING! DROWSINESS DETECTED",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 255), 2
    )

    if open_frames >= 10:
        alert_triggered = False
        closed_frames = 0
    # Alert after approximately 2 seconds
    if closed_frames >= 30:

        cv2.putText(
            frame,
            "WARNING! DROWSINESS DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        if time.time() - last_alert_time > 2:
            print("ALERT SOUND ACTIVATED!")
            winsound.Beep(1500, 500)
            last_alert_time = time.time()
    cv2.imshow("AI Driver Safety System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

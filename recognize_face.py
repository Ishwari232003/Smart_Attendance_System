
import cv2
import os
import csv
from attendance import mark_attendance

MODEL_PATH = "trainer/face_model.yml"
USER_FILE = "users.csv"

# Load registered users
ID_TO_NAME = {}

with open(USER_FILE, "r", newline="") as file:
    reader = csv.DictReader(file)
    for row in reader:
        ID_TO_NAME[int(row["ID"])] = row["Name"]

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)
marked_today = set()

print("Smart Attendance System Started!")
print("Press Q to exit.")

while True:
    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detected_faces = face_cascade.detectMultiScale(
        gray, 1.2, 5, minSize=(80, 80)
    )

    for (x, y, w, h) in detected_faces:
        face = gray[y:y+h, x:x+w]
        user_id, confidence = recognizer.predict(face)

        if confidence < 70 and user_id in ID_TO_NAME:
            name = ID_TO_NAME[user_id]
            color = (0, 255, 0)

            if name not in marked_today:
                mark_attendance(name)
                marked_today.add(name)

            label = name + " - Present"
        else:
            color = (0, 0, 255)
            label = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame, label, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
        )

    cv2.imshow("Smart Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Attendance system stopped!")


import cv2
import os
import csv
from collections import Counter

DATASET_PATH = "dataset"
USER_FILE = "users.csv"
MODEL_PATH = "trainer/face_model.yml"

TOTAL_IMAGES = 100
DUPLICATE_THRESHOLD = 60
CHECK_FRAMES = 15
REQUIRED_MATCHES = 3

os.makedirs(DATASET_PATH, exist_ok=True)

# Load registered users
if not os.path.exists(USER_FILE):
    with open(USER_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["ID", "Name"])

with open(USER_FILE, "r", newline="") as f:
    users = list(csv.DictReader(f))

face_id = input("Enter new User ID: ").strip()

if not face_id.isdigit():
    print("Invalid ID!")
    exit()

face_id = int(face_id)

if any(int(u["ID"]) == face_id for u in users):
    print("This ID is already registered!")
    exit()

name = input("Enter person's name: ").strip()

if not name:
    print("Name cannot be empty!")
    exit()

# Load existing trained model
if users:
    if not os.path.exists(MODEL_PATH):
        print("Train the existing model first!")
        exit()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)
else:
    recognizer = None

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access webcam!")
    exit()

print("\nChecking whether this face is already registered...")
print("Look directly at the camera.")

matches = Counter()
checked_frames = 0
duplicate_found = False

# PHASE 1: Check for duplicate face
while recognizer is not None and checked_frames < CHECK_FRAMES:

    ret, frame = camera.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detected = face_cascade.detectMultiScale(
        gray, 1.3, 5, minSize=(80, 80)
    )

    if len(detected) > 1:
        cv2.putText(
            frame, "Only one person should be in frame",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 0, 255), 2
        )
    elif len(detected) == 1:
        x, y, w, h = detected[0]
        face = gray[y:y+h, x:x+w]

        user_id, confidence = recognizer.predict(face)
        checked_frames += 1

        if confidence < DUPLICATE_THRESHOLD:
            matches[user_id] += 1

        existing_id, count = matches.most_common(1)[0] if matches else (None, 0)

        if count >= REQUIRED_MATCHES:
            existing_user = next(
                (u for u in users if int(u["ID"]) == existing_id),
                None
            )

            if existing_user:
                print(
                    f"\nDUPLICATE FACE FOUND! "
                    f"Already registered as {existing_user['Name']}."
                )
                print("Registration cancelled.")
                duplicate_found = True
                break

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 165, 0), 2)
        cv2.putText(
            frame, f"Checking: {checked_frames}/{CHECK_FRAMES}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 165, 0), 2
        )

    cv2.imshow("Duplicate Face Check", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

if duplicate_found:
    camera.release()
    cv2.destroyAllWindows()
    exit()

if recognizer is not None and checked_frames < CHECK_FRAMES:
    camera.release()
    cv2.destroyAllWindows()
    print("Face check incomplete. Registration cancelled.")
    exit()

cv2.destroyWindow("Duplicate Face Check")

# PHASE 2: Capture images for a new person
print("\nNo existing face match detected.")
print("Starting face registration...")

count = 0

while count < TOTAL_IMAGES:

    ret, frame = camera.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detected = face_cascade.detectMultiScale(
        gray, 1.3, 5, minSize=(80, 80)
    )

    if len(detected) == 1:
        x, y, w, h = detected[0]
        face = gray[y:y+h, x:x+w]

        image_path = os.path.join(
            DATASET_PATH,
            f"User.{face_id}.{count}.jpg"
        )

        cv2.imwrite(image_path, face)
        count += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(
        frame, f"Capturing: {count}/{TOTAL_IMAGES}",
        (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.imshow("Face Registration", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

if count == TOTAL_IMAGES:
    with open(USER_FILE, "a", newline="") as f:
        csv.writer(f).writerow([face_id, name])

    print("\nRegistration successful!")
    print("ID:", face_id)
    print("Name:", name)
    print("Images:", count)
    print("Now run: python train_model.py")
else:
    # Remove incomplete registration images
    for i in range(count):
        path = os.path.join(DATASET_PATH, f"User.{face_id}.{i}.jpg")
        if os.path.exists(path):
            os.remove(path)

    print("Registration cancelled. No user was added.")

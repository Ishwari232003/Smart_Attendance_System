
import cv2
import os
import re
import numpy as np

DATASET_PATH = "dataset"
TRAINER_PATH = "trainer"

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

if not os.path.exists(DATASET_PATH):
    print("Dataset folder not found!")
    exit()

for filename in os.listdir(DATASET_PATH):

    match = re.match(r"^User\.(\d+)\.(\d+)\.jpg$", filename)

    if not match:
        continue

    user_id = int(match.group(1))
    image_path = os.path.join(DATASET_PATH, filename)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        continue

    faces.append(image)
    ids.append(user_id)

if not faces:
    print("No valid face images found in dataset!")
    print("Check that images are named User.ID.NUMBER.jpg")
    exit()

recognizer.train(faces, np.array(ids, dtype=np.int32))

os.makedirs(TRAINER_PATH, exist_ok=True)

recognizer.save(os.path.join(TRAINER_PATH, "face_model.yml"))

print("\nModel trained successfully!")
print("Total images:", len(faces))
print("Registered IDs:", sorted(set(ids)))
print("Model saved in trainer/face_model.yml")

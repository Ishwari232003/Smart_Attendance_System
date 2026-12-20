import cv2
import numpy as np

print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)

recognizer = cv2.face.LBPHFaceRecognizer_create()

print("LBPH Face Recognizer is ready!")
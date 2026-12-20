# Smart Attendance System

An automated face recognition-based attendance management system built using Python and OpenCV. The system identifies registered individuals through a webcam and automatically records their attendance, reducing the need for manual attendance tracking.

## Features

- **Face Registration:** Capture and register new users using a webcam.
- **Duplicate Face Detection:** Checks whether a face is already registered before adding a new user.
- **Face Recognition:** Recognizes registered individuals using the LBPH face recognition algorithm.
- **Automatic Attendance:** Records attendance with the person's name, date, time, and status.
- **Duplicate Attendance Prevention:** Prevents the same person from being marked present multiple times on the same day.
- **Interactive Dashboard:** Displays attendance statistics, employee details, and attendance records.
- **Live Attendance:** Supports webcam-based attendance through the dashboard.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Face detection and recognition |
| LBPH | Face recognition algorithm |
| NumPy | Numerical operations |
| Pandas | Attendance data management |
| Streamlit | Interactive dashboard |
| Streamlit-WebRTC | Live webcam integration |
| CSV | Storing attendance records |

## Project Structure

```text
Smart_Attendance_System/
│
├── dataset/             # Registered face images (created locally)
├── trainer/             # Trained face recognition model (created locally)
├── attendance/          # Attendance records (created locally)
│
├── capture_faces.py     # Register new users
├── train_model.py       # Train the face recognition model
├── recognize_face.py    # Recognize faces through webcam
├── attendance.py        # Attendance management
├── dashboard.py         # Streamlit dashboard
├── users.csv            # Registered user details (created locally)
├── requirements.txt     # Project dependencies
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Ishwari232003/Smart_Attendance_System.git
```

### 2. Navigate to the project directory

```bash
cd Smart_Attendance_System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### Step 1: Register a User

Run the face capture script:

```bash
python capture_faces.py
```

Follow the webcam instructions to capture and register the user's face.

### Step 2: Train the Face Recognition Model

After registering users, run:

```bash
python train_model.py
```

This trains the LBPH face recognition model using the captured face images.

### Step 3: Recognize Faces

To test face recognition, run:

```bash
python recognize_face.py
```

The system detects and recognizes registered individuals through the webcam.

### Step 4: Launch the Dashboard

Run the Streamlit dashboard:

```bash
python -m streamlit run dashboard.py
```

The dashboard provides an interface to view attendance statistics, employee information, attendance history, and live attendance.

## Face Recognition Approach

This project uses the **Local Binary Patterns Histograms (LBPH)** algorithm for face recognition.

The process involves:

1. Capturing face images using a webcam.
2. Detecting and extracting facial regions.
3. Training the LBPH recognizer using registered face images.
4. Comparing detected faces with the trained model.
5. Identifying recognized individuals and recording attendance.

## Data and Privacy

This project uses locally captured face images and attendance records. Biometric images, trained models, and personal attendance information are intentionally excluded from the public repository.

Users should register their own individuals and generate their own trained model locally.

## Future Improvements

- Add secure user authentication.
- Support multiple camera inputs.
- Generate downloadable attendance reports.
- Improve recognition under different lighting conditions.
- Add role-based access for administrators and employees.

## Author

**Ishwari Sunagar**

- GitHub: https://github.com/Ishwari232003
- LinkedIn: https://www.linkedin.com/in/ishwari-sunagar/
- Portfolio: https://ishwari232003.github.io/portfolio/

---

*An automated attendance management solution using computer vision and face recognition.*
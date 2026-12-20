
import csv
import os
from datetime import datetime

ATTENDANCE_FILE = "attendance/attendance.csv"

def mark_attendance(name):
    os.makedirs("attendance", exist_ok=True)

    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    file_exists = os.path.exists(ATTENDANCE_FILE)

    if file_exists:
        with open(ATTENDANCE_FILE, "r", newline="") as file:
            reader = csv.reader(file)
            for row in reader:
                if len(row) >= 2 and row[0] == name and row[1] == date:
                    return

    with open(ATTENDANCE_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Name", "Date", "Time", "Status"])

        writer.writerow([name, date, time, "Present"])

    print(f"Attendance marked for {name}")

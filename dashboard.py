
import streamlit as st
import streamlit_webrtc
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import cv2
import av
import os
import csv
import threading
from datetime import date, datetime
from html import escape

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Attendance | HR Dashboard",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)

ATTENDANCE_FILE = "attendance/attendance.csv"
USER_FILE = "users.csv"
MODEL_PATH = "trainer/face_model.yml"

ATTENDANCE_COLUMNS = ["Name", "Date", "Time", "Status"]
ATTENDANCE_LOCK = threading.Lock()


# --------------------------------------------------
# PREMIUM UI DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fc;
}

.block-container {
    max-width: 1500px;
    padding: 2rem 2.5rem 3rem 2.5rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101f40, #172f59);
}

section[data-testid="stSidebar"] * {
    color: #ffffff;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 12px;
    border-radius: 9px;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.12);
}

/* Main headings */
h1 {
    color: #172554 !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #203b68 !important;
    font-weight: 700 !important;
}

/* Hero */
.hero {
    background: linear-gradient(115deg, #14264c, #2254a0, #397de0);
    padding: 32px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 30px rgba(30,64,175,0.17);
    position: relative;
    overflow: hidden;
}

.hero h2 {
    color: white !important;
    font-size: 28px;
    font-weight: 800;
    margin: 0 0 10px 0;
}

.hero p {
    color: #dbeafe;
    font-size: 14px;
    margin: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 12px;
    margin-bottom: 15px;
}

/* KPI cards */
.kpi-card {
    background: #ffffff;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #e5ebf5;
    box-shadow: 0 5px 20px rgba(31,55,100,0.055);
    min-height: 135px;
    transition: 0.2s ease;
}

.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 25px rgba(31,55,100,0.10);
}

.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.kpi-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
}

.kpi-label {
    color: #64748b;
    font-size: 13px;
    font-weight: 600;
    margin-top: 15px;
}

.kpi-value {
    color: #172554;
    font-size: 30px;
    font-weight: 800;
    margin-top: 3px;
}

/* Section containers */
.section-card {
    background: white;
    border: 1px solid #e5ebf5;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 4px 15px rgba(31,55,100,0.04);
}

/* Status labels */
.status-present {
    display: inline-block;
    background: #dcfce7;
    color: #15803d;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

.status-absent {
    display: inline-block;
    background: #fee2e2;
    color: #b91c1c;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(110deg, #2563eb, #397de0);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 20px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1746a2;
    color: white;
    border: none;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0;
    border-radius: 13px;
    overflow: hidden;
}

/* Select boxes */
div[data-baseweb="select"] > div {
    border-radius: 9px;
    border-color: #dbeafe;
}

/* Progress */
div[data-testid="stProgressBar"] {
    background: #dbeafe;
    border-radius: 20px;
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #2563eb, #38bdf8);
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Webcam */
div[data-testid="stVideo"],
div[data-testid="stWebRtc"] {
    border: 2px solid #dbeafe;
    border-radius: 15px;
    overflow: hidden;
}

/* Divider */
hr {
    border-color: #e5eaf3;
    margin: 25px 0;
}

/* Caption */
.stCaption {
    color: #718096;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

if not os.path.exists(USER_FILE):
    st.error("users.csv not found! Please register users first.")
    st.stop()

users = pd.read_csv(USER_FILE)
users["Name"] = users["Name"].astype(str).str.strip()

registered_names = set(users["Name"].tolist())
total_users = len(registered_names)


def load_attendance():
    if os.path.exists(ATTENDANCE_FILE):
        try:
            data = pd.read_csv(ATTENDANCE_FILE)
        except pd.errors.EmptyDataError:
            data = pd.DataFrame(columns=ATTENDANCE_COLUMNS)
    else:
        data = pd.DataFrame(columns=ATTENDANCE_COLUMNS)

    for col in ATTENDANCE_COLUMNS:
        if col not in data.columns:
            data[col] = None

    if not data.empty:
        data["Name"] = data["Name"].astype(str).str.strip()
        data["Date"] = pd.to_datetime(
            data["Date"], errors="coerce"
        ).dt.date

        data = data.dropna(subset=["Date"])
        data = data[data["Name"].isin(registered_names)]

    return data


# --------------------------------------------------
# ATTENDANCE FUNCTION
# --------------------------------------------------

def mark_attendance(name):
    os.makedirs("attendance", exist_ok=True)

    with ATTENDANCE_LOCK:
        today = date.today().strftime("%Y-%m-%d")

        if os.path.exists(ATTENDANCE_FILE):
            with open(ATTENDANCE_FILE, "r", newline="") as file:
                reader = csv.DictReader(file)

                for row in reader:
                    if (
                        row.get("Name", "").strip() == name
                        and row.get("Date", "").strip() == today
                    ):
                        return False

        file_exists = (
            os.path.exists(ATTENDANCE_FILE)
            and os.path.getsize(ATTENDANCE_FILE) > 0
        )

        with open(ATTENDANCE_FILE, "a", newline="") as file:
            writer = csv.writer(file)

            if not file_exists:
                writer.writerow(ATTENDANCE_COLUMNS)

            writer.writerow([
                name,
                today,
                datetime.now().strftime("%H:%M:%S"),
                "Present"
            ])

        return True


# --------------------------------------------------
# FACE RECOGNITION MODEL
# --------------------------------------------------

@st.cache_resource
def load_face_system():
    users_data = pd.read_csv(USER_FILE)

    id_to_name = {
        int(row["ID"]): str(row["Name"]).strip()
        for _, row in users_data.iterrows()
    }

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    return recognizer, face_cascade, id_to_name


class AttendanceProcessor:

    def __init__(self):
        self.recognizer, self.face_cascade, self.id_to_name = (
            load_face_system()
        )
        self.checked_names = set()

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            user_id, confidence = self.recognizer.predict(face)

            if confidence < 70 and user_id in self.id_to_name:

                name = self.id_to_name[user_id]

                if name not in self.checked_names:
                    mark_attendance(name)
                    self.checked_names.add(name)

                label = name + " - PRESENT"
                color = (40, 190, 90)

            else:
                label = "UNKNOWN"
                color = (40, 40, 230)

            cv2.rectangle(
                img,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                img,
                label,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div style="padding:15px 5px 25px 5px;">
        <div style="font-size:35px;">📸</div>
        <div style="font-size:21px;font-weight:800;">
            SMART ATTENDANCE
        </div>
        <div style="font-size:11px;color:#a9c5ee;">
            FACE RECOGNITION SYSTEM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "Live Attendance",
            "Attendance Records",
            "Employees"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown(
        f"""
        <div style="font-size:12px;color:#bfdbfe;">
            SYSTEM STATUS
        </div>
        <div style="margin-top:8px;font-size:14px;">
            🟢 Dashboard Active
        </div>
        <div style="margin-top:22px;font-size:12px;color:#a9c5ee;">
            Smart Attendance System<br>
            Version 1.0
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# COMMON DASHBOARD DATA
# --------------------------------------------------

df = load_attendance()
today = date.today()

today_df = (
    df[df["Date"] == today].copy()
    if not df.empty
    else pd.DataFrame(columns=ATTENDANCE_COLUMNS)
)

present_count = today_df["Name"].nunique()
absent_count = max(0, total_users - present_count)

percentage = (
    present_count / total_users * 100
    if total_users else 0
)


def show_hero(title, description):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-tag">✦ SMART HR MANAGEMENT</div>
            <h2>{escape(title)}</h2>
            <p>{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_kpi(label, value, icon, bg, color):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <div class="kpi-label">{escape(label)}</div>
                <div class="kpi-icon"
                     style="background:{bg};color:{color};">
                    {icon}
                </div>
            </div>
            <div class="kpi-value">{escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("Dashboard Overview")
    st.caption("Monitor your workforce attendance at a glance.")

    show_hero(
        "Welcome to Smart Attendance 👋",
        "Manage employee attendance with intelligent face recognition."
    )

    st.subheader("Today's Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_kpi(
            "Registered Employees",
            total_users,
            "👥",
            "#e8efff",
            "#2563eb"
        )

    with c2:
        show_kpi(
            "Present Today",
            present_count,
            "✓",
            "#dcfce7",
            "#16a34a"
        )

    with c3:
        show_kpi(
            "Absent Today",
            absent_count,
            "✕",
            "#fee2e2",
            "#dc2626"
        )

    with c4:
        show_kpi(
            "Attendance Rate",
            f"{percentage:.1f}%",
            "📊",
            "#f3e8ff",
            "#9333ea"
        )

    st.divider()

    left, right = st.columns([1.4, 1])

    with left:
        st.subheader("📋 Today's Attendance")

        if not today_df.empty:
            st.dataframe(
                today_df[ATTENDANCE_COLUMNS],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No attendance has been recorded today.")

    with right:
        st.subheader("📈 Attendance Progress")

        st.markdown(
            f"""
            <div class="section-card">
                <div style="font-size:14px;color:#64748b;">
                    Today's attendance completion
                </div>
                <div style="font-size:36px;font-weight:800;
                            color:#1d4ed8;margin:12px 0;">
                    {percentage:.1f}%
                </div>
                <div style="font-size:13px;color:#64748b;">
                    {present_count} present out of {total_users} employees
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(min(100, int(percentage)))

    st.divider()

    st.subheader("📊 Attendance Distribution")

    chart_data = pd.DataFrame({
        "Category": ["Present", "Absent"],
        "Employees": [present_count, absent_count]
    }).set_index("Category")

    st.bar_chart(
        chart_data,
        color="#397de0"
    )

    st.caption(
        "Attendance information is based on today's recorded entries."
    )


# --------------------------------------------------
# PAGE 2: LIVE ATTENDANCE
# --------------------------------------------------

elif page == "Live Attendance":

    st.title("Live Face Recognition")
    st.caption("Real-time attendance using your webcam.")

    show_hero(
        "Live Attendance Center 🎥",
        "Recognize registered employees and automatically record attendance."
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            "Face recognition model not found. "
            "Run python train_model.py first."
        )
        st.stop()

    left, right = st.columns([1.6, 1])

    with left:

        st.subheader("📷 Camera")

        try:
            ctx = streamlit_webrtc.webrtc_streamer(
                key="attendance-camera",
                video_processor_factory=AttendanceProcessor,
                media_stream_constraints={
                    "video": True,
                    "audio": False
                },
                async_processing=True
            )

            if ctx.state.playing:
                st.success(
                    "Camera is active. Attendance is being recorded."
                )

                st_autorefresh(
                    interval=3000,
                    key="attendance_live_refresh"
                )
            else:
                st.info(
                    "Click START below the camera to begin attendance."
                )

        except Exception as e:
            st.error(f"Camera error: {e}")

    with right:

        st.subheader("⚡ Session Information")

        st.markdown(
            f"""
            <div class="section-card">
                <div style="color:#64748b;font-size:13px;">
                    REGISTERED EMPLOYEES
                </div>
                <div style="font-size:30px;font-weight:800;
                            color:#1d4ed8;margin:6px 0 18px;">
                    {total_users}
                </div>
                <hr>
                <div style="color:#64748b;font-size:13px;">
                    PRESENT TODAY
                </div>
                <div style="font-size:30px;font-weight:800;
                            color:#16a34a;margin:6px 0 18px;">
                    {present_count}
                </div>
                <hr>
                <div style="color:#64748b;font-size:13px;">
                    ABSENT TODAY
                </div>
                <div style="font-size:30px;font-weight:800;
                            color:#dc2626;margin:6px 0;">
                    {absent_count}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("Today's Recognized Employees")

    current_data = load_attendance()
    current_today = (
        current_data[current_data["Date"] == today]
        if not current_data.empty
        else pd.DataFrame(columns=ATTENDANCE_COLUMNS)
    )

    if not current_today.empty:
        st.dataframe(
            current_today[ATTENDANCE_COLUMNS],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No employees recognized yet.")


# --------------------------------------------------
# PAGE 3: ATTENDANCE RECORDS
# --------------------------------------------------

elif page == "Attendance Records":

    st.title("Attendance Records")
    st.caption("View and track employee attendance history.")

    show_hero(
        "Attendance Management 📅",
        "Review daily attendance records and historical information."
    )

    history = load_attendance()

    if not history.empty:

        available_dates = sorted(
            history["Date"].dropna().unique(),
            reverse=True
        )

        selected_date = st.selectbox(
            "Select attendance date",
            available_dates
        )

        selected_data = history[
            history["Date"] == selected_date
        ]

        st.subheader(
            f"Attendance on {selected_date.strftime('%d %B %Y')}"
        )

        a, b = st.columns(2)

        a.metric(
            "Employees Present",
            selected_data["Name"].nunique()
        )

        b.metric(
            "Total Records",
            len(selected_data)
        )

        st.dataframe(
            selected_data[ATTENDANCE_COLUMNS],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        

    else:
        st.info("No attendance history is available yet.")


# --------------------------------------------------
# PAGE 4: EMPLOYEES
# --------------------------------------------------

elif page == "Employees":

    st.title("Employee Management")
    st.caption("View all registered employees in your system.")

    show_hero(
        "Registered Employees 👥",
        "Manage and review your registered employee information."
    )

    emp1, emp2 = st.columns(2)

    emp1.metric("Total Registered Employees", total_users)

    emp2.metric(
        "Present Today",
        present_count
    )

    st.divider()

    st.subheader("Employee Directory")

    employee_data = users[["ID", "Name"]].copy()

    employee_data["Today's Status"] = employee_data["Name"].apply(
        lambda name: (
            "Present"
            if name in set(today_df["Name"])
            else "Absent"
        )
    )

    st.dataframe(
        employee_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "To register a new employee, run python capture_faces.py "
        "from your project terminal."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#94a3b8;
                font-size:12px;padding:10px;">
        Smart Attendance System · Face Recognition Based Attendance
        <br>
        Built with Python, OpenCV and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)

import cv2
import face_recognition
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import dlib

# ------------------ DLIB ------------------ #
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

# ------------------ GLOBALS ------------------ #
last_mark_time = {}
COOLDOWN_SECONDS = 30

EAR_THRESHOLD = 0.23
blink_counter = 0

nose_positions = []
TURN_THRESHOLD = 6
turned_left = False
turned_right = False

verified_users = set()

# ------------------ LOAD DATA ------------------ #
with open('EncodeFile.p', 'rb') as file:
    encodeListKnown, studentNames = pickle.load(file)

# ------------------ ATTENDANCE ------------------ #
def mark_attendance(name):
    path = 'attendance_records.csv'
    df = pd.read_csv(path)

    now = datetime.now()
    dt_string = now.strftime('%d-%m-%Y %H:%M:%S')

    if name in df['Name'].values:
        idx = df.index[df['Name'] == name][0]
        last_time_str = str(df.at[idx, 'Last_Attendance'])

        if last_time_str == 'N/A' or last_time_str == 'nan':
            can_update = True
        else:
            last_time = datetime.strptime(last_time_str, '%d-%m-%Y %H:%M:%S')
            can_update = (now - last_time).total_seconds() > 30

        if can_update:
            df.at[idx, 'Total_Attendance'] += 1
            df.at[idx, 'Last_Attendance'] = dt_string
            df.to_csv(path, index=False)
            print(f"Attendance updated for {name}")
            return True
    return False

# ------------------ UI PANEL ------------------ #
def draw_ui_panel(img, name, label, instruction):
    panel_width = 300
    h, w, _ = img.shape

    panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
    panel[:] = (128, 0, 128)

    last_attendance = "N/A"
    total_attendance = "0"

    if name not in ["UNKNOWN", "NO FACE"]:
        df = pd.read_csv("attendance_records.csv")
        if name in df['Name'].values:
            idx = df.index[df['Name'] == name][0]
            last_attendance = str(df.at[idx, 'Last_Attendance'])
            total_attendance = str(df.at[idx, 'Total_Attendance'])

    y = 60
    gap = 50

    cv2.putText(panel, "ATTENDANCE", (40, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.putText(panel, f"Name: {name}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    y += gap

    cv2.putText(panel, f"Status: {label}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    y += gap

    cv2.putText(panel, "Action:", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    y += 30

    cv2.putText(panel, instruction, (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

    return np.hstack((img, panel))

# ------------------ STRONG SPOOF DETECTION ------------------ #
def detect_mobile_spoof(face_img):
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # 1. Brightness (glare)
    brightness = np.mean(gray)

    # 2. Texture (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # 3. Color variance (screens are smoother)
    color_var = np.var(face_img)

    # DEBUG (optional print)
    # print(brightness, laplacian_var, color_var)

    # ---- DECISION RULE ---- #
    if brightness > 170 and laplacian_var < 80 and color_var < 2000:
        return True

    return False

# ------------------ CAMERA ------------------ #
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera error")
    exit()

# ------------------ MAIN LOOP ------------------ #
while True:
    success, img = cap.read()
    if not success:
        break

    display_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    imgSmall = cv2.resize(img, (0,0), None, 0.25, 0.25)
    imgRGB = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    faces = detector(gray)
    blink_detected = False

    for face in faces:
        landmarks = predictor(gray, face)

        # BLINK
        left_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(36,42)])
        EAR = eye_aspect_ratio(left_eye)

        if EAR < EAR_THRESHOLD:
            blink_counter += 1
        else:
            if blink_counter >= 2:
                blink_detected = True
            blink_counter = 0

        # HEAD TURN
        nose_x = landmarks.part(30).x
        nose_positions.append(nose_x)

        if len(nose_positions) > 10:
            nose_positions.pop(0)

        if len(nose_positions) >= 5:
            movement = nose_positions[-1] - np.mean(nose_positions)

            if movement > TURN_THRESHOLD:
                turned_right = True
            elif movement < -TURN_THRESHOLD:
                turned_left = True

    facesCurFrame = face_recognition.face_locations(imgRGB)
    encodesCurFrame = face_recognition.face_encodings(imgRGB, facesCurFrame)

    current_name = "NO FACE"
    current_label = "-"
    current_instruction = "LOOK AT CAMERA"

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if faceDis[matchIndex] < 0.6:
            name = studentNames[matchIndex].upper()
        else:
            name = "UNKNOWN"

        y1, x2, y2, x1 = [v * 4 for v in faceLoc]
        face_crop = img[y1:y2, x1:x2]

        spoof = False
        if face_crop.size != 0:
            spoof = detect_mobile_spoof(face_crop)

        # -------- DECISION -------- #
        if spoof:
            label = "SPOOF"
            instruction = "MOBILE SPOOF DETECTED"
            color = (0,0,255)
            is_real = False

        elif name in verified_users:
            label = "REAL PERSON"
            instruction = "VERIFIED"
            color = (0,255,0)
            is_real = True

        else:
            if not turned_left:
                label = "CHECKING"
                instruction = "TURN LEFT"
                color = (0,255,255)
                is_real = False
            elif not turned_right:
                label = "CHECKING"
                instruction = "TURN RIGHT"
                color = (0,255,255)
                is_real = False
            elif not blink_detected:
                label = "CHECKING"
                instruction = "BLINK"
                color = (0,255,255)
                is_real = False
            else:
                label = "REAL PERSON"
                instruction = "VERIFIED"
                color = (0,255,0)
                is_real = True
                verified_users.add(name)

        # ATTENDANCE
        if is_real and name != "UNKNOWN":
            now = datetime.now()
            if name not in last_mark_time or \
               (now - last_mark_time[name]).total_seconds() > COOLDOWN_SECONDS:
                mark_attendance(name)
                last_mark_time[name] = now

        # DRAW
        cv2.rectangle(display_img, (x1,y1), (x2,y2), color, 2)
        cv2.putText(display_img, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(display_img, name, (x1, y2+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        current_name = name
        current_label = label
        current_instruction = instruction

    final_img = draw_ui_panel(display_img, current_name, current_label, current_instruction)

    cv2.imshow("Secure Attendance System", final_img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
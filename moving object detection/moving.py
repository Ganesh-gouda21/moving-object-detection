import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

# Moving object detection
fgbg = cv2.createBackgroundSubtractorMOG2(history=20, varThreshold=40, detectShadows=False)

# Blink detection variables
blink_count = 0
eye_closed_frames = 0
EYE_AR_THRESH = 0.22  # Eye aspect ratio threshold
EYE_AR_CONSEC_FRAMES = 2  # Number of consecutive frames to count as blink

# Function to calculate Eye Aspect Ratio
def eye_aspect_ratio(landmarks, eye_indices):
    # Get coordinates of the eye landmarks
    points = np.array([(landmarks[i].x, landmarks[i].y) for i in eye_indices])
    # Convert to numpy array
    p2_p6 = np.linalg.norm(points[1] - points[5])
    p3_p5 = np.linalg.norm(points[2] - points[4])
    p1_p4 = np.linalg.norm(points[0] - points[3])
    EAR = (p2_p6 + p3_p5) / (2.0 * p1_p4)
    return EAR

# Eye landmark indices (mediapipe face mesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------- Moving Object Detection --------
    fgmask = fgbg.apply(frame)
    fgmask = cv2.GaussianBlur(fgmask, (7, 7), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    fgmask = cv2.dilate(fgmask, kernel, iterations=2)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 1500:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Moving Object", (x, y - 10),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0), 2)
            break

    # -------- Blink Detection with MediaPipe --------
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # EAR for both eyes
            left_ear = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE)
            right_ear = eye_aspect_ratio(face_landmarks.landmark, RIGHT_EYE)
            avg_ear = (left_ear + right_ear) / 2.0

            if avg_ear < EYE_AR_THRESH:
                eye_closed_frames += 1
            else:
                if eye_closed_frames >= EYE_AR_CONSEC_FRAMES:
                    blink_count += 1
                eye_closed_frames = 0

            # Display EAR
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 0), 2)

    # -------- Display Blink Count --------
    cv2.putText(frame, f"Blinks: {blink_count}", (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)

    # Show output
    cv2.imshow("Moving Object + Blink Detection (Accurate)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

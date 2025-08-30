import cv2
import mediapipe as mp
import numpy as np
import sys

# ==== Helper Functions ====
def angle_between(a, b, c):
    """Calculate angle at point b given three landmarks"""
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return int(angle)

def draw_angle(image, landmark, angle):
    h, w, _ = image.shape
    x, y = int(landmark.x * w), int(landmark.y * h)
    cv2.putText(image, str(angle), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

# ==== Setup Pose ====
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def run_analyzer(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("❌ Could not open video source:", source)
        return

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ No frame captured, ending...")
                break

            # Flip for webcam view
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if result.pose_landmarks:
                mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                lm = result.pose_landmarks.landmark

                # Example: Right Elbow Angle
                shoulder, elbow, wrist = lm[12], lm[14], lm[16]
                angle = angle_between(shoulder, elbow, wrist)
                draw_angle(frame, elbow, angle)

            cv2.imshow("Motion Analyzer", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_analyzer(sys.argv[1])  # Video path
    else:
        run_analyzer(0)  # Webcam

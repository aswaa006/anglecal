import cv2
import sys
import mediapipe as mp
import numpy as np
import json

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# ------------------ ANGLE CALCULATION ------------------
def calculate_angle(a, b, c):
    """
    Returns the inner joint angle (0–180) at point b formed by segments (a-b) and (c-b).
    a, b, c = Mediapipe landmarks
    """
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])

    ab = a - b
    cb = c - b

    dot = np.dot(ab, cb)
    ab_len = np.linalg.norm(ab)
    cb_len = np.linalg.norm(cb)

    cosine = dot / (ab_len * cb_len + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    return int(angle)

def draw_angle(image, landmark, angle, label=""):
    h, w, _ = image.shape
    cx, cy = int(landmark.x * w), int(landmark.y * h)
    cv2.putText(image, f"{label}:{angle}",
                (cx, cy - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

def landmark_to_list(lm):
    return [lm.x, lm.y, lm.z]

# ------------------ MAIN ANALYZER ------------------
def run_analyzer(source=0):
    cap = cv2.VideoCapture(source)
    pose = mp_pose.Pose()
    data = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        feedback = ""  # store feedback message

        if result.pose_landmarks:
            lm = result.pose_landmarks.landmark
            joints = {}

            # === Right Arm Front Raise (Shoulder Flexion) ===
            r_shoulder, r_elbow, r_wrist, r_hip = lm[12], lm[14], lm[16], lm[24]
            right_shoulder_angle = calculate_angle(r_hip, r_shoulder, r_wrist)
            draw_angle(frame, r_shoulder, right_shoulder_angle, "R_Shoulder")

            joints["right_shoulder"] = {
                "angle": right_shoulder_angle,
                "landmarks": {
                    "hip": landmark_to_list(r_hip),
                    "shoulder": landmark_to_list(r_shoulder),
                    "wrist": landmark_to_list(r_wrist),
                }
            }

            # === Left Arm Front Raise (Shoulder Flexion) ===
            l_shoulder, l_elbow, l_wrist, l_hip = lm[11], lm[13], lm[15], lm[23]
            left_shoulder_angle = calculate_angle(l_hip, l_shoulder, l_wrist)
            draw_angle(frame, l_shoulder, left_shoulder_angle, "L_Shoulder")

            joints["left_shoulder"] = {
                "angle": left_shoulder_angle,
                "landmarks": {
                    "hip": landmark_to_list(l_hip),
                    "shoulder": landmark_to_list(l_shoulder),
                    "wrist": landmark_to_list(l_wrist),
                }
            }

            # --- FEEDBACK LOGIC ---
            if right_shoulder_angle > 100 or left_shoulder_angle > 100:
                feedback = "❌ Wrong Form  , Arm too high "
                color = (0, 0, 255)  # Red
            else:
                feedback = "✅ Good Form , Arm Position OK "
                color = (0, 255, 0)  # Green

            # Show feedback on screen
            cv2.putText(frame, feedback, (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

            # Store frame data
            data.append({"frame": frame_id, "joints": joints, "feedback": feedback})

            # Draw skeleton overlay
            mp_drawing.draw_landmarks(
                frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow("Front Raise Shoulder Analyzer", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save data
    with open("shoulder_data.json", "w") as f:
        json.dump(data, f, indent=2)
    print("✅ Shoulder data saved to shoulder_data.json")

# ------------------ ENTRY ------------------
if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_analyzer(sys.argv[1])  # video path
    else:
        run_analyzer(0)  # webcam

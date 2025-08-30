import cv2
from pose_estimator import PoseEstimator
from vector_math import angle_between
from utils import draw_angle
from data_logger import DataLogger

def landmark_to_list(lm):
    return [lm.x, lm.y, lm.z]

def main():
    cap = cv2.VideoCapture(0)
    pose = PoseEstimator()
    logger = DataLogger()
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1

        result = pose.detect(frame)
        pose.draw(frame, result)

        if result.pose_landmarks:
            lm = result.pose_landmarks.landmark

            # --- Define joints we care about ---
            joints = {}

            # Right Elbow
            shoulder, elbow, wrist = lm[12], lm[14], lm[16]
            elbow_angle = angle_between(shoulder, elbow, wrist)
            draw_angle(frame, elbow, elbow_angle)
            joints["right_elbow"] = {
                "angle": elbow_angle,
                "landmarks": {
                    "shoulder": landmark_to_list(shoulder),
                    "elbow": landmark_to_list(elbow),
                    "wrist": landmark_to_list(wrist),
                }
            }

            # Right Knee
            hip, knee, ankle = lm[24], lm[26], lm[28]
            knee_angle = angle_between(hip, knee, ankle)
            draw_angle(frame, knee, knee_angle)
            joints["right_knee"] = {
                "angle": knee_angle,
                "landmarks": {
                    "hip": landmark_to_list(hip),
                    "knee": landmark_to_list(knee),
                    "ankle": landmark_to_list(ankle),
                }
            }

            # Right Shoulder
            hip, shoulder, elbow = lm[24], lm[12], lm[14]
            shoulder_angle = angle_between(hip, shoulder, elbow)
            draw_angle(frame, shoulder, shoulder_angle)
            joints["right_shoulder"] = {
                "angle": shoulder_angle,
                "landmarks": {
                    "hip": landmark_to_list(hip),
                    "shoulder": landmark_to_list(shoulder),
                    "elbow": landmark_to_list(elbow),
                }
            }

            # Log this frame
            logger.log_frame(frame_id, joints)

        cv2.imshow("Motion Analyzer", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC → stop
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save results
    logger.save_json("motion_data.json")
    print("✅ Motion data saved to motion_data.json")

if __name__ == "__main__":
    main()

import cv2

def draw_angle(frame, landmark, angle, offset=(30, -30)):
    h, w, _ = frame.shape
    x, y = int(landmark.x * w), int(landmark.y * h)
    cv2.putText(frame, f"{int(angle)} deg", (x + offset[0], y + offset[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

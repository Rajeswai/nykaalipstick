import cv2
import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LIP_POINTS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270,
    409, 291, 375, 321, 405, 314, 17, 84,
    181, 78, 95, 88, 178, 87, 14, 317, 402,
    318, 324, 308, 415, 310, 311
]


def apply_lipstick(frame, color):
    if frame is None:
        return frame

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return frame

    landmarks = result.multi_face_landmarks[0].landmark

    # Get lips contour
    lips = []
    for idx in LIP_POINTS:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        lips.append([x, y])
    lips = np.array(lips, dtype=np.int32)

    # Create mask only for lips
    lip_mask = np.zeros_like(frame)
    cv2.fillPoly(lip_mask, [lips], color)

    # Smooth ONLY the lip area
    lip_mask = cv2.GaussianBlur(lip_mask, (15, 15), 10)

    # Combine
    output = cv2.addWeighted(frame, 1.0, lip_mask, 0.4, 0)

    return output

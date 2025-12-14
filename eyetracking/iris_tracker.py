import cv2
import mediapipe as mp
import csv
import time
import math

# Initialize MediaPipe Face Mesh (with iris refinement)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,  # Enables iris landmarks
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open webcam
cap = cv2.VideoCapture(0)

# Create CSV file to log data
with open("iris_tracking_data.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "timestamp",
        "frame_index",
        "left_iris_x", "left_iris_y", "right_iris_x", "right_iris_y",
        "left_pupil_diameter", "right_pupil_diameter",
        "left_eye_openness", "right_eye_openness",
        "head_depth"
    ])

    frame_count = 0
    last_capture_time = 0

    print("🔹 Press 'q' to quit the tracking window")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Iris landmarks: Right [469-472], Left [474-477]
                right_iris = [face_landmarks.landmark[i] for i in range(469, 473)]
                left_iris = [face_landmarks.landmark[i] for i in range(474, 478)]

                def iris_center(iris):
                    cx = sum([p.x for p in iris]) / len(iris)
                    cy = sum([p.y for p in iris]) / len(iris)
                    return cx, cy

                left_center = iris_center(left_iris)
                right_center = iris_center(right_iris)

                # Draw circles on irises
                cv2.circle(frame, (int(left_center[0] * w), int(left_center[1] * h)), 3, (0, 255, 0), -1)
                cv2.circle(frame, (int(right_center[0] * w), int(right_center[1] * h)), 3, (255, 0, 0), -1)

                # Approximate pupil (iris) diameter using iris landmark distance
                def iris_diameter(iris):
                    p1 = iris[0]; p3 = iris[2]
                    return math.dist((p1.x, p1.y), (p3.x, p3.y))

                left_diam = iris_diameter(left_iris)
                right_diam = iris_diameter(right_iris)

                # Approximate eye openness (distance between eyelids)
                # Right eye landmarks: upper 159, lower 145
                # Left eye landmarks: upper 386, lower 374
                left_open = math.dist(
                    (face_landmarks.landmark[386].x, face_landmarks.landmark[386].y),
                    (face_landmarks.landmark[374].x, face_landmarks.landmark[374].y)
                )
                right_open = math.dist(
                    (face_landmarks.landmark[159].x, face_landmarks.landmark[159].y),
                    (face_landmarks.landmark[145].x, face_landmarks.landmark[145].y)
                )

                # Approximate head depth (using face z-coordinate)
                head_depth = face_landmarks.landmark[1].z  # Nose tip

                # Log every 100 ms
                current_time = time.time()
                if current_time - last_capture_time >= 0.1:
                    frame_count += 1
                    writer.writerow([
                        current_time, frame_count,
                        round(left_center[0], 5), round(left_center[1], 5),
                        round(right_center[0], 5), round(right_center[1], 5),
                        round(left_diam, 5), round(right_diam, 5),
                        round(left_open, 5), round(right_open, 5),
                        round(head_depth, 5)
                    ])
                    last_capture_time = current_time

        cv2.imshow("Iris Tracking", frame)

        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print("✅ Tracking complete — data saved to iris_tracking_data.csv")

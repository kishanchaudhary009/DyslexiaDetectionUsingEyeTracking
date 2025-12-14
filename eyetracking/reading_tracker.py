# reading_tracker.py
import cv2
import mediapipe as mp
import threading
import csv
import time
import numpy as np

# --- Paragraph to display ---
TEXT = (
    "Dyslexia is a learning difference that affects a person's ability to read and write. "
    "It is not related to intelligence, but rather how the brain processes written language. "
    "People with dyslexia may have difficulty with reading fluency, spelling, and word recognition."
)

# --- MediaPipe initialization ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Global control flag used to stop background thread
tracking_active = True

def track_eyes(csv_path="reading_eye_data.csv", sample_interval=0.1, show_preview=False):
    """
    Background thread: opens webcam, tracks eyes, writes timestamped rows to CSV.
    sample_interval: seconds between writes (e.g., 0.1 for 100 ms)
    show_preview: if True, shows camera preview window (turn off to hide)
    """
    cap = cv2.VideoCapture(0)
    last_write = 0

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "left_iris_x", "left_iris_y",
            "right_iris_x", "right_iris_y",
            "left_eye_open", "right_eye_open",
            "head_depth"
        ])

        while tracking_active and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue

            # mirror for natural webcam view (optional)
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                face = results.multi_face_landmarks[0]

                # left iris landmarks 474-477, right 469-472
                left = [face.landmark[i] for i in range(474, 478)]
                right = [face.landmark[i] for i in range(469, 473)]

                left_cx = sum(p.x for p in left) / 4
                left_cy = sum(p.y for p in left) / 4
                right_cx = sum(p.x for p in right) / 4
                right_cy = sum(p.y for p in right) / 4

                # eye openness (vertical distance normalized)
                left_open = abs(face.landmark[386].y - face.landmark[374].y)
                right_open = abs(face.landmark[159].y - face.landmark[145].y)

                # head depth (z of nose tip landmark 1)
                head_depth = face.landmark[1].z

                # write at sample interval
                now = time.time()
                if now - last_write >= sample_interval:
                    writer.writerow([
                        now,
                        round(left_cx, 6), round(left_cy, 6),
                        round(right_cx, 6), round(right_cy, 6),
                        round(left_open, 6), round(right_open, 6),
                        round(head_depth, 6)
                    ])
                    # flush so file is updated even if program crashes
                    f.flush()
                    last_write = now

                # optional preview drawing
                if show_preview:
                    cv2.circle(frame, (int(left_cx*w), int(left_cy*h)), 3, (0,255,0), -1)
                    cv2.circle(frame, (int(right_cx*w), int(right_cy*h)), 3, (255,0,0), -1)

            if show_preview:
                cv2.imshow("Eye Tracking (background)", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    cap.release()
    if show_preview:
        cv2.destroyWindow("Eye Tracking (background)")

def make_text_image(text, width=1000, height=700, margin=50, font_scale=0.9, line_height=36):
    """Return an image with the given paragraph text drawn (white background)."""
    img = 255 * np.ones((height, width, 3), dtype=np.uint8)
    words = text.split()
    x, y = margin, margin + 40
    max_x = width - margin
    line = ""
    for w in words:
        test_line = line + (" " if line else "") + w
        (tw, th), _ = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        if x + tw >= max_x:
            cv2.putText(img, line, (margin, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), 2)
            y += line_height
            line = w
        else:
            line = test_line
    # draw last line
    if line:
        cv2.putText(img, line, (margin, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), 2)
    return img

if __name__ == "__main__":
    # start background thread (no preview by default)
    tracking_thread = threading.Thread(target=track_eyes, kwargs={"show_preview": False})
    tracking_thread.start()

    # display paragraph window (user reads this)
    text_img = make_text_image(TEXT, width=1200, height=700, font_scale=0.9, line_height=40)
    cv2.imshow("Read this paragraph - press any key when done", text_img)

    start_time = time.time()
    cv2.waitKey(0)  # wait until user presses a key
    end_time = time.time()

    # stop background tracking and wait for thread to finish
    tracking_active = False
    tracking_thread.join()

    cv2.destroyAllWindows()
    print(f"Reading session duration: {round(end_time - start_time, 2)} seconds")
    print("Data saved to reading_eye_data.csv")

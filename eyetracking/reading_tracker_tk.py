import cv2, mediapipe as mp, threading, csv, time, tkinter as tk
from tkinter import messagebox

# --- Initialize Mediapipe FaceMesh ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.3,   # lower confidence threshold
    min_tracking_confidence=0.3
)

tracking_active = True

def track_eyes():
    """Background function to capture and log iris tracking data."""
    cap = cv2.VideoCapture(0)
    with open("reading_eye_data.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "left_x", "left_y", "right_x", "right_y"])

        while tracking_active and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                face = results.multi_face_landmarks[0]
                left = [face.landmark[i] for i in range(474, 478)]
                right = [face.landmark[i] for i in range(469, 473)]

                left_cx = sum(p.x for p in left) / 4
                left_cy = sum(p.y for p in left) / 4
                right_cx = sum(p.x for p in right) / 4
                right_cy = sum(p.y for p in right) / 4

                # ✅ Print confirmation every time valid data is detected
                print("Detected face and eyes — writing data")

                writer.writerow([time.time(), left_cx, left_cy, right_cx, right_cy])
                f.flush()  # immediately save to disk

    cap.release()

def start_tracking():
    """Start background thread for eye tracking."""
    global tracking_thread
    tracking_thread = threading.Thread(target=track_eyes)
    tracking_thread.start()
    start_button.config(state=tk.DISABLED)
    messagebox.showinfo("Reading Task", "Camera started.\nStart reading the paragraph.\nClick 'Done' when finished.")

def stop_tracking():
    """Stop tracking, close camera and GUI."""
    global tracking_active
    tracking_active = False
    tracking_thread.join()
    root.destroy()
    print("✅ Tracking complete. Data saved to reading_eye_data.csv")

# -------- Tkinter GUI --------
root = tk.Tk()
root.title("Reading Experiment")
root.geometry("900x500")

text = (
    "Dyslexia is a learning difference that affects how people read and write.\n\n"
    "It is not a sign of low intelligence but a difference in how the brain processes written language.\n\n"
    "People with dyslexia may find reading and spelling challenging, yet they often have strong problem-solving and creative skills."
)

label = tk.Label(root, text=text, wraplength=800, justify="left", font=("Helvetica", 14))
label.pack(pady=30)

start_button = tk.Button(root, text="Start Reading (Camera ON)", command=start_tracking,
                         font=("Helvetica", 12), bg="lightgreen")
start_button.pack(pady=10)

done_button = tk.Button(root, text="Done Reading (Stop Tracking)", command=stop_tracking,
                        font=("Helvetica", 12), bg="lightcoral")
done_button.pack(pady=10)

root.mainloop()
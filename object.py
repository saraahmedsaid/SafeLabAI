import cv2
import face_recognition
from ultralytics import YOLO

# Load YOLO model
model = YOLO(r"C:\Users\saraa\OneDrive\Desktop\safelabai1\best (2).pt")

# Load known faces
known_faces = {
    "Albert Einstein": r"C:\Users\saraa\OneDrive\Desktop\safelabai1\faces\Albert Einstein.jpg",
    "Sara": r"C:\Users\saraa\OneDrive\Desktop\safelabai1\faces\Sara.jpg",
    "Reham Mahgoub": r"C:\Users\saraa\OneDrive\Desktop\safelabai1\faces\Reham Mahgoub.jpeg",
    "Saja": r"C:\Users\saraa\OneDrive\Desktop\safelabai1\faces\Saja.jpg"
}
known_face_encodings, known_face_names = [], []

for name, path in known_faces.items():
    image = face_recognition.load_image_file(path)
    encoding = face_recognition.face_encodings(image)[0]
    known_face_encodings.append(encoding)
    known_face_names.append(name)

# Load video
video_path = r"C:\Users\saraa\OneDrive\Desktop\safelabai1\vlc-record-2025-08-27-12h40m57s-C1251.MP4-.mkv"
video_capture = cv2.VideoCapture(video_path)

# Get video properties to save output
fps = int(video_capture.get(cv2.CAP_PROP_FPS)) or 30
width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define VideoWriter to save detection
out = cv2.VideoWriter(
    r"C:\Users\saraa\OneDrive\Desktop\safelabai1\output_detected_video.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (width, height)
)

frame_count = 0
last_results = None

while video_capture.isOpened():
    ret, frame = video_capture.read()
    if not ret:
        break

    frame_count += 1

    # Resize for faster detection
    frame_small = cv2.resize(frame, (640, 360))

    # YOLO every 2 frames
    if frame_count % 2 == 0:
        last_results = model.predict(frame_small, conf=0.5, iou=0.7, save=False, verbose=False)

    # Use YOLO results
    if last_results:
        yolo_annotated_frame = last_results[0].plot()
        # Resize back to original size for saving
        yolo_annotated_frame = cv2.resize(yolo_annotated_frame, (width, height))
    else:
        yolo_annotated_frame = frame.copy()

    # --- Face Recognition ---
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        name = "Unknown"
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        if True in matches:
            first_match_index = matches.index(True)
            name = known_face_names[first_match_index]

        cv2.rectangle(yolo_annotated_frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.putText(yolo_annotated_frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Show processed video
    cv2.imshow("Face + Object Detection", yolo_annotated_frame)

    # Save frame to output video
    out.write(yolo_annotated_frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
out.release()
cv2.destroyAllWindows()
print("✅ Detection saved as output_detected_video.mp4")
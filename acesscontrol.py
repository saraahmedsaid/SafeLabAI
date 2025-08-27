import cv2
import face_recognition

print("🔒 Loading face for lab access...")

# Load image from team folder
try:
    Sara_image = face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\Lab Access\team\Sara.jpg")
    Sara_encodings = face_recognition.face_encodings(Sara_image)
    
    if len(Sara_encodings) == 0:
        print("❌ Error: No face found in Sara's image")
        exit()
    
    Sara_encoding = Sara_encodings[0]
    print("✅ face loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading Sara's image: {e}")
    exit()

# Store Sara's encoding and name
known_face_encodings = [Sara_encoding]
known_face_names = ["Sara"]

# Initialize webcam
print("🔒  Lab Access System Starting...")
video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("❌ Error: Could not open camera")
    exit()

print("📹 Camera ready. Only Sara authorized. Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()
    
    if not ret:
        print("❌ Error reading from camera")
        break

    # Find all face locations in the current frame
    face_locations = face_recognition.face_locations(frame)
    face_encodings = face_recognition.face_encodings(frame, face_locations)

    # Loop through each face found in the frame
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        name = "Unknown"
        box_color = (0, 0, 255)  # Red for denied
        text_color = (0, 0, 255)  # Red text

        # Compare face with Sara's face only
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
        
        if True in matches:
            name = "Sara"
            box_color = (0, 255, 0)  # Green for granted
            text_color = (0, 255, 0)  # Green text
            print("🔓 Lab access granted for Sara")
        else:
            print("🔒 Access denied: Unauthorized person")

        # Draw rectangle around face
        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 3)
        
        # Draw only the access message above the face
        if name == "Sara":
            cv2.putText(frame, "AUTHORIZED - SARA", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
        else:
            cv2.putText(frame, "UNAUTHORIZED - ACCESS DENIED", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

    cv2.imshow(" Lab Access System", frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the webcam and close OpenCV windows
video_capture.release()
cv2.destroyAllWindows()
print("🔒 Lab Access System Shutdown")
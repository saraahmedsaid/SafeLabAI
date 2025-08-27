import cv2
import face_recognition
known_face_encodings= []
known_face_names= [] 

known_Albert_image= face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\Albert Einstein.jpg")
known_Steve_image= face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\Steve Jobs.png")
known_elon_image= face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\elon musk.webp")
known_Sara_image= face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\Sara.jpg")
known_Bill_image = face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\Bill Gates.jpg")
known_Simon_image = face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\Simon Zerisenay.jpg")
known_Ahmed_image = face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\Ahmed Zewail.jpg")
known_Reham_image = face_recognition.load_image_file(r"C:\Users\saraa\OneDrive\Desktop\faces\Reham Mahgoub.jpeg")


known_Albert_encoding = face_recognition.face_encodings(known_Albert_image)[0]
known_Steve_encoding = face_recognition.face_encodings(known_Steve_image)[0]
known_elon_encoding = face_recognition.face_encodings(known_elon_image)[0]
known_Sara_encoding = face_recognition.face_encodings(known_Sara_image)[0]
known_Bill_encoding = face_recognition.face_encodings(known_Bill_image)[0]
known_Simon_encoding = face_recognition.face_encodings(known_Simon_image)[0]
known_Ahmed_encoding = face_recognition.face_encodings(known_Ahmed_image)[0]
known_Reham_encoding = face_recognition.face_encodings(known_Reham_image)[0]

known_face_encodings = [
    known_Albert_encoding,
    known_Steve_encoding,
    known_elon_encoding,
    known_Sara_encoding,
    known_Bill_encoding,
    known_Simon_encoding, 
    known_Ahmed_encoding,
    known_Reham_encoding
]
known_face_names = [
    "Albert Einstein",
    "Steve Jobs",
    "Elon Musk",
    "Sara",
    "Bill Gates",
    "Simon Zerisenay",
    "Ahmed Zewail",
    "Reham Mahgoub"
]
# Initialize webcam
video_capture = cv2.VideoCapture (0)
while True:
  ret, frame = video_capture.read()

# Find all face locations in the current frame
  face_locations = face_recognition. face_locations (frame)
  face_encodings = face_recognition. face_encodings (frame, face_locations)
# Loop through each face found in the frame
  for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
     name = "Unknown"
     matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
   
     if True in matches:
       first_match_index = matches.index(True)
       name = known_face_names[first_match_index]

     cv2. rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
     cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)


  cv2.imshow("Video", frame)

  if cv2.waitKey(1) & 0xFF == ord("q"):
    break
# Release the webcam and close OpenCV windows
video_capture.release()
cv2.destroyAllWindows()

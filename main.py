from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import face_recognition
import numpy as np
from PIL import Image
import io

app = FastAPI()

# Load known faces (Add your actual paths and names)
known_face_encodings = []
known_face_names = []

# Example known face (Make sure to add your own images in 'faces/' folder)
try:
    known_image = face_recognition.load_image_file("faces/Albert Einstein.jpg")
    known_face_encodings.append(face_recognition.face_encodings(known_image)[0])
    known_face_names.append("Albert Einstein")
except Exception as e:
    print("Error loading known face:", e)



try:
    known_image = face_recognition.load_image_file("faces/Steve Jobs.png")
    known_face_encodings.append(face_recognition.face_encodings(known_image)[0])
    known_face_names.append("Steve Jobs")
except Exception as e:
    print("Error loading known face:", e)



try:
    known_image = face_recognition.load_image_file("faces/Bill Gates.jpg")
    known_face_encodings.append(face_recognition.face_encodings(known_image)[0])
    known_face_names.append("Bill Gates")
except Exception as e:
    print("Error loading known face:", e)


try:
    known_image = face_recognition.load_image_file("faces/Ahmed Zewail.jpg")
    known_face_encodings.append(face_recognition.face_encodings(known_image)[0])
    known_face_names.append("Ahmed Zewail")
except Exception as e:
    print("Error loading known face:", e)

@app.post("/recognize/")
async def recognize_face(file: UploadFile = File(...)):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data))
    image_np = np.array(image)

    face_locations = face_recognition.face_locations(image_np)
    face_encodings = face_recognition.face_encodings(image_np, face_locations)

    recognized_faces = []

    for encoding, location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_face_encodings, encoding)
        name = "Unknown"

        if True in matches:
            match_index = matches.index(True)
            name = known_face_names[match_index]

        recognized_faces.append({
            "name": name,
            "location": location  # [top, right, bottom, left]
        })

    return JSONResponse(content={"results": recognized_faces})





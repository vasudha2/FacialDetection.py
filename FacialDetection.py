import cv2
import numpy as np
import face_recognition as fr

# Load and encode known face
image = fr.load_image_file("C:/Users/vasud/OneDrive/Pictures/My love/IMG_20241002_073827_960.jpg")
image_face_encodings = fr.face_encodings(image)
if len(image_face_encodings) == 0:
    print("No face found in the image.")
    exit()

image_face_encoding = image_face_encodings[0]
known_face_encodings = [image_face_encoding]
known_face_names = ["Vasudha"]

# Open webcam
video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    print("Could not open webcam.")
    exit()

while True:
    ret, frame = video_capture.read()
    if not ret or frame is None:
        continue

    if frame.ndim != 3 or frame.shape[2] != 3:
        continue  # Ensure it's a valid color image

    rgb_frame = frame[:, :, ::-1].astype(np.uint8)
    fc_locations = fr.face_locations(rgb_frame)

    if not fc_locations:
        continue
    fc_encodings = fr.face_encodings(rgb_frame, fc_locations)

    for (top, right, bottom, left), face_encoding in zip(fc_locations, fc_encodings):
        matches = fr.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        fc_distances = fr.face_distance(known_face_encodings, face_encoding)
        match_index = np.argmin(fc_distances)

        if matches[match_index]:
            name = known_face_names[match_index]

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)


    cv2.imshow('Face Detection System', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()

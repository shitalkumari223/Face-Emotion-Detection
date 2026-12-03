
import cv2


def detect_faces(image):

    # BGR image ko grayscale mein convert
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # OpenCV Haar Cascade
    cascade_path = (
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    face_cascade = cv2.CascadeClassifier(
        cascade_path
    )

    if face_cascade.empty():
        raise RuntimeError("Face detector load nahi hua")

    # Face detection
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    results = []

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (48, 48),
            interpolation=cv2.INTER_AREA
        )

        results.append({
            "face": face,
            "coordinates": (x, y, w, h)
        })

    return results

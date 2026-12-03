import os
import cv2
import numpy as np
import tensorflow as tf

from backend.face_detection import detect_faces


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "emotion_model.keras"
)

CLASS_PATH = os.path.join(
    BASE_DIR, "models", "classes.txt"
)


# Check model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "emotion_model.keras not found. Train model first."
    )


# Check classes
if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError(
        "classes.txt not found."
    )


# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)


# Load emotion names
with open(CLASS_PATH, "r") as file:
    emotion_classes = [
        line.strip()
        for line in file
        if line.strip()
    ]


# Model input information
input_shape = model.input_shape

print("Model Input Shape:", input_shape)
print("Available Emotions:", emotion_classes)


def predict_emotions(image):

    try:

        # Face detection
        detected_faces = detect_faces(image)

        print("Detected Faces:", len(detected_faces))

        if len(detected_faces) == 0:
            return {
                "error": "No face detected"
            }

        results = []

        for item in detected_faces:

            face = item["face"]

            # Convert image to numpy
            face = np.array(face)

            # Model image dimensions
            height = input_shape[1]
            width = input_shape[2]
            channels = input_shape[3]

            # Convert image format
            if channels == 1:

                if len(face.shape) == 3:

                    face = cv2.cvtColor(
                        face,
                        cv2.COLOR_BGR2GRAY
                    )

            elif channels == 3:

                if len(face.shape) == 2:

                    face = cv2.cvtColor(
                        face,
                        cv2.COLOR_GRAY2RGB
                    )

                else:

                    face = cv2.cvtColor(
                        face,
                        cv2.COLOR_BGR2RGB
                    )

            # Resize image
            face = cv2.resize(
                face,
                (width, height)
            )

            # Convert float
            face = face.astype("float32")

            # Add channel dimension if required
            if channels == 1 and len(face.shape) == 2:

                face = np.expand_dims(
                    face,
                    axis=-1
                )

            # Add batch dimension
            face = np.expand_dims(
                face,
                axis=0
            )

            print("Prediction Image Shape:", face.shape)

            # IMPORTANT:
            # Apply the same normalization used during training.
            # Do not add /255 unless training used /255.

            predictions = model.predict(
                face,
                verbose=0
            )[0]

            # Best emotion
            index = int(np.argmax(predictions))

            emotion = emotion_classes[index]

            confidence = float(
                predictions[index] * 100
            )

            # All emotion probabilities
            all_probabilities = {}

            for name, score in zip(
                emotion_classes,
                predictions
            ):

                all_probabilities[name] = round(
                    float(score) * 100,
                    2
                )

            # Face coordinates
            x, y, w, h = item["coordinates"]

            results.append({

                "emotion": emotion,

                "confidence": round(
                    confidence, 2
                ),

                "probabilities": all_probabilities,

                "coordinates": [
                    int(x),
                    int(y),
                    int(w),
                    int(h)
                ]

            })

        return {
            "faces": results
        }

    except Exception as e:

        print("Prediction Error:", str(e))

        raise
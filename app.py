
import cv2
import numpy as np

from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

from backend.predict import predict_emotions


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def allowed_file(filename):

    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# Home page
@app.route("/")
def home():

    return render_template("index.html")


# About page
@app.route("/about")
def about():

    return render_template("about.html")


# Emotion prediction
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Please select an image"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No image selected"
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Only JPG and PNG images are allowed"
        }), 400

    try:

        image_bytes = file.read()

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            return jsonify({
                "error": "Invalid image file"
            }), 400

        result = predict_emotions(image)

        if "error" in result:
            return jsonify(result), 400

        return jsonify(result)

    except Exception as e:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": str(e)
        }), 500


# File size error
@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Image size must be below 10 MB"
    }), 413


if __name__ == "__main__":

    app.run(debug=True)

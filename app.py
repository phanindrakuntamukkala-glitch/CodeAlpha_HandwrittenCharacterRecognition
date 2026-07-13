from flask import Flask, render_template, request
import os
import time
import tensorflow as tf
from predict import predict_digit

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded."

    file = request.files["image"]

    if file.filename == "":
        return "No file selected."

    if not allowed_file(file.filename):
        return "Only PNG, JPG and JPEG images are allowed."

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(filepath)

    start_time = time.time()

    digit, confidence = predict_digit(filepath)

    prediction_time = round((time.time() - start_time) * 1000, 2)

    return render_template(
        "result.html",
        digit=digit,
        confidence=round(confidence, 2),
        image=file.filename,
        prediction_time=prediction_time,
        tensorflow_version=tf.__version__,
        accuracy="99.23%",
        dataset="MNIST"
    )


@app.errorhandler(413)
def too_large(e):
    return "Image size must be less than 5 MB."


@app.route("/architecture")
def architecture():
    return render_template("architecture.html")



@app.route("/model-info")
def model_info():

    model_details = {
        "project_name": "AI Handwritten Character Recognition",
        "model_name": "Convolutional Neural Network (CNN)",
        "dataset": "MNIST",
        "framework": f"TensorFlow {tf.__version__}",
        "backend": "Flask",
        "language": "Python 3",
        "frontend": "HTML, CSS, JavaScript",
        "image_size": "28 × 28 Pixels",
        "training_images": "60,000",
        "testing_images": "10,000",
        "classes": "10 (Digits 0-9)",
        "epochs": 10,
        "optimizer": "Adam",
        "loss_function": "Sparse Categorical Crossentropy",
        "activation": "ReLU + Softmax",
        "accuracy": "99.23%",
        "model_file": "cnn_model.h5",
        "prediction": "Digit + Confidence Score"
    }

    return render_template(
        "model_info.html",
        model=model_details
    )


@app.route("/performance")
def performance():
    return render_template("performance.html")

if __name__ == "__main__":
    app.run(debug=True)
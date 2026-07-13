import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/cnn_model.h5")

def predict_digit(image_path):
    # Read image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None, None

    # Resize to 28x28
    img = cv2.resize(img, (28, 28))

    # Invert colors
    img = 255 - img

    # Normalize
    img = img.astype("float32") / 255.0

    # Reshape
    img = img.reshape(1, 28, 28, 1)

    prediction = model.predict(img, verbose=0)

    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)

    return digit, confidence


if __name__ == "__main__":
    digit, confidence = predict_digit("test.png")

    if digit is None:
        print("Image not found.")
    else:
        print(f"Prediction : {digit}")
        print(f"Confidence : {confidence:.2f}%")
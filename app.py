from flask import Flask, render_template, request
import os
import cv2
import numpy as np
from keras.applications.mobilenet_v2 import (
    MobileNetV2, preprocess_input, decode_predictions
)

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load pretrained ImageNet model
model = MobileNetV2(weights="imagenet")

@app.route("/", methods=["GET", "POST"])
def home():
    image_path = None
    predictions = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename != "":
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(image_path)

            # Read and preprocess image
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            img = np.expand_dims(img, axis=0)
            img = preprocess_input(img)

            # Predict
            preds = model.predict(img)
            decoded = decode_predictions(preds, top=5)[0]

            predictions = [
                (label.replace("_", " ").title(), round(conf * 100, 2))
                for (_, label, conf) in decoded
            ]

    return render_template(
        "index.html",
        image=image_path,
        predictions=predictions
    )

if __name__ == "__main__":
    app.run(debug=True)

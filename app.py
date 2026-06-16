from flask import Flask, render_template, request
import tensorflow as tf
from PIL import Image
import numpy as np

app = Flask(__name__)

model = tf.keras.models.load_model("brain_tumor_model.h5")

classes = ["glioma", "meningioma", "notumor", "pituitary"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    img = Image.open(file).convert("RGB")
    img = img.resize((128,128))

    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    result = classes[np.argmax(prediction)]
    confidence = np.max(prediction)*100

    return f"""
<html>
<body style="font-family:Arial;background:#f4f6f9;">

<div style="
width:500px;
margin:100px auto;
background:white;
padding:30px;
border-radius:15px;
box-shadow:0 0 15px rgba(0,0,0,0.1);
text-align:center;
">

<h1>🧠 Brain Tumor Detection Result</h1>

<h2>Prediction: {result.upper()}</h2>

<h3>Confidence: {confidence:.2f}%</h3>

<a href="/" style="
text-decoration:none;
padding:10px 20px;
background:#4CAF50;
color:white;
border-radius:8px;
">
Try Another Image
</a>

</div>

</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=True)
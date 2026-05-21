from flask import Flask, render_template_string, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
from werkzeug.utils import secure_filename
import os

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("models/new_deepfake_detector.h5")

# =========================
# FLASK APP
# =========================
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

IMG_SIZE = 128

# =========================
# HTML TEMPLATE
# =========================
HTML_PAGE = '''
<!DOCTYPE html>
<html>
<head>
    <title>DeepFake Detector AI</title>

    <style>

        *{
            margin:0;
            padding:0;
            box-sizing:border-box;
            font-family:Arial;
        }

        body{
            background:linear-gradient(135deg,#0f172a,#1e293b,#111827);
            height:100vh;
            display:flex;
            justify-content:center;
            align-items:center;
            overflow:hidden;
            color:white;
        }

        .card{
            width:500px;
            padding:40px;
            border-radius:25px;
            background:rgba(255,255,255,0.08);
            backdrop-filter:blur(20px);
            border:1px solid rgba(255,255,255,0.1);
            text-align:center;
            box-shadow:0 0 40px rgba(0,0,0,0.5);
            animation:fade 1s ease;
        }

        @keyframes fade{
            from{
                opacity:0;
                transform:translateY(20px);
            }
            to{
                opacity:1;
                transform:translateY(0);
            }
        }

        h1{
            margin-bottom:15px;
            font-size:40px;
        }

        p{
            opacity:0.8;
            margin-bottom:25px;
        }

        input[type=file]{
            margin:20px 0;
            color:white;
        }

        button{
            padding:14px 28px;
            border:none;
            border-radius:12px;
            background:linear-gradient(90deg,#06b6d4,#8b5cf6);
            color:white;
            cursor:pointer;
            font-size:16px;
            transition:0.3s;
        }

        button:hover{
            transform:scale(1.05);
            box-shadow:0 0 20px #06b6d4;
        }

        img{
            width:250px;
            margin-top:20px;
            border-radius:15px;
        }

        .result{
            margin-top:25px;
            font-size:24px;
            font-weight:bold;
        }

        .confidence{
            margin-top:10px;
            font-size:18px;
            opacity:0.9;
        }

    </style>

</head>

<body>

<div class="card">

    <h1>DeepFake Detector</h1>

    <p>AI Powered Face Authenticity Analysis</p>

    <form method="POST" enctype="multipart/form-data">

        <input type="file" name="image" required>

        <br>

        <button type="submit">Analyze Image</button>

    </form>

    {% if result %}

        <img src="{{ image_path }}">

        <div class="result">{{ result }}</div>

        <div class="confidence">
            Confidence: {{ confidence }}%
        </div>

    {% endif %}

</div>

</body>
</html>
'''

# =========================
# HOME ROUTE
# =========================
@app.route('/', methods=['GET', 'POST'])

def home():

    result = None
    confidence = None
    image_path = None

    if request.method == 'POST':

        file = request.files['image']

        if file:

            filename = secure_filename(file.filename)

            filepath = os.path.join(UPLOAD_FOLDER, filename)

            file.save(filepath)

            # Preprocess Image
            img = load_img(filepath, target_size=(IMG_SIZE, IMG_SIZE))

            img = img_to_array(img)

            img = img / 255.0

            img = np.expand_dims(img, axis=0)

            # Predict
            prediction = model.predict(img)[0][0]

            confidence = round(float(prediction) * 100, 2)

            if prediction > 0.5:
                result = "Fake Face Detected"
            else:
                result = "Real Face Detected"
                confidence = round(100 - confidence, 2)

            image_path = filepath

    return render_template_string(
        HTML_PAGE,
        result=result,
        confidence=confidence,
        image_path=image_path
    )

# =========================
# RUN APP
# =========================
if __name__ == '__main__':
    app.run(debug=True)
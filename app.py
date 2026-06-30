from report import create_report
from flask import send_file
from flask import Flask, render_template, request, redirect, url_for, session
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from gradcam import make_gradcam_heatmap, save_gradcam

app = Flask(__name__)
app.secret_key = "pneumonia_detection_secret"
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = load_model("pneumonia_detector.keras")

latest_result = {}
@app.route("/")
def home():

    data = session.pop("result", None)

    if data:
        return render_template("index.html", **data)

    return render_template(
        "index.html",
        prediction=None,
        image=None,
        gradcam_image=None,
        normal_confidence=0,
        pneumonia_confidence=0,
        result_class="",
        advice=None
    )
@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]

    if file.filename == "":
        return "No file selected"

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224, 224))
    img = image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0]

    normal_prob = prediction[0]
    pneumonia_prob = prediction[1]

        # Generate Grad-CAM
    heatmap = make_gradcam_heatmap(
        img,
        model,
        "block5_conv4"
    )

    gradcam_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        "gradcam_" + file.filename
    )

    save_gradcam(
        filepath,
        heatmap,
        gradcam_path
    )

    if pneumonia_prob > normal_prob:

        result = f"🫁 PNEUMONIA Detected ({pneumonia_prob*100:.2f}%)"

        result_class = "pneumonia"

        advice = [
            "Consult a pulmonologist or physician as soon as possible.",
            "Do not self-medicate with antibiotics.",
            "Drink plenty of fluids and get adequate rest.",
            "Monitor symptoms such as fever, cough, chest pain, or difficulty breathing.",
            "Seek emergency medical attention if breathing becomes severe."
        ]

    else:

        result = f"✅ NORMAL Chest X-Ray ({normal_prob*100:.2f}%)"

        result_class = "normal"

        advice = [
        "No signs of pneumonia were detected.",
        "Maintain good respiratory hygiene.",
        "Stay hydrated and maintain a healthy lifestyle.",
        "If symptoms continue, consult a healthcare professional.",
        "Attend routine health checkups when necessary."
        ]
    global latest_result

    latest_result = {
    "prediction": result,
    "normal_confidence": normal_prob * 100,
    "pneumonia_confidence": pneumonia_prob * 100,
    "advice": advice,
    "image": file.filename,
    "gradcam_image": "gradcam_" + file.filename
    }

    session["result"] = {
    "prediction": result,
    "image": file.filename,
    "gradcam_image": "gradcam_" + file.filename,
    "normal_confidence": float(normal_prob * 100),
    "pneumonia_confidence": float(pneumonia_prob * 100),
    "result_class": result_class,
    "advice": advice
}

    return redirect(url_for("home"))

@app.route("/download-report")
def download_report():

    original_image = os.path.join(
        app.config["UPLOAD_FOLDER"],
        latest_result["image"]
    )

    gradcam_image = os.path.join(
        app.config["UPLOAD_FOLDER"],
        latest_result["gradcam_image"]
    )

    create_report(
        "Pneumonia_Report.pdf",
        latest_result["prediction"],
        latest_result["normal_confidence"],
        latest_result["pneumonia_confidence"],
        latest_result["advice"],
        original_image,
        gradcam_image
    )

    return send_file(
        "Pneumonia_Report.pdf",
        as_attachment=True
    )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
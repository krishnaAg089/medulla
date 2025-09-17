from flask import Flask, render_template, request
import os
from emotion_detector import final_emotion

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("image")
        if file:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)
            
            predictions, overall_emotion, output_image = final_emotion(file_path)
            return render_template("index.html",
                                   predictions=predictions,
                                   overall_emotion=overall_emotion,
                                   output_image=output_image)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)

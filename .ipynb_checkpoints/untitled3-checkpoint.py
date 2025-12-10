# app.py
from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)
app.secret_key = "your_secret_key"  # Needed if you use sessions or flash messages

# ---------------------------
# Load Model and Encoders
# ---------------------------
model = joblib.load("edu2job_gradient_boosting_model.pkl")
encoders = joblib.load("edu2job_encoders.pkl")

# Load original dataset to decode Job Role
df_original = pd.read_excel("Edu2Job_dataset.xlsx")
le_job = LabelEncoder()
le_job.fit(df_original["Job Role"])

# ---------------------------
# Function: Predict Job
# ---------------------------
def predict_job(user_input):
    input_df = pd.DataFrame([user_input])
    for col in encoders:
        if col in input_df:
            input_df[col] = encoders[col].transform(input_df[col])
    pred_encoded = model.predict(input_df)
    pred_job = le_job.inverse_transform(pred_encoded)
    return pred_job[0]

# ---------------------------
# Routes
# ---------------------------

# Home or dashboard page
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    recommended_job = ""
    if request.method == "POST":
        # Get user input from form
        user_input = {
            "Degree": request.form["Degree"],
            "Major": request.form["Major"],
            "Specialization": request.form["Specialization"],
            "CGPA": float(request.form["CGPA"]),
            "Skills": request.form["Skills"],
            "Certification": request.form["Certification"],
            "Years of Experience": float(request.form["YearsOfExperience"]),
            "Preferred Industry": request.form["PreferredIndustry"]
        }
        # Predict job
        recommended_job = predict_job(user_input)
    return render_template("dashboard.html", recommended_job=recommended_job)

# Example: login page
@app.route("/login", methods=["GET", "POST"])
def login():
    # Your existing login code
    return render_template("login.html")

# Example: profile page
@app.route("/profile")
def profile():
    # Your existing profile code
    return render_template("profile.html")

# Other routes: register, settings, change password, etc.
# Keep using your existing templates
# @app.route("/register")
# def register(): ...

# ---------------------------
# Run the Flask App
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)

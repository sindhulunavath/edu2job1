# app.py
from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)
# ---------------------------
# Store prediction history (in-memory)
# ---------------------------
prediction_history = []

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
# ---------------------------
# Function: Predict Top 3 Jobs
# ---------------------------
def predict_job(user_input):
    """
    Takes a dictionary of user input, encodes it using saved encoders,
    predicts top 3 job roles with probabilities using the Gradient Boosting model.
    Returns a list of dicts: [{'role': job_name, 'prob': probability}, ...]
    """
    input_df = pd.DataFrame([user_input])

    # Encode categorical columns
    for col in encoders:
        if col in input_df:
            input_df[col] = encoders[col].transform(input_df[col])

    # Predict probabilities for all classes
    probs = model.predict_proba(input_df)[0]

    # Get top 3 indices
    top3_idx = probs.argsort()[-3:][::-1]

    # Convert indices to actual job roles
    top3_jobs = []
    for idx in top3_idx:
        role_name = le_job.inverse_transform([idx])[0]
        prob_percent = round(probs[idx]*100, 2)
        top3_jobs.append({'role': role_name, 'prob': prob_percent})

    return top3_jobs

# ---------------------------
# Routes
# ---------------------------

# Home or dashboard page
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    recommended_jobs = []
    if request.method == "POST":
        # Collect user input from the form
        user_input = {
            "Degree": request.form["degree"],
            "Major": request.form["major"],
            "Specialization": request.form["specialization"],
            "CGPA": float(request.form["cgpa"]),
            "Skills": request.form["skills"],
            "Certification": request.form["certification"],
            "Years of Experience": float(request.form["years_of_experience"]),
            "Preferred Industry": request.form["preferred_industry"]
        }

        # Get top 3 job predictions
        recommended_jobs = predict_job(user_input)

    return render_template("dashboard.html", recommended_jobs=recommended_jobs)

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

#edit profile 
@app.route("/edit_profile", methods=["GET", "POST"])
def edit_profile():
    # Your edit profile logic
    return render_template("edit_profile.html")

#settigs 
@app.route("/settings", methods=["GET", "POST"])
def settings():
    # Your settings logic here
    return render_template("settings.html")
#logout 
@app.route("/logout")
def logout_new():
    # Clear session if used
    session.clear()
    flash("You have been logged out successfully.")
    return redirect(url_for("login"))

# Other routes: register, settings, change password, etc.
# Keep using your existing templates
# @app.route("/register")
# def register(): ...

# ---------------------------
# Run the Flask App
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)

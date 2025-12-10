# ---------------------------------------------------------
# Edu2Job - Session-based Backend (app.py)
# ---------------------------------------------------------

from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.preprocessing import LabelEncoder
from functools import wraps
import matplotlib
matplotlib.use('Agg')  # For servers without GUI
import matplotlib.pyplot as plt
import os
import uuid
from datetime import datetime

# ------------------ APP CONFIG ------------------------
app = Flask(__name__)
app.secret_key = "your_secret_key"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///edu2job.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# ------------------ TEMPLATE FILTER ------------------------

@app.template_filter('color_palette')
def color_palette(index):
    colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99','#c2c2f0','#ffb3e6']
    return colors[index % len(colors)]

# ------------------ DATABASE --------------------------
db = SQLAlchemy(app)

# ------------------ MODELS ----------------------------
class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    security_question = db.Column(db.String(200))
    security_answer = db.Column(db.String(200))
    degree = db.Column(db.String(100))
    major = db.Column(db.String(100))
    specialization = db.Column(db.String(100))
    cgpa = db.Column(db.Float)
    skills = db.Column(db.String(500))
    certification = db.Column(db.String(200))
    experience = db.Column(db.Float)
    preferred_industry = db.Column(db.String(100))

    # relationship with Prediction
    predictions = db.relationship("Prediction", backref="user", lazy=True)


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    input_data = db.Column(db.Text, nullable=False)       # store input as JSON
    predicted_jobs = db.Column(db.Text, nullable=False)   # store predicted jobs as JSON
    date = db.Column(db.DateTime, default=datetime.utcnow)

# ------------------ CREATE TABLES ---------------------
with app.app_context():
    db.create_all()

# ------------------ LOAD ML MODEL & ENCODERS ----------
model = joblib.load("edu2job_gradient_boosting_model.pkl")
encoders = joblib.load("edu2job_encoders.pkl")
df_original = pd.read_excel("Edu2Job_dataset.xlsx")
le_job = LabelEncoder()
le_job.fit(df_original["Job Role"])

# ------------------ PREDICTION FUNCTION ----------------
def predict_job(user_input, top_n=None):
    """
    Predict job roles based on user input.
    Handles unseen categorical values by assigning 'unknown' if available.
    Returns a list of dicts with role names and probability percentages.
    
    Parameters:
        user_input (dict): User's profile info.
        top_n (int, optional): Number of top predictions to return. 
                               If None, returns all jobs.
    """
    input_df = pd.DataFrame([user_input])

    # Encode categorical columns safely
    for col in encoders:
        if col in input_df.columns:
            enc = encoders[col]
            value = input_df.at[0, col]

            # Handle unseen values
            if value not in enc.classes_:
                if 'unknown' in enc.classes_:
                    value = 'unknown'
                else:
                    value = enc.classes_[0]

            input_df[col] = enc.transform([value])

    # Predict probabilities
    try:
        probs = model.predict_proba(input_df)[0]
    except Exception as e:
        print("Prediction error in model:", e)
        probs = np.zeros(len(le_job.classes_))

    # Create list of all jobs with probabilities
    all_jobs = []
    for idx, prob in enumerate(probs):
        role_name = le_job.inverse_transform([idx])[0]
        prob_percent = round(prob * 100, 2)
        all_jobs.append({'role': role_name, 'prob': prob_percent})

    # Sort by probability descending
    all_jobs.sort(key=lambda x: x['prob'], reverse=True)

    # Return top_n if specified, else return all
    if top_n:
        return all_jobs[:top_n]
    return all_jobs

# ------------------ GRAPH GENERATION FUNCTIONS ----------------
def generate_prob_bar_chart(job_results):
    labels = [job["role"] for job in job_results]
    probabilities = [job["prob"] for job in job_results]

    filename = f"prob_bar_{uuid.uuid4()}.png"
    filepath = os.path.join("static", "charts", filename)

    plt.figure(figsize=(6, 4))
    plt.bar(labels, probabilities, color="#1976d2")
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Probability (%)")
    plt.title("Job Role Probability Distribution")
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()

    return filename

# ---------------- PIE CHART ----------------
def generate_prob_pie_chart(job_results):
    import matplotlib.pyplot as plt
    import os, uuid

    if not job_results:
        return None

    labels = [job["role"] for job in job_results]
    probabilities = [job["prob"] for job in job_results]

    # Generate unique filename
    filename = f"prob_pie_chart_{uuid.uuid4()}.png"
    filepath = os.path.join("static", "charts", filename)

    plt.figure(figsize=(8, 6))

    # Use tab20 colormap and repeat colors if needed
    colors = plt.cm.tab20.colors
    colors = [colors[i % len(colors)] for i in range(len(labels))]

    # Create pie chart without labels directly on slices
    wedges, texts, autotexts = plt.pie(
        probabilities,
        autopct='%1.1f%%',
        startangle=90,
        labels=None,
        colors=colors
    )

    # Add legend outside chart
    plt.legend(
        wedges, labels,
        title="Job Roles",
        bbox_to_anchor=(1, 0, 0.5, 1),
        loc="center left"
    )

    plt.axis('equal')  # Keep circle aspect ratio
    plt.title("Job Role Probability Distribution")
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()

    return filename


# ------------------ LOGIN REQUIRED DECORATOR ----------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first!")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

# ------------------ REGISTER --------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]
        security_question = request.form["security_question"]
        security_answer = request.form["security_answer"]

        if User.query.filter((User.username==username)|(User.email==email)).first():
            flash("Username or email already exists!")
            return redirect(url_for("register"))

        new_user = User(
            username=username,
            email=email,
            password=generate_password_hash(password),
            security_question=security_question,
            security_answer=generate_password_hash(security_answer)
        )
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful! Please login.")
        return redirect(url_for("login"))

    return render_template("register.html")
    
#-------login-------


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        # User is already logged in
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        user = User.query.filter((User.username == username) | (User.email == username)).first()
        
        if user and check_password_hash(user.password, password):
            session["user_id"] = user.id
            flash("Login successful!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password", "danger")
            return redirect(url_for("login"))

    # GET request renders login page
    return render_template("login.html")

# ------------------ LOGOUT ----------------------------
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully!")
    return redirect(url_for("login"))

# ----------------- DASHBOARD -----------------
@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    user = User.query.get(session["user_id"])
    recommended_jobs = []
    prob_bar_chart = None
    prob_pie_chart = None

    if request.method == "POST":
        # Get user input from form
        user_input = {
            "Degree": request.form.get("Degree", ""),
            "Major": request.form.get("Major", ""),
            "Specialization": request.form.get("Specialization", ""),
            "CGPA": float(request.form.get("CGPA", 0)),
            "Skills": request.form.get("Skills", ""),
            "Certification": request.form.get("Certification", ""),
            "Years of Experience": float(request.form.get("YearsOfExperience", 0)),
            "Preferred Industry": request.form.get("PreferredIndustry", "")
        }

        try:
            # Update user's profile with entered data
            user.degree = user_input["Degree"]
            user.major = user_input["Major"]
            user.specialization = user_input["Specialization"]
            user.cgpa = user_input["CGPA"]
            user.skills = user_input["Skills"]
            user.certification = user_input["Certification"]
            user.experience = user_input["Years of Experience"]
            user.preferred_industry = user_input["Preferred Industry"]
            db.session.commit()

            # Get all job predictions
            recommended_jobs = predict_job(user_input)

            # Generate charts for all predictions
            prob_bar_chart = generate_prob_bar_chart(recommended_jobs)
            prob_pie_chart = generate_prob_pie_chart(recommended_jobs)

        except Exception as e:
            print("Prediction error:", e)
            recommended_jobs = [{"role": "N/A", "prob": 0}]
            prob_bar_chart = None
            prob_pie_chart = None

        # Save prediction history
        new_prediction = Prediction(
            user_id=user.id,
            input_data=json.dumps(user_input),
            predicted_jobs=json.dumps(recommended_jobs)
        )
        db.session.add(new_prediction)
        db.session.commit()

    return render_template(
        "dashboard.html",
        user=user,
        recommended_jobs=recommended_jobs,
        prob_bar_chart=prob_bar_chart,
        prob_pie_chart=prob_pie_chart
    )

# ------------------ PROFILE ---------------------------
@app.route("/profile")
@login_required
def profile():
    user = User.query.get(session["user_id"])
    return render_template("profile.html", user=user)

@app.route("/edit_profile", methods=["GET", "POST"])
@login_required
def edit_profile():
    user = User.query.get(session["user_id"])

    if request.method == "POST":
        user.degree = request.form.get("degree")
        user.major = request.form.get("major")
        user.specialization = request.form.get("specialization")
        user.cgpa = request.form.get("cgpa")
        user.skills = request.form.get("skills")
        user.certification = request.form.get("certification")
        user.experience = request.form.get("experience")
        user.preferred_industry = request.form.get("preferred_industry")

        db.session.commit()
        flash("Profile updated successfully!")
        return redirect(url_for("profile"))

    return render_template("edit_profile.html", profile=user)


# ------------------ SAVE PROFILE ----------------------
@app.route("/save_profile", methods=["POST"])
@login_required
def save_profile():
    user = User.query.get(session["user_id"])
    user.degree = request.form["Degree"]
    user.major = request.form["Major"]
    user.specialization = request.form["Specialization"]
    user.cgpa = request.form["CGPA"]
    user.skills = request.form["Skills"]
    user.certification = request.form["Certification"]
    user.experience = request.form["YearsOfExperience"]
    user.preferred_industry = request.form["PreferredIndustry"]

    db.session.commit()
    flash("Profile updated successfully!")
    return redirect(url_for("dashboard"))

# ------------------ FORGOT PASSWORD ------------------
@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    identifier = None
    security_question = None
    show_new_password = False

    if request.method == "POST":
        identifier = request.form.get("identifier")
        user = User.query.filter((User.username == identifier) | (User.email == identifier)).first()

        if not user:
            flash("User not found")
            return render_template("forgot_password.html", identifier=identifier)

        security_answer = request.form.get("security_answer")
        new_password = request.form.get("new_password")

        if security_answer:
            if check_password_hash(user.security_answer, security_answer):
                if new_password:
                    user.password = generate_password_hash(new_password)
                    db.session.commit()
                    flash("Password reset successful! Please login.")
                    return redirect(url_for("login"))
                show_new_password = True
                security_question = user.security_question
            else:
                flash("Incorrect security answer")
                security_question = user.security_question
        else:
            security_question = user.security_question

    return render_template(
        "forgot_password.html",
        identifier=identifier,
        security_question=security_question,
        show_new_password=show_new_password
    )

#-----------setting---------

@app.route("/settings")
def settings():
    user_id = session.get("user_id")
    if not user_id:
        return redirect(url_for("login"))

    user = User.query.get(user_id)
    if not user:
        return redirect(url_for("login"))

    return render_template("settings.html", user=user)
    
# ------------------ PREDICTION HISTORY -----------
@app.route("/prediction_history")
@login_required
def prediction_history():
    user_id = session["user_id"]

    # Fetch the logged-in user
    user = User.query.get(user_id)

    # Fetch predictions (latest first)
    predictions = Prediction.query.filter_by(user_id=user_id).order_by(
        Prediction.date.desc()
    ).all()

    # Convert stored JSON text to Python objects
    for p in predictions:
        try:
            p.input_data = json.loads(p.input_data)
            p.predicted_jobs = json.loads(p.predicted_jobs)
        except:
            p.input_data = {}
            p.predicted_jobs = []

    return render_template("prediction_history.html", user=user, predictions=predictions)

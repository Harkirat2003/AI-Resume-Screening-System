import os
from datetime import datetime

import joblib
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, url_for
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_sqlalchemy import SQLAlchemy

load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "resume-screening-secret")
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL", "sqlite:///resume_screening.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "resume_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "AI_Resume_Screening.csv")

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message_category = "warning"


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(30), default="candidate")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def check_password(self, password):
        return bcrypt.check_password_hash(self.password_hash, password)


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    candidate_name = db.Column(db.String(150), nullable=False)
    skills = db.Column(db.Text, nullable=False)
    experience_years = db.Column(db.Integer, nullable=False)
    education = db.Column(db.String(120), nullable=False)
    certifications = db.Column(db.Text, nullable=False)
    job_role = db.Column(db.String(120), nullable=False)
    salary_expectation = db.Column(db.Integer, nullable=False)
    projects_count = db.Column(db.Integer, nullable=False)
    ai_score = db.Column(db.Integer, nullable=False)
    prediction = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run: python train_model.py")
    return joblib.load(MODEL_PATH)


def dataset_options():
    df = pd.read_csv(DATA_PATH)
    return {
        "skills": sorted(df["Skills"].dropna().unique().tolist()),
        "education": sorted(df["Education"].dropna().unique().tolist()),
        "certifications": sorted(df["Certifications"].dropna().unique().tolist()),
        "job_roles": sorted(df["Job Role"].dropna().unique().tolist()),
    }


def admin_required(func):
    from functools import wraps

    @wraps(func)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != "admin":
            flash("Admin access required.", "danger")
            return redirect(url_for("dashboard"))
        return func(*args, **kwargs)

    return wrapper


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        role = request.form.get("role", "candidate")

        if role not in ["hr", "candidate"]:
            role = "candidate"
        if User.query.filter_by(email=email).first():
            flash("Email already registered. Please login.", "warning")
            return redirect(url_for("login"))

        user = User(name=name, email=email, password_hash=bcrypt.generate_password_hash(password).decode("utf-8"), role=role)
        db.session.add(user)
        db.session.commit()
        flash("Registration successful. Please login.", "success")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            flash(f"Welcome {user.name}!", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Logged out successfully.", "info")
    return redirect(url_for("home"))


@app.route("/dashboard")
@login_required
def dashboard():
    total_predictions = Prediction.query.count()
    selected = Prediction.query.filter_by(prediction="Selected").count()
    rejected = Prediction.query.filter_by(prediction="Rejected").count()
    users_count = User.query.count()

    if current_user.role == "admin":
        recent = Prediction.query.order_by(Prediction.created_at.desc()).limit(8).all()
        return render_template("admin_dashboard.html", total_predictions=total_predictions, selected=selected, rejected=rejected, users_count=users_count, recent=recent)

    my_predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).limit(8).all()
    return render_template("user_dashboard.html", total_predictions=total_predictions, selected=selected, rejected=rejected, my_predictions=my_predictions)


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    options = dataset_options()
    if request.method == "POST":
        form_data = {
            "Skills": request.form.get("skills"),
            "Experience (Years)": int(request.form.get("experience_years", 0)),
            "Education": request.form.get("education"),
            "Certifications": request.form.get("certifications"),
            "Job Role": request.form.get("job_role"),
            "Salary Expectation ($)": int(request.form.get("salary_expectation", 0)),
            "Projects Count": int(request.form.get("projects_count", 0)),
            "AI Score (0-100)": int(request.form.get("ai_score", 0)),
        }
        model_bundle = load_model()
        input_df = pd.DataFrame([form_data], columns=model_bundle["features"])
        prediction = model_bundle["pipeline"].predict(input_df)[0]
        probabilities = model_bundle["pipeline"].predict_proba(input_df)[0]
        classes = model_bundle["pipeline"].classes_
        confidence = round(float(probabilities[list(classes).index(prediction)]) * 100, 2)

        record = Prediction(
            user_id=current_user.id,
            candidate_name=request.form.get("candidate_name", "Unknown Candidate"),
            skills=form_data["Skills"],
            experience_years=form_data["Experience (Years)"],
            education=form_data["Education"],
            certifications=form_data["Certifications"],
            job_role=form_data["Job Role"],
            salary_expectation=form_data["Salary Expectation ($)"],
            projects_count=form_data["Projects Count"],
            ai_score=form_data["AI Score (0-100)"],
            prediction=prediction,
            confidence=confidence,
        )
        db.session.add(record)
        db.session.commit()
        return render_template("result.html", record=record)
    return render_template("predict.html", options=options)


@app.route("/history")
@login_required
def history():
    if current_user.role == "admin":
        records = Prediction.query.order_by(Prediction.created_at.desc()).all()
    else:
        records = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    return render_template("history.html", records=records)


@app.route("/users")
@login_required
@admin_required
def users():
    all_users = User.query.order_by(User.created_at.desc()).all()
    return render_template("users.html", users=all_users)


def create_default_admin():
    admin_email = "admin@gmail.com"
    if not User.query.filter_by(email=admin_email).first():
        admin = User(
            name="Admin",
            email=admin_email,
            password_hash=bcrypt.generate_password_hash("admin123").decode("utf-8"),
            role="admin",
        )
        db.session.add(admin)
        db.session.commit()


with app.app_context():
    db.create_all()
    create_default_admin()


if __name__ == "__main__":
    app.run(debug=True)

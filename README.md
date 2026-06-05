# AI Resume Screening System - Classification ML Project

This project predicts whether a candidate should be **Selected** or **Rejected** using an ML classification model trained on `AI_Resume_Screening.csv`.

## Features

- User registration and login
- Admin login
- HR, Candidate and Candidate roles
- Resume screening form
- ML prediction using Random Forest Classifier
- Prediction confidence score
- Admin dashboard with total users and predictions
- Prediction history saved in database
- MySQL support
- SQLite fallback, so it can run easily without MySQL setup

## Tech Stack

- Frontend: HTML, CSS
- Backend: Flask
- Machine Learning: Random Forest Classifier
- Database: MySQL / SQLite
- Libraries: Flask-Login, Flask-Bcrypt, Flask-SQLAlchemy, Pandas, Scikit-learn

## Dataset Columns Used

- Skills
- Experience (Years)
- Education
- Certifications
- Job Role
- Salary Expectation ($)
- Projects Count
- AI Score (0-100)
- Recruiter Decision

The original target values are:

- Hire → Selected
- Reject → Rejected

## Folder Structure

```text
ai_resume_screening_final/
│── app.py
│── train_model.py
│── AI_Resume_Screening.csv
│── requirements.txt
│── README.md
│── .env.example
│
├── database/
│   └── schema.sql
│
├── models/
│   └── resume_model.pkl
│
├── static/
│   └── css/
│       └── style.css
│
└── templates/
    ├── base.html
    ├── index.html
    ├── login.html
    ├── register.html
    ├── admin_dashboard.html
    ├── user_dashboard.html
    ├── predict.html
    ├── result.html
    ├── history.html
    ├── users.html
    └── table_predictions.html
```

## How to Run

### 1. Open project folder

```bash
cd ai_resume_screening_final
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate virtual environment

For Windows:

```bash
venv\Scripts\activate
```

For Mac/Linux:

```bash
source venv/bin/activate
```

### 4. Install requirements

```bash
pip install -r requirements.txt
```

### 5. Train model

The trained model is already included, but you can retrain it:

```bash
python train_model.py
```

### 6. Run Flask app

```bash
python app.py
```

Open this URL in browser:

```text
http://127.0.0.1:5000
```

## Default Admin Login

```text
Email: admin@gmail.com
Password: admin123
```

## MySQL Setup

By default, the project runs on SQLite. To use MySQL:

### 1. Open MySQL and run schema

```sql
source database/schema.sql;
```

Or copy and run the SQL code from `database/schema.sql`.

### 2. Create `.env` file

Copy `.env.example` and rename it to `.env`.

### 3. Add your MySQL connection

```env
SECRET_KEY=change-this-secret-key
DATABASE_URL=mysql+pymysql://root:your_password@localhost/ai_resume_screening
```

### 4. Run app again

```bash
python app.py
```

## Important Notes

- Admin account is created automatically when the app starts.
- Normal users cannot register as admin from the frontend.
- HR, Candidate and Candidate can register from the register page.
- Admin can view all users and all prediction records.
- Other users can view only their own recent predictions in their dashboard/history.

## Project Explanation

This system is a classification-based machine learning web application. The dataset contains candidate information such as skills, experience, education, certifications, job role, salary expectation, project count and AI score. The ML model learns patterns from previous recruiter decisions and predicts whether a new candidate should be selected or rejected.

The Flask backend handles user authentication, role-based dashboards, form input, ML prediction and database storage. The frontend is built using clean HTML and CSS. The database stores registered users and prediction history.

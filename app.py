from flask import Flask, render_template, request
import sqlite3
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

app = Flask(__name__)
DB_NAME = "students.db"

# Demo training data. Replace with real, anonymized institutional data for real use.
def train_model():
    rng = np.random.default_rng(42)
    n = 1200
    attendance = rng.uniform(40, 100, n)
    assignment = rng.uniform(0, 100, n)
    midterm = rng.uniform(0, 100, n)
    previous = rng.uniform(0, 100, n)
    study_hours = rng.uniform(0, 8, n)

    # Synthetic relationship used only to demonstrate the ML workflow.
    noise = rng.normal(0, 5, n)
    final_marks = (
        0.20 * attendance + 0.20 * assignment + 0.30 * midterm
        + 0.20 * previous + 2.0 * study_hours + noise
    )
    final_marks = np.clip(final_marks, 0, 100)

    X = np.column_stack([attendance, assignment, midterm, previous, study_hours])
    X_train, X_test, y_train, y_test = train_test_split(
        X, final_marks, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
        "r2": round(float(r2_score(y_test, predictions)), 3)
    }
    return model, metrics

model, metrics = train_model()

def init_db():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                attendance REAL,
                assignment REAL,
                midterm REAL,
                previous REAL,
                study_hours REAL,
                predicted_marks REAL,
                category TEXT,
                created_at TEXT
            )
        """)
        conn.commit()

def suggestions(attendance, assignment, midterm, previous, study_hours):
    tips = []
    if attendance < 75:
        tips.append("Try to improve class attendance and attend lessons regularly.")
    if assignment < 60:
        tips.append("Complete assignments on time and revise the related topics.")
    if midterm < 50:
        tips.append("Make a weekly revision plan and practise questions from weaker topics.")
    if previous < 50:
        tips.append("Review foundational concepts from previous units before moving ahead.")
    if study_hours < 2:
        tips.append("Build a steady study routine with focused study sessions and short breaks.")
    if not tips:
        tips.append("Keep following your current study routine and practise sample papers.")
    return tips

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            name = request.form["student_name"].strip()
            attendance = float(request.form["attendance"])
            assignment = float(request.form["assignment"])
            midterm = float(request.form["midterm"])
            previous = float(request.form["previous"])
            study_hours = float(request.form["study_hours"])
            if not name:
                raise ValueError("Please enter the student's name.")
            if any(v < 0 or v > 100 for v in [attendance, assignment, midterm, previous]):
                raise ValueError("Marks and attendance must be between 0 and 100.")
            if not 0 <= study_hours <= 16:
                raise ValueError("Study hours must be between 0 and 16.")

            predicted = float(model.predict([[attendance, assignment, midterm, previous, study_hours]])[0])
            predicted = round(max(0, min(100, predicted)), 1)
            category = "Likely to Pass" if predicted >= 40 else "Needs Support"
            tips = suggestions(attendance, assignment, midterm, previous, study_hours)

            with sqlite3.connect(DB_NAME) as conn:
                conn.execute("""
                    INSERT INTO predictions
                    (student_name, attendance, assignment, midterm, previous,
                     study_hours, predicted_marks, category, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (name, attendance, assignment, midterm, previous,
                      study_hours, predicted, category, datetime.now().strftime("%d-%m-%Y %I:%M %p")))
                conn.commit()

            return render_template("result.html", name=name, predicted=predicted,
                                   category=category, tips=tips, metrics=metrics)
        except ValueError as exc:
            return render_template("index.html", error=str(exc), metrics=metrics)
    return render_template("index.html", error=None, metrics=metrics)

@app.route("/history")
def history():
    with sqlite3.connect(DB_NAME) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 50").fetchall()
    return render_template("history.html", rows=rows)

if __name__ == "__main__":
    init_db()
    app.run(debug=True)

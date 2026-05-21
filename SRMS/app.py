from __future__ import annotations

import io
import os
import sqlite3
import base64
import csv
from datetime import date, datetime
from functools import wraps
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from textblob import TextBlob

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import (
    jsonify,
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "student_results.db"

app = Flask(__name__)
app.secret_key = os.getenv("APP_SECRET_KEY", "dev-secret-change-me")
app.config["TEACHER_USERNAME"] = os.getenv("TEACHER_USERNAME", "teacher")
app.config["TEACHER_PASSWORD"] = os.getenv("TEACHER_PASSWORD", "teacher123")


def teacher_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if session.get("user_role") != "teacher":
            flash("Teacher login required.", "error")
            return redirect(url_for("teacher_login"))
        return view(*args, **kwargs)

    return wrapped


def student_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if session.get("user_role") != "student" or not session.get("student_id"):
            flash("Student login required.", "error")
            return redirect(url_for("student_login"))
        return view(*args, **kwargs)

    return wrapped


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_number TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                student_password TEXT
            );

            CREATE TABLE IF NOT EXISTS subjects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_code TEXT UNIQUE NOT NULL,
                subject_name TEXT NOT NULL,
                max_marks INTEGER NOT NULL CHECK(max_marks > 0)
            );

            CREATE TABLE IF NOT EXISTS marks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                marks_obtained REAL NOT NULL CHECK(marks_obtained >= 0),
                UNIQUE(student_id, subject_id),
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                attendance_date TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('Present', 'Absent')),
                marked_by TEXT NOT NULL DEFAULT 'Manual',
                UNIQUE(student_id, attendance_date),
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                subject TEXT NOT NULL,
                due_date TEXT NOT NULL,
                max_marks REAL NOT NULL CHECK(max_marks > 0),
                marks_obtained REAL NOT NULL CHECK(marks_obtained >= 0),
                status TEXT NOT NULL DEFAULT 'Submitted',
                remarks TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                teacher_name TEXT NOT NULL,
                feedback_text TEXT NOT NULL,
                sentiment_label TEXT NOT NULL,
                sentiment_score REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS intervention_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                priority TEXT NOT NULL DEFAULT 'Medium',
                action_plan TEXT NOT NULL,
                follow_up_date TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            """
        )
        # Migration-safe: add student_password if database existed earlier.
        cols = [row["name"] for row in conn.execute("PRAGMA table_info(students)").fetchall()]
        if "student_password" not in cols:
            conn.execute("ALTER TABLE students ADD COLUMN student_password TEXT")
            conn.execute(
                "UPDATE students SET student_password = roll_number WHERE student_password IS NULL OR student_password = ''"
            )

        attendance_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(attendance)").fetchall()
        ]
        if "attendance_date" not in attendance_cols:
            conn.execute(
                f"ALTER TABLE attendance ADD COLUMN attendance_date TEXT DEFAULT '{date.today().isoformat()}'"
            )
        if "status" not in attendance_cols:
            conn.execute("ALTER TABLE attendance ADD COLUMN status TEXT DEFAULT 'Present'")
        if "marked_by" not in attendance_cols:
            conn.execute("ALTER TABLE attendance ADD COLUMN marked_by TEXT DEFAULT 'Manual'")

        assignment_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(assignments)").fetchall()
        ]
        if "title" not in assignment_cols:
            conn.execute("ALTER TABLE assignments ADD COLUMN title TEXT DEFAULT 'Legacy Assignment'")
        if "subject" not in assignment_cols:
            conn.execute("ALTER TABLE assignments ADD COLUMN subject TEXT DEFAULT 'General'")
        if "due_date" not in assignment_cols:
            conn.execute(
                f"ALTER TABLE assignments ADD COLUMN due_date TEXT DEFAULT '{date.today().isoformat()}'"
            )
        if "max_marks" not in assignment_cols:
            conn.execute("ALTER TABLE assignments ADD COLUMN max_marks REAL DEFAULT 100")
        if "marks_obtained" not in assignment_cols:
            conn.execute("ALTER TABLE assignments ADD COLUMN marks_obtained REAL DEFAULT 0")
            if "assignment_score" in assignment_cols:
                conn.execute(
                    "UPDATE assignments SET marks_obtained = assignment_score WHERE assignment_score IS NOT NULL"
                )
        if "status" not in assignment_cols:
            conn.execute("ALTER TABLE assignments ADD COLUMN status TEXT DEFAULT 'Submitted'")
        if "remarks" not in assignment_cols:
            conn.execute("ALTER TABLE assignments ADD COLUMN remarks TEXT")
        if "created_at" not in assignment_cols:
            conn.execute("ALTER TABLE assignments ADD COLUMN created_at TEXT DEFAULT ''")
            conn.execute(
                "UPDATE assignments SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL OR created_at = ''"
            )

        feedback_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(feedback)").fetchall()
        ]
        if "teacher_name" not in feedback_cols:
            conn.execute("ALTER TABLE feedback ADD COLUMN teacher_name TEXT DEFAULT 'Teacher'")
        if "sentiment_label" not in feedback_cols:
            conn.execute("ALTER TABLE feedback ADD COLUMN sentiment_label TEXT DEFAULT 'Neutral'")
            if "sentiment" in feedback_cols:
                conn.execute(
                    "UPDATE feedback SET sentiment_label = sentiment WHERE sentiment IS NOT NULL AND sentiment != ''"
                )
        if "sentiment_score" not in feedback_cols:
            conn.execute("ALTER TABLE feedback ADD COLUMN sentiment_score REAL DEFAULT 0")
        if "created_at" not in feedback_cols:
            conn.execute("ALTER TABLE feedback ADD COLUMN created_at TEXT DEFAULT ''")
            conn.execute(
                "UPDATE feedback SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL OR created_at = ''"
            )


def grade_from_percentage(percentage: float) -> str:
    if percentage >= 90:
        return "A+"
    if percentage >= 80:
        return "A"
    if percentage >= 70:
        return "B"
    if percentage >= 60:
        return "C"
    if percentage >= 50:
        return "D"
    return "F"


def get_results():
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT s.roll_number, s.full_name, s.class_name,
                   COALESCE(SUM(m.marks_obtained), 0) AS total_obtained,
                   COALESCE(SUM(sub.max_marks), 0) AS total_max,
                   COUNT(m.id) AS subjects_attempted
            FROM students s
            LEFT JOIN marks m ON m.student_id = s.id
            LEFT JOIN subjects sub ON sub.id = m.subject_id
            GROUP BY s.id, s.roll_number, s.full_name, s.class_name
            ORDER BY s.roll_number
            """
        ).fetchall()

    results = []
    for row in rows:
        total_max = float(row["total_max"])
        total_obtained = float(row["total_obtained"])
        percentage = (total_obtained / total_max * 100) if total_max > 0 else 0.0
        status = "PASS" if percentage >= 50 and total_max > 0 else "FAIL"
        results.append(
            {
                "roll_number": row["roll_number"],
                "full_name": row["full_name"],
                "class_name": row["class_name"],
                "subjects_attempted": row["subjects_attempted"],
                "total_obtained": round(total_obtained, 2),
                "total_max": round(total_max, 2),
                "percentage": round(percentage, 2),
                "grade": grade_from_percentage(percentage) if total_max > 0 else "N/A",
                "status": status,
            }
        )
    return results


def attendance_summary(conn: sqlite3.Connection) -> dict[int, float]:
    rows = conn.execute(
        """
        SELECT student_id,
               COUNT(*) AS total_days,
               SUM(CASE WHEN status = 'Present' THEN 1 ELSE 0 END) AS present_days
        FROM attendance
        GROUP BY student_id
        """
    ).fetchall()
    return {
        row["student_id"]: round((row["present_days"] or 0) / row["total_days"] * 100, 2)
        for row in rows
        if row["total_days"]
    }


def assignment_summary(conn: sqlite3.Connection) -> dict[int, float]:
    rows = conn.execute(
        """
        SELECT student_id,
               SUM(marks_obtained) AS obtained,
               SUM(max_marks) AS maximum
        FROM assignments
        GROUP BY student_id
        """
    ).fetchall()
    return {
        row["student_id"]: round((row["obtained"] or 0) / row["maximum"] * 100, 2)
        for row in rows
        if row["maximum"]
    }


def feedback_summary(conn: sqlite3.Connection) -> dict[int, float]:
    rows = conn.execute(
        "SELECT student_id, AVG(sentiment_score) AS score FROM feedback GROUP BY student_id"
    ).fetchall()
    return {row["student_id"]: round(row["score"] or 0, 3) for row in rows}


def get_student_performance_rows() -> list[dict]:
    with get_connection() as conn:
        students = conn.execute(
            "SELECT id, roll_number, full_name, class_name FROM students ORDER BY roll_number"
        ).fetchall()
        attendance = attendance_summary(conn)
        assignments = assignment_summary(conn)
        sentiments = feedback_summary(conn)
        marks_rows = conn.execute(
            """
            SELECT s.id,
                   COALESCE(SUM(m.marks_obtained), 0) AS total_obtained,
                   COALESCE(SUM(sub.max_marks), 0) AS total_max
            FROM students s
            LEFT JOIN marks m ON m.student_id = s.id
            LEFT JOIN subjects sub ON sub.id = m.subject_id
            GROUP BY s.id
            """
        ).fetchall()

    marks_map = {}
    for row in marks_rows:
        total_max = float(row["total_max"])
        total_obtained = float(row["total_obtained"])
        marks_map[row["id"]] = (total_obtained / total_max * 100) if total_max else 0.0

    performance = []
    for student in students:
        sid = student["id"]
        marks_pct = round(marks_map.get(sid, 0.0), 2)
        attendance_pct = attendance.get(sid, 0.0)
        assignment_pct = assignments.get(sid, 0.0)
        sentiment_score = sentiments.get(sid, 0.0)
        predicted_percentage = round(
            (marks_pct * 0.6) + (attendance_pct * 0.2) + (assignment_pct * 0.18) + ((sentiment_score + 1) * 50 * 0.02),
            2,
        )
        performance.append(
            {
                "id": sid,
                "roll_number": student["roll_number"],
                "full_name": student["full_name"],
                "class_name": student["class_name"],
                "marks_percentage": marks_pct,
                "attendance_percentage": attendance_pct,
                "assignment_percentage": assignment_pct,
                "sentiment_score": sentiment_score,
                "predicted_percentage": min(max(predicted_percentage, 0), 100),
            }
        )
    return performance


def ai_recommendations(row: dict) -> list[str]:
    recommendations = []
    if row["marks_percentage"] < 50:
        recommendations.append("Schedule remedial subject practice and weekly result reviews.")
    if row["attendance_percentage"] < 75:
        recommendations.append("Improve attendance to at least 75% for better academic continuity.")
    if row["assignment_percentage"] < 60:
        recommendations.append("Prioritize assignment completion and submission quality.")
    if row["sentiment_score"] < -0.1:
        recommendations.append("Arrange mentoring because recent feedback indicates negative learning sentiment.")
    if not recommendations:
        recommendations.append("Maintain current performance with advanced practice and peer-learning tasks.")
    return recommendations


def ai_study_plan(row: dict) -> list[str]:
    plan = []
    if row["marks_percentage"] < 50:
        plan.append("Daily 45-minute revision block for weak subjects with one practice test every Saturday.")
    elif row["marks_percentage"] < 70:
        plan.append("Three focused revision sessions per week with previous-question analysis.")
    else:
        plan.append("Advanced problem solving twice a week to push the grade band higher.")
    if row["attendance_percentage"] < 75:
        plan.append("Attendance recovery target: attend the next 10 working days without absence.")
    if row["assignment_percentage"] < 60:
        plan.append("Clear pending assignments first, then submit new work at least one day before deadline.")
    if row["sentiment_score"] < -0.1:
        plan.append("Meet mentor once this week to resolve confidence, participation, or concept blockers.")
    return plan


def performance_score(row: dict) -> int:
    score = (
        row["marks_percentage"] * 0.45
        + row["attendance_percentage"] * 0.25
        + row["assignment_percentage"] * 0.20
        + ((row["sentiment_score"] + 1) * 50) * 0.10
    )
    return int(round(min(max(score, 0), 100)))


def build_cohort_summary(predictions: list[dict]) -> dict:
    total = len(predictions)
    if not total:
        return {
            "total": 0,
            "high_risk": 0,
            "medium_risk": 0,
            "low_risk": 0,
            "avg_predicted": 0,
            "avg_attendance": 0,
            "avg_assignment": 0,
        }
    return {
        "total": total,
        "high_risk": sum(1 for p in predictions if p["risk_level"] == "High"),
        "medium_risk": sum(1 for p in predictions if p["risk_level"] == "Medium"),
        "low_risk": sum(1 for p in predictions if p["risk_level"] == "Low"),
        "avg_predicted": round(sum(p["predicted_percentage"] for p in predictions) / total, 2),
        "avg_attendance": round(sum(p["attendance_percentage"] for p in predictions) / total, 2),
        "avg_assignment": round(sum(p["assignment_percentage"] for p in predictions) / total, 2),
    }


def predict_performance() -> list[dict]:
    rows = get_student_performance_rows()
    training_x = [
        [35, 55, 40, -0.4],
        [45, 70, 50, -0.1],
        [55, 78, 60, 0.0],
        [65, 82, 70, 0.2],
        [78, 88, 82, 0.4],
        [88, 94, 90, 0.6],
    ]
    training_y = ["FAIL", "FAIL", "PASS", "PASS", "PASS", "PASS"]
    for row in rows:
        label = "PASS" if row["marks_percentage"] >= 50 and row["attendance_percentage"] >= 60 else "FAIL"
        training_x.append(
            [
                row["marks_percentage"],
                row["attendance_percentage"],
                row["assignment_percentage"],
                row["sentiment_score"],
            ]
        )
        training_y.append(label)

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(training_x, training_y)

    predictions = []
    for row in rows:
        features = [[
            row["marks_percentage"],
            row["attendance_percentage"],
            row["assignment_percentage"],
            row["sentiment_score"],
        ]]
        predicted_status = model.predict(features)[0]
        risk_factors = []
        if row["marks_percentage"] < 50:
            risk_factors.append("Low marks")
        if row["attendance_percentage"] < 75:
            risk_factors.append("Low attendance")
        if row["assignment_percentage"] < 60:
            risk_factors.append("Assignment backlog")
        if row["sentiment_score"] < -0.1:
            risk_factors.append("Negative feedback")
        row = dict(row)
        row["predicted_status"] = predicted_status
        row["risk_level"] = "High" if len(risk_factors) >= 2 else "Medium" if risk_factors else "Low"
        row["risk_factors"] = ", ".join(risk_factors) if risk_factors else "Stable"
        row["recommendations"] = ai_recommendations(row)
        row["study_plan"] = ai_study_plan(row)
        row["performance_score"] = performance_score(row)
        predictions.append(row)
    return predictions


def sentiment_from_text(text: str) -> tuple[str, float]:
    score = round(TextBlob(text).sentiment.polarity, 3)
    if score > 0.1:
        return "Positive", score
    if score < -0.1:
        return "Negative", score
    return "Neutral", score


def generate_analytics_image(results: list[dict], predictions: list[dict]) -> str:
    static_dir = BASE_DIR / "static"
    static_dir.mkdir(exist_ok=True)
    image_path = static_dir / "analytics_dashboard.png"

    names = [item["roll_number"] for item in results] or ["No Data"]
    percentages = [item["percentage"] for item in results] or [0]
    attendance = [item["attendance_percentage"] for item in predictions] or [0]
    assignment = [item["assignment_percentage"] for item in predictions] or [0]
    status_counts = {
        "PASS": sum(1 for item in predictions if item.get("predicted_status") == "PASS"),
        "FAIL": sum(1 for item in predictions if item.get("predicted_status") == "FAIL"),
    }

    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.bar(names, percentages, color="#0071e3")
    plt.title("Result Percentage")
    plt.ylabel("Percentage")
    plt.xticks(rotation=35, ha="right")

    plt.subplot(2, 2, 2)
    plt.bar(names, attendance, color="#34c759")
    plt.title("Attendance Percentage")
    plt.ylabel("Percentage")
    plt.xticks(rotation=35, ha="right")

    plt.subplot(2, 2, 3)
    plt.bar(names, assignment, color="#ff9500")
    plt.title("Assignment Performance")
    plt.ylabel("Percentage")
    plt.xticks(rotation=35, ha="right")

    plt.subplot(2, 2, 4)
    plt.pie(status_counts.values(), labels=status_counts.keys(), autopct="%1.1f%%", colors=["#34c759", "#ff3b30"])
    plt.title("AI Predicted Pass/Fail")

    plt.tight_layout()
    plt.savefig(image_path, dpi=140)
    plt.close()
    return "analytics_dashboard.png"


def get_student_ai_profile(student_id: int) -> dict | None:
    predictions = predict_performance()
    profile = next((item for item in predictions if item["id"] == student_id), None)
    if not profile:
        return None
    with get_connection() as conn:
        attendance = conn.execute(
            """
            SELECT attendance_date, status, marked_by
            FROM attendance
            WHERE student_id = ?
            ORDER BY attendance_date DESC
            LIMIT 10
            """,
            (student_id,),
        ).fetchall()
        assignments = conn.execute(
            """
            SELECT title, subject, due_date, marks_obtained, max_marks, status
            FROM assignments
            WHERE student_id = ?
            ORDER BY due_date DESC
            LIMIT 10
            """,
            (student_id,),
        ).fetchall()
        feedback_items = conn.execute(
            """
            SELECT teacher_name, feedback_text, sentiment_label, sentiment_score, created_at
            FROM feedback
            WHERE student_id = ?
            ORDER BY created_at DESC
            LIMIT 5
            """,
            (student_id,),
        ).fetchall()
        interventions = conn.execute(
            """
            SELECT priority, action_plan, follow_up_date, status, created_at
            FROM intervention_plans
            WHERE student_id = ?
            ORDER BY follow_up_date DESC
            LIMIT 5
            """,
            (student_id,),
        ).fetchall()
    profile = dict(profile)
    profile["attendance_records"] = attendance
    profile["assignment_records"] = assignments
    profile["feedback_items"] = feedback_items
    profile["interventions"] = interventions
    return profile


@app.get("/")
def home():
    role = session.get("user_role")
    if role == "teacher":
        return redirect(url_for("dashboard"))
    if role == "student":
        return redirect(url_for("student_results"))
    return render_template("landing.html")


@app.route("/teacher/login", methods=["GET", "POST"])
def teacher_login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if (
            username == app.config["TEACHER_USERNAME"]
            and password == app.config["TEACHER_PASSWORD"]
        ):
            session.clear()
            session["user_role"] = "teacher"
            session["teacher_user"] = username
            flash("Login successful.", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid credentials.", "error")
    return render_template("teacher_login.html")


@app.route("/student/login", methods=["GET", "POST"])
def student_login():
    if request.method == "POST":
        roll_number = request.form.get("roll_number", "").strip()
        password = request.form.get("password", "").strip()
        with get_connection() as conn:
            student = conn.execute(
                """
                SELECT id, roll_number, full_name
                FROM students
                WHERE roll_number = ? AND student_password = ?
                """,
                (roll_number, password),
            ).fetchone()
        if not student:
            flash("Invalid roll number or password.", "error")
            return redirect(url_for("student_login"))
        session.clear()
        session["user_role"] = "student"
        session["student_id"] = student["id"]
        session["student_name"] = student["full_name"]
        flash("Student login successful.", "success")
        return redirect(url_for("student_results"))
    return render_template("student_login.html")


@app.get("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("teacher_login"))


@app.route("/dashboard")
@teacher_required
def dashboard():
    with get_connection() as conn:
        students = conn.execute("SELECT COUNT(*) AS c FROM students").fetchone()["c"]
        subjects = conn.execute("SELECT COUNT(*) AS c FROM subjects").fetchone()["c"]
        mark_entries = conn.execute("SELECT COUNT(*) AS c FROM marks").fetchone()["c"]
        attendance_records = conn.execute("SELECT COUNT(*) AS c FROM attendance").fetchone()["c"]
        assignments = conn.execute("SELECT COUNT(*) AS c FROM assignments").fetchone()["c"]
    return render_template(
        "index.html",
        students=students,
        subjects=subjects,
        mark_entries=mark_entries,
        attendance_records=attendance_records,
        assignments=assignments,
    )


@app.route("/students", methods=["GET", "POST"])
@teacher_required
def students_page():
    if request.method == "POST":
        roll_number = request.form.get("roll_number", "").strip()
        full_name = request.form.get("full_name", "").strip()
        class_name = request.form.get("class_name", "").strip()
        student_password = request.form.get("student_password", "").strip()
        if not all([roll_number, full_name, class_name]):
            flash("All student fields are required.", "error")
            return redirect(url_for("students_page"))
        if not student_password:
            student_password = roll_number
        try:
            with get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO students (roll_number, full_name, class_name, student_password)
                    VALUES (?, ?, ?, ?)
                    """,
                    (roll_number, full_name, class_name, student_password),
                )
            flash("Student added successfully.", "success")
        except sqlite3.IntegrityError:
            flash("Roll number already exists.", "error")
        return redirect(url_for("students_page"))

    with get_connection() as conn:
        students = conn.execute(
            """
            SELECT id, roll_number, full_name, class_name, student_password
            FROM students
            ORDER BY id DESC
            """
        ).fetchall()
    return render_template("students.html", students=students)


@app.post("/students/delete/<int:student_id>")
@teacher_required
def delete_student(student_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
    flash("Student deleted.", "success")
    return redirect(url_for("students_page"))


@app.route("/subjects", methods=["GET", "POST"])
@teacher_required
def subjects_page():
    if request.method == "POST":
        subject_code = request.form.get("subject_code", "").strip()
        subject_name = request.form.get("subject_name", "").strip()
        max_marks = request.form.get("max_marks", "").strip()
        if not all([subject_code, subject_name, max_marks]):
            flash("All subject fields are required.", "error")
            return redirect(url_for("subjects_page"))
        try:
            max_marks_int = int(max_marks)
            if max_marks_int <= 0:
                raise ValueError
        except ValueError:
            flash("Max marks must be a positive integer.", "error")
            return redirect(url_for("subjects_page"))
        try:
            with get_connection() as conn:
                conn.execute(
                    "INSERT INTO subjects (subject_code, subject_name, max_marks) VALUES (?, ?, ?)",
                    (subject_code, subject_name, max_marks_int),
                )
            flash("Subject added successfully.", "success")
        except sqlite3.IntegrityError:
            flash("Subject code already exists.", "error")
        return redirect(url_for("subjects_page"))

    with get_connection() as conn:
        subjects = conn.execute(
            "SELECT id, subject_code, subject_name, max_marks FROM subjects ORDER BY id DESC"
        ).fetchall()
    return render_template("subjects.html", subjects=subjects)


@app.post("/subjects/delete/<int:subject_id>")
@teacher_required
def delete_subject(subject_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM subjects WHERE id = ?", (subject_id,))
    flash("Subject deleted.", "success")
    return redirect(url_for("subjects_page"))


@app.route("/marks", methods=["GET", "POST"])
@teacher_required
def marks_page():
    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        subject_id = request.form.get("subject_id", "").strip()
        marks_obtained = request.form.get("marks_obtained", "").strip()
        if not all([student_id, subject_id, marks_obtained]):
            flash("All mark fields are required.", "error")
            return redirect(url_for("marks_page"))
        try:
            marks_value = float(marks_obtained)
            student_id_int = int(student_id)
            subject_id_int = int(subject_id)
        except ValueError:
            flash("Student, subject, and marks must be numeric.", "error")
            return redirect(url_for("marks_page"))

        with get_connection() as conn:
            subject = conn.execute(
                "SELECT max_marks FROM subjects WHERE id = ?", (subject_id_int,)
            ).fetchone()
            if not subject:
                flash("Invalid subject selected.", "error")
                return redirect(url_for("marks_page"))
            max_marks = float(subject["max_marks"])
            if marks_value < 0 or marks_value > max_marks:
                flash(f"Marks must be between 0 and {max_marks:g}.", "error")
                return redirect(url_for("marks_page"))
            try:
                conn.execute(
                    "INSERT INTO marks (student_id, subject_id, marks_obtained) VALUES (?, ?, ?)",
                    (student_id_int, subject_id_int, marks_value),
                )
                flash("Marks saved.", "success")
            except sqlite3.IntegrityError:
                conn.execute(
                    "UPDATE marks SET marks_obtained = ? WHERE student_id = ? AND subject_id = ?",
                    (marks_value, student_id_int, subject_id_int),
                )
                flash("Marks updated.", "success")
        return redirect(url_for("marks_page"))

    with get_connection() as conn:
        students = conn.execute(
            "SELECT id, roll_number, full_name FROM students ORDER BY roll_number"
        ).fetchall()
        subjects = conn.execute(
            "SELECT id, subject_code, subject_name, max_marks FROM subjects ORDER BY subject_code"
        ).fetchall()
        marks = conn.execute(
            """
            SELECT m.id, s.roll_number, s.full_name, sub.subject_name, sub.max_marks, m.marks_obtained
            FROM marks m
            JOIN students s ON s.id = m.student_id
            JOIN subjects sub ON sub.id = m.subject_id
            ORDER BY m.id DESC
            """
        ).fetchall()
    return render_template("marks.html", students=students, subjects=subjects, marks=marks)


@app.post("/marks/delete/<int:mark_id>")
@teacher_required
def delete_mark(mark_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM marks WHERE id = ?", (mark_id,))
    flash("Mark entry deleted.", "success")
    return redirect(url_for("marks_page"))


@app.route("/attendance", methods=["GET", "POST"])
@teacher_required
def attendance_page():
    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        attendance_date = request.form.get("attendance_date", "").strip()
        status = request.form.get("status", "").strip()
        if not all([student_id, attendance_date, status]):
            flash("Student, date, and status are required.", "error")
            return redirect(url_for("attendance_page"))
        if status not in {"Present", "Absent"}:
            flash("Invalid attendance status.", "error")
            return redirect(url_for("attendance_page"))
        try:
            datetime.strptime(attendance_date, "%Y-%m-%d")
            student_id_int = int(student_id)
        except ValueError:
            flash("Invalid student or date.", "error")
            return redirect(url_for("attendance_page"))

        with get_connection() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO attendance (student_id, attendance_date, status, marked_by)
                    VALUES (?, ?, ?, 'Manual')
                    """,
                    (student_id_int, attendance_date, status),
                )
                flash("Attendance marked.", "success")
            except sqlite3.IntegrityError:
                conn.execute(
                    """
                    UPDATE attendance
                    SET status = ?, marked_by = 'Manual'
                    WHERE student_id = ? AND attendance_date = ?
                    """,
                    (status, student_id_int, attendance_date),
                )
                flash("Attendance updated.", "success")
        return redirect(url_for("attendance_page"))

    with get_connection() as conn:
        students = conn.execute(
            "SELECT id, roll_number, full_name FROM students ORDER BY roll_number"
        ).fetchall()
        records = conn.execute(
            """
            SELECT a.id, a.student_id, a.attendance_date, a.status, a.marked_by,
                   s.roll_number, s.full_name
            FROM attendance a
            JOIN students s ON s.id = a.student_id
            ORDER BY a.attendance_date DESC, s.roll_number
            """
        ).fetchall()
        percentages = attendance_summary(conn)
    return render_template(
        "attendance.html",
        students=students,
        records=records,
        percentages=percentages,
        today=date.today().isoformat(),
    )


@app.post("/attendance/delete/<int:attendance_id>")
@teacher_required
def delete_attendance(attendance_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM attendance WHERE id = ?", (attendance_id,))
    flash("Attendance record deleted.", "success")
    return redirect(url_for("attendance_page"))


@app.route("/assignments", methods=["GET", "POST"])
@teacher_required
def assignments_page():
    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        title = request.form.get("title", "").strip()
        subject = request.form.get("subject", "").strip()
        due_date = request.form.get("due_date", "").strip()
        max_marks = request.form.get("max_marks", "").strip()
        marks_obtained = request.form.get("marks_obtained", "").strip()
        status = request.form.get("status", "Submitted").strip()
        remarks = request.form.get("remarks", "").strip()
        if not all([student_id, title, subject, due_date, max_marks, marks_obtained]):
            flash("All assignment fields except remarks are required.", "error")
            return redirect(url_for("assignments_page"))
        try:
            student_id_int = int(student_id)
            max_marks_value = float(max_marks)
            marks_value = float(marks_obtained)
            datetime.strptime(due_date, "%Y-%m-%d")
            if max_marks_value <= 0 or marks_value < 0 or marks_value > max_marks_value:
                raise ValueError
        except ValueError:
            flash("Enter valid assignment marks, student, and due date.", "error")
            return redirect(url_for("assignments_page"))
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO assignments
                (student_id, title, subject, due_date, max_marks, marks_obtained, status, remarks)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (student_id_int, title, subject, due_date, max_marks_value, marks_value, status, remarks),
            )
        flash("Assignment saved.", "success")
        return redirect(url_for("assignments_page"))

    with get_connection() as conn:
        students = conn.execute(
            "SELECT id, roll_number, full_name FROM students ORDER BY roll_number"
        ).fetchall()
        assignments = conn.execute(
            """
            SELECT a.*, s.roll_number, s.full_name
            FROM assignments a
            JOIN students s ON s.id = a.student_id
            ORDER BY a.due_date DESC, a.id DESC
            """
        ).fetchall()
        percentages = assignment_summary(conn)
    return render_template(
        "assignments.html",
        students=students,
        assignments=assignments,
        percentages=percentages,
        today=date.today().isoformat(),
    )


@app.post("/assignments/delete/<int:assignment_id>")
@teacher_required
def delete_assignment(assignment_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM assignments WHERE id = ?", (assignment_id,))
    flash("Assignment deleted.", "success")
    return redirect(url_for("assignments_page"))


@app.get("/ai-performance")
@teacher_required
def ai_performance_page():
    predictions = predict_performance()
    return render_template(
        "ai_performance.html",
        predictions=predictions,
        summary=build_cohort_summary(predictions),
    )


@app.get("/academic-intelligence")
@teacher_required
def academic_intelligence_page():
    predictions = predict_performance()
    summary = build_cohort_summary(predictions)
    high_risk = [item for item in predictions if item["risk_level"] == "High"]
    toppers = sorted(predictions, key=lambda item: item["performance_score"], reverse=True)[:5]
    return render_template(
        "academic_intelligence.html",
        predictions=predictions,
        summary=summary,
        high_risk=high_risk,
        toppers=toppers,
    )


@app.route("/interventions", methods=["GET", "POST"])
@teacher_required
def interventions_page():
    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        priority = request.form.get("priority", "Medium").strip()
        action_plan = request.form.get("action_plan", "").strip()
        follow_up_date = request.form.get("follow_up_date", "").strip()
        status = request.form.get("status", "Open").strip()
        if not all([student_id, priority, action_plan, follow_up_date]):
            flash("Student, priority, action plan, and follow-up date are required.", "error")
            return redirect(url_for("interventions_page"))
        try:
            student_id_int = int(student_id)
            datetime.strptime(follow_up_date, "%Y-%m-%d")
        except ValueError:
            flash("Invalid student or follow-up date.", "error")
            return redirect(url_for("interventions_page"))
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO intervention_plans
                (student_id, priority, action_plan, follow_up_date, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (student_id_int, priority, action_plan, follow_up_date, status),
            )
        flash("Intervention plan created.", "success")
        return redirect(url_for("interventions_page"))

    predictions = predict_performance()
    with get_connection() as conn:
        students = conn.execute(
            "SELECT id, roll_number, full_name FROM students ORDER BY roll_number"
        ).fetchall()
        plans = conn.execute(
            """
            SELECT i.*, s.roll_number, s.full_name
            FROM intervention_plans i
            JOIN students s ON s.id = i.student_id
            ORDER BY i.follow_up_date ASC, i.id DESC
            """
        ).fetchall()
    return render_template(
        "interventions.html",
        students=students,
        plans=plans,
        predictions=predictions,
        today=date.today().isoformat(),
    )


@app.post("/interventions/status/<int:plan_id>")
@teacher_required
def update_intervention_status(plan_id: int):
    status = request.form.get("status", "Open").strip()
    if status not in {"Open", "In Progress", "Closed"}:
        flash("Invalid intervention status.", "error")
        return redirect(url_for("interventions_page"))
    with get_connection() as conn:
        conn.execute("UPDATE intervention_plans SET status = ? WHERE id = ?", (status, plan_id))
    flash("Intervention status updated.", "success")
    return redirect(url_for("interventions_page"))


@app.get("/students/<int:student_id>/ai-profile")
@teacher_required
def teacher_student_ai_profile(student_id: int):
    profile = get_student_ai_profile(student_id)
    if not profile:
        flash("Student AI profile not found.", "error")
        return redirect(url_for("academic_intelligence_page"))
    return render_template("student_ai_profile.html", profile=profile, teacher_view=True)


@app.get("/exports/ai-report.csv")
@teacher_required
def export_ai_report_csv():
    predictions = predict_performance()
    text_buffer = io.StringIO()
    writer = csv.writer(text_buffer)
    writer.writerow(
        [
            "Roll",
            "Name",
            "Class",
            "Marks %",
            "Attendance %",
            "Assignment %",
            "Predicted %",
            "Prediction",
            "Risk",
            "Risk Factors",
            "Performance Score",
        ]
    )
    for item in predictions:
        writer.writerow(
            [
                item["roll_number"],
                item["full_name"],
                item["class_name"],
                item["marks_percentage"],
                item["attendance_percentage"],
                item["assignment_percentage"],
                item["predicted_percentage"],
                item["predicted_status"],
                item["risk_level"],
                item["risk_factors"],
                item["performance_score"],
            ]
        )
    output = io.BytesIO(text_buffer.getvalue().encode("utf-8"))
    return send_file(
        output,
        as_attachment=True,
        download_name="ai_academic_report.csv",
        mimetype="text/csv",
    )


@app.get("/api/predictions")
@teacher_required
def api_predictions():
    predictions = predict_performance()
    return jsonify({"summary": build_cohort_summary(predictions), "students": predictions})


@app.get("/analytics")
@teacher_required
def analytics_page():
    results = get_results()
    predictions = predict_performance()
    image_name = generate_analytics_image(results, predictions)
    return render_template(
        "analytics.html",
        image_name=image_name,
        results=results,
        predictions=predictions,
    )


@app.route("/feedback", methods=["GET", "POST"])
@teacher_required
def feedback_page():
    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        teacher_name = request.form.get("teacher_name", "").strip()
        feedback_text = request.form.get("feedback_text", "").strip()
        if not all([student_id, teacher_name, feedback_text]):
            flash("Student, teacher name, and feedback are required.", "error")
            return redirect(url_for("feedback_page"))
        try:
            student_id_int = int(student_id)
        except ValueError:
            flash("Invalid student selected.", "error")
            return redirect(url_for("feedback_page"))
        label, score = sentiment_from_text(feedback_text)
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO feedback
                (student_id, teacher_name, feedback_text, sentiment_label, sentiment_score)
                VALUES (?, ?, ?, ?, ?)
                """,
                (student_id_int, teacher_name, feedback_text, label, score),
            )
        flash(f"Feedback saved with {label.lower()} sentiment.", "success")
        return redirect(url_for("feedback_page"))

    with get_connection() as conn:
        students = conn.execute(
            "SELECT id, roll_number, full_name FROM students ORDER BY roll_number"
        ).fetchall()
        feedback_items = conn.execute(
            """
            SELECT f.*, s.roll_number, s.full_name
            FROM feedback f
            JOIN students s ON s.id = f.student_id
            ORDER BY f.created_at DESC
            """
        ).fetchall()
    return render_template("feedback.html", students=students, feedback_items=feedback_items)


@app.post("/feedback/delete/<int:feedback_id>")
@teacher_required
def delete_feedback(feedback_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,))
    flash("Feedback deleted.", "success")
    return redirect(url_for("feedback_page"))


@app.route("/chatbot", methods=["GET", "POST"])
def chatbot_page():
    reply = None
    question = ""
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        text = question.lower()
        if any(word in text for word in ["attendance", "present", "absent"]):
            reply = "Attendance below 75% is risky. Open Attendance to track daily presence and improve consistency."
        elif any(word in text for word in ["assignment", "homework", "submission"]):
            reply = "Assignments improve the AI score. Submit on time and target at least 60% assignment performance."
        elif any(word in text for word in ["fail", "risk", "weak", "pass"]):
            reply = "The AI prediction checks marks, attendance, assignments, and feedback sentiment to flag pass/fail risk."
        elif any(word in text for word in ["percentage", "marks", "grade", "result"]):
            reply = "Result percentage is calculated from marks obtained divided by total maximum marks."
        elif any(word in text for word in ["feedback", "sentiment", "nlp"]):
            reply = "NLP feedback analysis uses TextBlob polarity to classify teacher feedback as positive, neutral, or negative."
        elif any(word in text for word in ["hello", "hi", "help"]):
            reply = "Hello. Ask me about results, attendance, assignments, AI prediction, feedback, or academic risk."
        else:
            reply = "I can help with academic performance, pass/fail risk, attendance, assignments, feedback sentiment, and result improvement."
    return render_template("chatbot.html", question=question, reply=reply)


@app.route("/face-attendance", methods=["GET", "POST"])
@teacher_required
def face_attendance_page():
    with get_connection() as conn:
        students = conn.execute(
            "SELECT id, roll_number, full_name FROM students ORDER BY roll_number"
        ).fetchall()
    return render_template("face_attendance.html", students=students, today=date.today().isoformat())


@app.post("/face-attendance/detect")
@teacher_required
def face_attendance_detect():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    student_id = payload.get("student_id")
    if not image_data or not student_id:
        return jsonify({"ok": False, "message": "Student and webcam frame are required."}), 400
    try:
        image_bytes = base64.b64decode(image_data.split(",", 1)[-1])
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        student_id_int = int(student_id)
    except Exception:
        return jsonify({"ok": False, "message": "Unable to read webcam frame."}), 400
    if frame is None:
        return jsonify({"ok": False, "message": "Invalid image frame."}), 400

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return jsonify({"ok": False, "message": "No face detected. Adjust lighting and try again."})

    attendance_date = date.today().isoformat()
    with get_connection() as conn:
        try:
            conn.execute(
                """
                INSERT INTO attendance (student_id, attendance_date, status, marked_by)
                VALUES (?, ?, 'Present', 'Face Detection')
                """,
                (student_id_int, attendance_date),
            )
        except sqlite3.IntegrityError:
            conn.execute(
                """
                UPDATE attendance
                SET status = 'Present', marked_by = 'Face Detection'
                WHERE student_id = ? AND attendance_date = ?
                """,
                (student_id_int, attendance_date),
            )
    return jsonify({"ok": True, "message": f"Face detected. Attendance marked present for {attendance_date}."})


@app.get("/results")
@teacher_required
def results_page():
    return render_template("results.html", results=get_results())


@app.get("/results/pdf")
@teacher_required
def results_pdf():
    data = get_results()
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 40
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(40, y, "Student Result Management System - Result Report")
    y -= 24
    pdf.setFont("Helvetica", 9)
    pdf.drawString(40, y, "Roll")
    pdf.drawString(95, y, "Name")
    pdf.drawString(250, y, "Class")
    pdf.drawString(300, y, "Total")
    pdf.drawString(350, y, "Out Of")
    pdf.drawString(400, y, "%")
    pdf.drawString(435, y, "Grade")
    pdf.drawString(480, y, "Status")
    y -= 12
    pdf.line(40, y, 540, y)
    y -= 14

    for item in data:
        if y < 40:
            pdf.showPage()
            y = height - 40
            pdf.setFont("Helvetica", 9)
        pdf.drawString(40, y, str(item["roll_number"]))
        pdf.drawString(95, y, item["full_name"][:25])
        pdf.drawString(250, y, item["class_name"][:8])
        pdf.drawString(300, y, str(item["total_obtained"]))
        pdf.drawString(350, y, str(item["total_max"]))
        pdf.drawString(400, y, str(item["percentage"]))
        pdf.drawString(435, y, item["grade"])
        pdf.drawString(480, y, item["status"])
        y -= 14

    pdf.save()
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name="student_results_report.pdf",
        mimetype="application/pdf",
    )


@app.get("/my-results")
@student_required
def student_results():
    student_id = session["student_id"]
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT s.id, s.roll_number, s.full_name, s.class_name,
                   COALESCE(SUM(m.marks_obtained), 0) AS total_obtained,
                   COALESCE(SUM(sub.max_marks), 0) AS total_max,
                   COUNT(m.id) AS subjects_attempted
            FROM students s
            LEFT JOIN marks m ON m.student_id = s.id
            LEFT JOIN subjects sub ON sub.id = m.subject_id
            WHERE s.id = ?
            GROUP BY s.id, s.roll_number, s.full_name, s.class_name
            """,
            (student_id,),
        ).fetchone()
        subject_wise = conn.execute(
            """
            SELECT sub.subject_code, sub.subject_name, sub.max_marks, COALESCE(m.marks_obtained, 0) AS marks_obtained
            FROM subjects sub
            LEFT JOIN marks m ON m.subject_id = sub.id AND m.student_id = ?
            ORDER BY sub.subject_code
            """,
            (student_id,),
        ).fetchall()

    total_max = float(row["total_max"]) if row else 0.0
    total_obtained = float(row["total_obtained"]) if row else 0.0
    percentage = (total_obtained / total_max * 100) if total_max > 0 else 0.0
    result = {
        "roll_number": row["roll_number"] if row else "",
        "full_name": row["full_name"] if row else "",
        "class_name": row["class_name"] if row else "",
        "subjects_attempted": row["subjects_attempted"] if row else 0,
        "total_obtained": round(total_obtained, 2),
        "total_max": round(total_max, 2),
        "percentage": round(percentage, 2),
        "grade": grade_from_percentage(percentage) if total_max > 0 else "N/A",
        "status": "PASS" if percentage >= 50 and total_max > 0 else "FAIL",
    }
    return render_template("student_results.html", result=result, subject_wise=subject_wise)


@app.get("/my-ai-profile")
@student_required
def student_ai_profile():
    profile = get_student_ai_profile(session["student_id"])
    if not profile:
        flash("AI profile is not available yet.", "error")
        return redirect(url_for("student_results"))
    return render_template("student_ai_profile.html", profile=profile, teacher_view=False)


@app.get("/my-results/pdf")
@student_required
def student_results_pdf():
    student_id = session["student_id"]
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT s.roll_number, s.full_name, s.class_name,
                   COALESCE(SUM(m.marks_obtained), 0) AS total_obtained,
                   COALESCE(SUM(sub.max_marks), 0) AS total_max
            FROM students s
            LEFT JOIN marks m ON m.student_id = s.id
            LEFT JOIN subjects sub ON sub.id = m.subject_id
            WHERE s.id = ?
            GROUP BY s.id, s.roll_number, s.full_name, s.class_name
            """,
            (student_id,),
        ).fetchone()

        subject_wise = conn.execute(
            """
            SELECT sub.subject_code, sub.subject_name, sub.max_marks, COALESCE(m.marks_obtained, 0) AS marks_obtained
            FROM subjects sub
            LEFT JOIN marks m ON m.subject_id = sub.id AND m.student_id = ?
            ORDER BY sub.subject_code
            """,
            (student_id,),
        ).fetchall()

    if not row:
        flash("No result data found for this student.", "error")
        return redirect(url_for("student_results"))

    total_max = float(row["total_max"])
    total_obtained = float(row["total_obtained"])
    percentage = (total_obtained / total_max * 100) if total_max > 0 else 0.0
    grade = grade_from_percentage(percentage) if total_max > 0 else "N/A"
    status = "PASS" if percentage >= 50 and total_max > 0 else "FAIL"

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4
    y = height - 40

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(40, y, "Student Result Report")
    y -= 24

    pdf.setFont("Helvetica", 10)
    pdf.drawString(40, y, f"Roll Number: {row['roll_number']}")
    y -= 16
    pdf.drawString(40, y, f"Name: {row['full_name']}")
    y -= 16
    pdf.drawString(40, y, f"Class: {row['class_name']}")
    y -= 16
    pdf.drawString(40, y, f"Total: {round(total_obtained, 2)} / {round(total_max, 2)}")
    y -= 16
    pdf.drawString(40, y, f"Percentage: {round(percentage, 2)}%")
    y -= 16
    pdf.drawString(40, y, f"Grade: {grade}    Status: {status}")
    y -= 22

    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(40, y, "Code")
    pdf.drawString(100, y, "Subject")
    pdf.drawString(320, y, "Obtained")
    pdf.drawString(400, y, "Max")
    y -= 10
    pdf.line(40, y, 520, y)
    y -= 14

    pdf.setFont("Helvetica", 10)
    for item in subject_wise:
        if y < 40:
            pdf.showPage()
            y = height - 40
            pdf.setFont("Helvetica", 10)
        pdf.drawString(40, y, str(item["subject_code"]))
        pdf.drawString(100, y, str(item["subject_name"])[:36])
        pdf.drawString(320, y, str(item["marks_obtained"]))
        pdf.drawString(400, y, str(item["max_marks"]))
        y -= 14

    pdf.save()
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"{row['roll_number']}_result.pdf",
        mimetype="application/pdf",
    )


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=3000)

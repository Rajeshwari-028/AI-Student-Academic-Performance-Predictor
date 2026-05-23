import sqlite3
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


APP_TITLE = "AI Student Academic Performance Predictor"
DB_NAME = "students.db"
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / DB_NAME


@dataclass
class PredictionResult:
    prediction: str
    risk: str
    suggestion: str


class StudentPerformanceModel:
    """Logistic regression model combined with academic eligibility rules."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(random_state=42)
        self._train()

    def _train(self):
        # Features: CGPA, Attendance, Study Hours, Assignments Completed
        x_train = np.array(
            [
                [9.2, 96, 5.5, 10],
                [8.5, 88, 4.5, 9],
                [7.8, 82, 3.5, 8],
                [7.0, 76, 3.0, 7],
                [6.3, 72, 2.5, 6],
                [5.8, 68, 2.0, 5],
                [5.2, 62, 1.8, 4],
                [4.9, 70, 2.5, 6],
                [4.2, 80, 3.0, 7],
                [3.8, 66, 1.5, 3],
                [6.0, 54, 3.0, 7],
                [7.2, 58, 4.0, 8],
                [5.5, 50, 1.0, 2],
                [3.5, 45, 0.8, 1],
                [8.0, 73, 4.0, 9],
                [6.8, 60, 2.2, 6],
            ],
            dtype=float,
        )
        y_train = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1])

        scaled_features = self.scaler.fit_transform(x_train)
        self.model.fit(scaled_features, y_train)

    def predict(self, cgpa, attendance, study_hours, assignments):
        suggestions = build_suggestions(cgpa, attendance, study_hours, assignments)

        if attendance < 60:
            return PredictionResult(
                prediction="Not Eligible",
                risk="High",
                suggestion=join_suggestions(["Attendance shortage - Not Eligible"] + suggestions),
            )

        if cgpa <= 4:
            return PredictionResult(
                prediction="Fail",
                risk="High",
                suggestion=join_suggestions(["Critical CGPA - Fail"] + suggestions),
            )

        features = np.array([[cgpa, attendance, study_hours, assignments]], dtype=float)
        probability_pass = self.model.predict_proba(self.scaler.transform(features))[0][1]
        ml_prediction = "Pass" if probability_pass >= 0.5 else "Fail"

        if 60 <= attendance < 75:
            suggestions.insert(0, "Eligible with condonation")

        risk = calculate_risk(cgpa, attendance, study_hours, assignments, probability_pass)
        return PredictionResult(
            prediction=ml_prediction,
            risk=risk,
            suggestion=join_suggestions(suggestions),
        )


class StudentDatabase:
    def __init__(self, db_path):
        self.db_path = db_path
        self._initialize()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _initialize(self):
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS students (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        cgpa REAL NOT NULL,
                        attendance REAL NOT NULL,
                        studytime REAL NOT NULL,
                        assignments REAL NOT NULL,
                        prediction TEXT NOT NULL,
                        risk TEXT NOT NULL,
                        suggestion TEXT NOT NULL
                    )
                    """
                )
        except sqlite3.Error as error:
            messagebox.showerror("Database Error", f"Could not initialize database:\n{error}")

    def add_student(self, name, cgpa, attendance, studytime, assignments, result):
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO students
                    (name, cgpa, attendance, studytime, assignments, prediction, risk, suggestion)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        cgpa,
                        attendance,
                        studytime,
                        assignments,
                        result.prediction,
                        result.risk,
                        result.suggestion,
                    ),
                )
        except sqlite3.Error as error:
            messagebox.showerror("Database Error", f"Could not add student:\n{error}")

    def delete_student(self, student_id):
        try:
            with self._connect() as connection:
                connection.execute("DELETE FROM students WHERE id = ?", (student_id,))
        except sqlite3.Error as error:
            messagebox.showerror("Database Error", f"Could not delete student:\n{error}")

    def update_prediction(self, student_id, result):
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE students
                    SET prediction = ?, risk = ?, suggestion = ?
                    WHERE id = ?
                    """,
                    (result.prediction, result.risk, result.suggestion, student_id),
                )
        except sqlite3.Error as error:
            messagebox.showerror("Database Error", f"Could not update prediction:\n{error}")

    def get_students(self):
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    SELECT id, name, cgpa, attendance, studytime, assignments,
                           prediction, risk, suggestion
                    FROM students
                    ORDER BY id DESC
                    """
                )
                return cursor.fetchall()
        except sqlite3.Error as error:
            messagebox.showerror("Database Error", f"Could not fetch students:\n{error}")
            return []


def build_suggestions(cgpa, attendance, study_hours, assignments):
    suggestions = []
    if cgpa < 5:
        suggestions.append("Improve CGPA")
    if attendance < 75:
        suggestions.append("Improve attendance")
    if study_hours < 2:
        suggestions.append("Study more hours")
    if assignments < 5:
        suggestions.append("Complete assignments")
    return suggestions


def join_suggestions(suggestions):
    unique_suggestions = list(dict.fromkeys(suggestions))
    return " | ".join(unique_suggestions) if unique_suggestions else "Keep up the good work"


def calculate_risk(cgpa, attendance, study_hours, assignments, probability_pass):
    risk_score = 0
    if probability_pass < 0.45:
        risk_score += 2
    elif probability_pass < 0.7:
        risk_score += 1

    if cgpa < 5:
        risk_score += 2
    elif cgpa < 6:
        risk_score += 1

    if attendance < 75:
        risk_score += 1
    if study_hours < 2:
        risk_score += 1
    if assignments < 5:
        risk_score += 1

    if risk_score >= 4:
        return "High"
    if risk_score >= 2:
        return "Medium"
    return "Low"


def validate_number(label, value, minimum=None, maximum=None):
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a number.") from exc

    if minimum is not None and number < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{label} must be at most {maximum}.")
    return number


class StudentPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1180x720")
        self.root.minsize(1040, 640)

        self.model = StudentPerformanceModel()
        self.database = StudentDatabase(DB_PATH)
        self.fields = {}
        self.live_prediction_var = tk.StringVar(value="Enter student details for live prediction")

        self._configure_style()
        self._build_layout()
        self._load_students()
        self._update_live_prediction()

    def _configure_style(self):
        self.root.configure(bg="#f4f7fb")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f7fb")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("Title.TLabel", background="#f4f7fb", foreground="#172033", font=("Segoe UI", 20, "bold"))
        style.configure("Subtitle.TLabel", background="#f4f7fb", foreground="#5b6475", font=("Segoe UI", 10))
        style.configure("TLabel", background="#ffffff", foreground="#253044", font=("Segoe UI", 10))
        style.configure("Live.TLabel", background="#eef6ff", foreground="#0f4c81", font=("Segoe UI", 10, "bold"))
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=(12, 8))
        style.configure("Accent.TButton", background="#2563eb", foreground="#ffffff")
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])
        style.configure("Danger.TButton", background="#dc2626", foreground="#ffffff")
        style.map("Danger.TButton", background=[("active", "#b91c1c")])
        style.configure("Treeview", rowheight=32, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_layout(self):
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=22, pady=(18, 10))

        ttk.Label(header, text=APP_TITLE, style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Logistic Regression predictions with attendance, CGPA, and academic rule checks.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(4, 0))

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=22, pady=(0, 20))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_form(body)
        self._build_table(body)

    def _build_form(self, parent):
        form_panel = ttk.Frame(parent, style="Panel.TFrame", padding=18)
        form_panel.grid(row=0, column=0, sticky="nsw", padx=(0, 14))

        ttk.Label(form_panel, text="Student Details", font=("Segoe UI", 14, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 14)
        )

        field_specs = [
            ("name", "Student Name", ""),
            ("cgpa", "CGPA (0-10)", ""),
            ("attendance", "Attendance (%)", ""),
            ("studytime", "Study Hours", ""),
            ("assignments", "Assignments Completed", ""),
        ]

        for row_index, (key, label, default_value) in enumerate(field_specs, start=1):
            ttk.Label(form_panel, text=label).grid(row=row_index, column=0, sticky="w", pady=7)
            variable = tk.StringVar(value=default_value)
            variable.trace_add("write", lambda *_: self._update_live_prediction())
            entry = ttk.Entry(form_panel, textvariable=variable, width=30)
            entry.grid(row=row_index, column=1, sticky="ew", pady=7, padx=(10, 0))
            self.fields[key] = variable

        live_box = ttk.Label(
            form_panel,
            textvariable=self.live_prediction_var,
            style="Live.TLabel",
            wraplength=320,
            padding=12,
        )
        live_box.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(14, 12))

        ttk.Button(form_panel, text="Add Student", style="Accent.TButton", command=self.add_student).grid(
            row=7, column=0, columnspan=2, sticky="ew", pady=5
        )
        ttk.Button(form_panel, text="Delete Student", style="Danger.TButton", command=self.delete_student).grid(
            row=8, column=0, columnspan=2, sticky="ew", pady=5
        )
        ttk.Button(form_panel, text="Predict All Students", command=self.predict_all_students).grid(
            row=9, column=0, columnspan=2, sticky="ew", pady=5
        )
        ttk.Button(form_panel, text="Show Dashboard", command=self.show_dashboard).grid(
            row=10, column=0, columnspan=2, sticky="ew", pady=5
        )

        form_panel.columnconfigure(1, weight=1)

    def _build_table(self, parent):
        table_panel = ttk.Frame(parent, style="Panel.TFrame", padding=12)
        table_panel.grid(row=0, column=1, sticky="nsew")
        table_panel.rowconfigure(0, weight=1)
        table_panel.columnconfigure(0, weight=1)

        columns = (
            "id",
            "name",
            "cgpa",
            "attendance",
            "studytime",
            "assignments",
            "prediction",
            "risk",
            "suggestion",
        )
        self.tree = ttk.Treeview(table_panel, columns=columns, show="headings", selectmode="browse")

        headings = {
            "id": "ID",
            "name": "Name",
            "cgpa": "CGPA",
            "attendance": "Attendance",
            "studytime": "Study Hours",
            "assignments": "Assignments",
            "prediction": "Prediction",
            "risk": "Risk",
            "suggestion": "Suggestion",
        }
        widths = {
            "id": 50,
            "name": 150,
            "cgpa": 70,
            "attendance": 95,
            "studytime": 90,
            "assignments": 95,
            "prediction": 105,
            "risk": 80,
            "suggestion": 260,
        }

        for column in columns:
            self.tree.heading(column, text=headings[column])
            self.tree.column(column, width=widths[column], minwidth=widths[column], anchor="center")

        scrollbar_y = ttk.Scrollbar(table_panel, orient="vertical", command=self.tree.yview)
        scrollbar_x = ttk.Scrollbar(table_panel, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar_y.grid(row=0, column=1, sticky="ns")
        scrollbar_x.grid(row=1, column=0, sticky="ew")

    def _read_form(self):
        name = self.fields["name"].get().strip()
        if not name:
            raise ValueError("Student Name is required.")

        cgpa = validate_number("CGPA", self.fields["cgpa"].get(), 0, 10)
        attendance = validate_number("Attendance", self.fields["attendance"].get(), 0, 100)
        studytime = validate_number("Study Hours", self.fields["studytime"].get(), 0, None)
        assignments = validate_number("Assignments Completed", self.fields["assignments"].get(), 0, None)
        return name, cgpa, attendance, studytime, assignments

    def _read_numeric_form_for_live_prediction(self):
        cgpa = validate_number("CGPA", self.fields["cgpa"].get(), 0, 10)
        attendance = validate_number("Attendance", self.fields["attendance"].get(), 0, 100)
        studytime = validate_number("Study Hours", self.fields["studytime"].get(), 0, None)
        assignments = validate_number("Assignments Completed", self.fields["assignments"].get(), 0, None)
        return cgpa, attendance, studytime, assignments

    def _update_live_prediction(self):
        if not self.fields:
            return

        numeric_values = [
            self.fields["cgpa"].get().strip(),
            self.fields["attendance"].get().strip(),
            self.fields["studytime"].get().strip(),
            self.fields["assignments"].get().strip(),
        ]
        if not all(numeric_values):
            self.live_prediction_var.set("Enter all numeric values for live prediction")
            return

        try:
            cgpa, attendance, studytime, assignments = self._read_numeric_form_for_live_prediction()
            result = self.model.predict(cgpa, attendance, studytime, assignments)
            self.live_prediction_var.set(
                f"Live: {result.prediction} | Risk: {result.risk} | {result.suggestion}"
            )
        except ValueError as error:
            self.live_prediction_var.set(str(error))
        except Exception as error:
            self.live_prediction_var.set(f"Prediction unavailable: {error}")

    def add_student(self):
        try:
            name, cgpa, attendance, studytime, assignments = self._read_form()
            result = self.model.predict(cgpa, attendance, studytime, assignments)
            self.database.add_student(name, cgpa, attendance, studytime, assignments, result)
            self._clear_form()
            self._load_students()
            messagebox.showinfo("Success", "Student added successfully.")
        except ValueError as error:
            messagebox.showwarning("Invalid Input", str(error))
        except Exception as error:
            messagebox.showerror("Error", f"Could not add student:\n{error}")

    def delete_student(self):
        selected_item = self.tree.selection()
        if not selected_item:
            messagebox.showwarning("No Selection", "Please select a student to delete.")
            return

        student_id = self.tree.item(selected_item[0], "values")[0]
        confirm = messagebox.askyesno("Confirm Delete", f"Delete student ID {student_id}?")
        if not confirm:
            return

        self.database.delete_student(student_id)
        self._load_students()

    def predict_all_students(self):
        students = self.database.get_students()
        if not students:
            messagebox.showinfo("No Data", "No students found.")
            return

        for student in students:
            student_id, _, cgpa, attendance, studytime, assignments, *_ = student
            result = self.model.predict(cgpa, attendance, studytime, assignments)
            self.database.update_prediction(student_id, result)

        self._load_students()
        messagebox.showinfo("Predictions Updated", "All student predictions were updated.")

    def show_dashboard(self):
        students = self.database.get_students()
        if not students:
            messagebox.showinfo("No Data", "Add students before opening the dashboard.")
            return

        counts = {"Pass": 0, "Fail": 0, "Not Eligible": 0, "Condonation cases": 0}
        for student in students:
            prediction = student[6]
            suggestion = student[8]
            if prediction in counts:
                counts[prediction] += 1
            if "Eligible with condonation" in suggestion:
                counts["Condonation cases"] += 1

        dashboard = tk.Toplevel(self.root)
        dashboard.title("Performance Dashboard")
        dashboard.geometry("760x540")
        dashboard.configure(bg="#ffffff")

        ttk.Label(
            dashboard,
            text="Academic Performance Dashboard",
            font=("Segoe UI", 16, "bold"),
            background="#ffffff",
        ).pack(anchor="w", padx=18, pady=(16, 4))

        labels = [label for label, count in counts.items() if count > 0]
        values = [counts[label] for label in labels]
        colors_by_label = {
            "Pass": "#16a34a",
            "Fail": "#dc2626",
            "Not Eligible": "#f97316",
            "Condonation cases": "#2563eb",
        }
        chart_colors = [colors_by_label[label] for label in labels]

        figure, axis = plt.subplots(figsize=(7.2, 4.4), dpi=100)
        axis.pie(values, labels=labels, autopct="%1.1f%%", startangle=90, colors=chart_colors)
        axis.set_title("Pass, Fail, Not Eligible, and Condonation Distribution")
        axis.axis("equal")
        figure.tight_layout()

        canvas = FigureCanvasTkAgg(figure, master=dashboard)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)

    def _load_students(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        for student in self.database.get_students():
            formatted_student = (
                student[0],
                student[1],
                f"{student[2]:.2f}",
                f"{student[3]:.1f}",
                f"{student[4]:.1f}",
                f"{student[5]:.0f}",
                student[6],
                student[7],
                student[8],
            )
            self.tree.insert("", "end", values=formatted_student)

    def _clear_form(self):
        for variable in self.fields.values():
            variable.set("")
        self.live_prediction_var.set("Enter student details for live prediction")


def main():
    root = tk.Tk()
    root.app = StudentPredictorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

STUDENT RESULT PREDICTION USING MACHINE LEARNING
================================================

IMPORTANT
---------
This is an academic demonstration project. The ML model is trained on generated
synthetic data so it can run immediately without a private student dataset.
Predictions and model metrics are NOT real-world validated and must not be used
for official grading or high-stakes decisions.

REQUIREMENTS
------------
- Windows 10/11
- Python 3.10 or newer
- Internet connection for the first installation only

HOW TO RUN
----------
1. Extract the ZIP file.
2. Open the extracted Student_Result_Prediction folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:
      py -m venv venv
5. Activate it:
      .\venv\Scripts\activate
6. Install packages:
      python -m pip install -r requirements.txt
7. Start the project:
      python app.py
8. Open this address in Chrome:
      http://127.0.0.1:5000

FEATURES
--------
- Student academic data input
- Random Forest Regression prediction
- Performance category
- Personalised rule-based improvement suggestions
- SQLite prediction history
- Model evaluation metrics (MAE and R-squared)
- Responsive Flask web dashboard

FILES
-----
app.py              Flask application and ML model
templates/          HTML pages
static/style.css    Dashboard styling
requirements.txt    Python dependencies
students.db         Created automatically on first run

DEMO INPUT
----------
Name: Demo Student
Attendance: 85
Assignment: 78
Midterm: 65
Previous performance: 70
Daily study hours: 3

VIVA POINTS
-----------
1. Flask is a lightweight Python web framework.
2. Pandas is commonly used for data manipulation; this compact demo uses NumPy
   to generate training data.
3. Scikit-learn provides machine-learning algorithms and evaluation tools.
4. Random Forest Regressor is an ensemble learning algorithm that combines
   multiple decision trees to predict a numeric value.
5. MAE means Mean Absolute Error; lower is generally better.
6. R-squared indicates how much target variation is explained by the model.
7. SQLite is a lightweight relational database stored in a local file.
8. Synthetic data is artificially generated data, not actual student records.

To use real data, replace the synthetic training section in train_model() with
a properly cleaned, consented, anonymized dataset and evaluate it separately.

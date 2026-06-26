from flask import Flask, render_template, request
import joblib 

app = Flask(__name__)

model = joblib.load('model.pkl')
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    attendance_rate = float(request.form['attendance_rate'])
    study_hours_per_week = float(request.form['study_hours_per_week'])
    previous_score = float(request.form['previous_score'])

    prediction = model.predict([[attendance_rate, study_hours_per_week, previous_score]])
    performance_map = {
        0: "Average",
        1: "Good",
        2: "Excellent",
        3: "Poor"
    }
    result = performance_map[int(prediction[0])]
    if result == "Excellent":
       placement = "Software Developer, Data Analyst, Web Developer"
       chance = "High"
       progress = 90
       recommendation = "Apply for interships, Learn advanced technical skills, Build real world projects"

    elif result == "Good":
        placement = "Junior Developer, QA Tester, Technical Support"
        chance = "Medium-High"
        progress = 75
        recommendation = "Continue current study pattern, Practice aptitude questions, Start building projects"

    elif result == "Average":
        placement = "Internship Recommended, Skill Development Required"
        chance = "Medium"
        progress = 55
        recommendation = "Focus on weak subjects, Maintain regular study schedule, Improve attendance"
    else:
        placement = "Focus on Academics and Skills First"
        chance = "Low"
        progress = 30
        recommendation = "Increase study hours, Improve attendance, Revise subjects daily "
    return render_template(
    "result.html",
    prediction=result,
    placement=placement,
    chance=chance,
    recommendation=recommendation,
    progress=progress
)

if __name__ == '__main__':
    app.run(debug=True)
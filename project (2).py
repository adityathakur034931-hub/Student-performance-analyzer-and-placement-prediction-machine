import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
df = pd.read_excel("student_performance.csv.xlsx")
df.columns = df.columns.str.strip()
print(df.head())
print(df.info())
print(df.describe())
df['parent_education'] = df['parent_education'].fillna(
    df['parent_education'].mode()[0]
)
print(df.isnull().sum())
print(df.duplicated().sum())
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df['gender'] = le.fit_transform(df['gender'])
df['parent_education'] = le.fit_transform(df['parent_education'])
df['internet_access'] = le.fit_transform(df['internet_access'])
df['extracurricular'] = le.fit_transform(df['extracurricular'])
df['passed'] = le.fit_transform(df['passed'])
df['performance'] = le.fit_transform(df['performance'])

plt.figure(figsize=(6,4))
plt.hist(df['study_hours_per_week'], bins=10)
plt.title('study_hours_per_week Distribution')
plt.xlabel('study_hours_per_week')
plt.ylabel('Number of Students')
plt.show()

plt.figure(figsize=(6,4))
plt.scatter(df['attendance_rate'], df['final_score'])
plt.xlabel('attendance_rate')
plt.ylabel('final_score')
plt.title('attendance_rate vs final_score')
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

sns.countplot(x='performance', data=df)
plt.title('performance Categories')
plt.show()

X = df[['attendance_rate','study_hours_per_week','previous_score']]
y = df['performance']
print(X.head())
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print(X_train.shape)
print(X_test.shape)

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy =", accuracy)

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print(cm)

def recommend_student(attendance, study_hours, previous_score):

    recommendations = []

    if attendance < 75:
        recommendations.append("Improve attendance")

    if study_hours < 2:
        recommendations.append("Increase study hours")

    if previous_score < 60:
        recommendations.append("Focus on weak subjects")

    if len(recommendations) == 0:
        recommendations.append("Keep up the good work")

    return recommendations

recommendations = recommend_student(
    attendance=65,
    study_hours=1,
    previous_score=50
)

print(recommendations)

student = df.iloc[0]

recommendations = recommend_student(
    student['attendance_rate'],
    student['study_hours_per_week'],
    student['previous_score']
)

print(recommendations)

predicted = model.predict([X_test.iloc[0]])

print("Predicted Performance:", predicted)

recommendations = recommend_student(
    X_test.iloc[0]['attendance_rate'],
    X_test.iloc[0]['study_hours_per_week'],
    X_test.iloc[0]['previous_score']
)

for rec in recommendations:
    print("-", rec)

    import joblib

    joblib.dump(model,  'model.pkl')
    print("Model saved successfully!")

    


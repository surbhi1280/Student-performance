# ===============================================
#  STUDENT PERFORMANCE PREDICTION - WEB APP
# ===============================================
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ---------- Load the saved model, scaler and column names ----------
model   = joblib.load('student_model.pkl')
scaler  = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

# ---------- Same text -> number mapping used in training ----------
mapping = {
    'Parental_Involvement'      : {'Low': 0, 'Medium': 1, 'High': 2},
    'Access_to_Resources'       : {'Low': 0, 'Medium': 1, 'High': 2},
    'Extracurricular_Activities': {'No': 0, 'Yes': 1},
    'Motivation_Level'          : {'Low': 0, 'Medium': 1, 'High': 2},
    'Internet_Access'           : {'No': 0, 'Yes': 1},
    'Family_Income'             : {'Low': 0, 'Medium': 1, 'High': 2},
    'Teacher_Quality'           : {'Low': 0, 'Medium': 1, 'High': 2},
    'School_Type'               : {'Public': 0, 'Private': 1},
    'Peer_Influence'            : {'Negative': 0, 'Neutral': 1, 'Positive': 2},
    'Learning_Disabilities'     : {'No': 0, 'Yes': 1},
    'Parental_Education_Level'  : {'High School': 0, 'College': 1, 'Postgraduate': 2},
    'Distance_from_Home'        : {'Far': 0, 'Moderate': 1, 'Near': 2},
    'Gender'                    : {'Male': 0, 'Female': 1},
}

# ---------- Page title ----------
st.title("Student Performance Prediction")
st.write("Enter the student's details to predict the exam score.")

# ---------- Input boxes ----------
col1, col2 = st.columns(2)

with col1:
    hours      = st.number_input("Hours Studied (per week)", 1, 44, 20)
    attendance = st.number_input("Attendance (%)", 60, 100, 80)
    sleep      = st.number_input("Sleep Hours", 4, 10, 7)
    previous   = st.number_input("Previous Scores", 50, 100, 75)
    tutoring   = st.number_input("Tutoring Sessions (per month)", 0, 8, 1)
    physical   = st.number_input("Physical Activity (hours per week)", 0, 6, 3)
    parental_inv = st.selectbox("Parental Involvement", ['Low', 'Medium', 'High'], index=1)
    resources    = st.selectbox("Access to Resources", ['Low', 'Medium', 'High'], index=1)
    motivation   = st.selectbox("Motivation Level", ['Low', 'Medium', 'High'], index=1)

with col2:
    extracurricular = st.selectbox("Extracurricular Activities", ['No', 'Yes'], index=1)
    internet        = st.selectbox("Internet Access", ['No', 'Yes'], index=1)
    income          = st.selectbox("Family Income", ['Low', 'Medium', 'High'], index=0)
    teacher         = st.selectbox("Teacher Quality", ['Low', 'Medium', 'High'], index=1)
    school          = st.selectbox("School Type", ['Public', 'Private'])
    peer            = st.selectbox("Peer Influence", ['Negative', 'Neutral', 'Positive'], index=2)
    disability      = st.selectbox("Learning Disabilities", ['No', 'Yes'])
    parent_edu      = st.selectbox("Parental Education Level", ['High School', 'College', 'Postgraduate'], index=1)
    distance        = st.selectbox("Distance from Home", ['Near', 'Moderate', 'Far'])
    gender          = st.selectbox("Gender", ['Male', 'Female'])

# ---------- Predict button ----------
if st.button("Predict Score"):

    # 1. Put the inputs in a dictionary
    student = {
        'Hours_Studied': hours, 'Attendance': attendance,
        'Parental_Involvement': parental_inv, 'Access_to_Resources': resources,
        'Extracurricular_Activities': extracurricular, 'Sleep_Hours': sleep,
        'Previous_Scores': previous, 'Motivation_Level': motivation,
        'Internet_Access': internet, 'Tutoring_Sessions': tutoring,
        'Family_Income': income, 'Teacher_Quality': teacher,
        'School_Type': school, 'Peer_Influence': peer,
        'Physical_Activity': physical, 'Learning_Disabilities': disability,
        'Parental_Education_Level': parent_edu, 'Distance_from_Home': distance,
        'Gender': gender,
    }

    # 2. Make a one-row table and convert text to numbers
    df = pd.DataFrame([student])
    for col in mapping:
        df[col] = df[col].map(mapping[col])

    # 3. Keep the columns in the same order as training
    df = df[columns]

    # 4. Scale, then predict
    df_scaled = scaler.transform(df)
    score = float(np.clip(model.predict(df_scaled)[0], 0, 100))

    # 5. Show the result
    st.success(f"Predicted Exam Score: {score:.1f} / 100")

    if score < 65:
        st.warning("Performance level: LOW")
    elif score < 70:
        st.info("Performance level: MEDIUM")
    else:
        st.success("Performance level: HIGH")

    st.caption("Typical error is about 0.5 marks; 99% of predictions fall within 2 marks.")

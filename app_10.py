# ===============================================
#  STUDENT PERFORMANCE PREDICTION - WEB APP (10 inputs)
#  Run with:  streamlit run app_10.py
# ===============================================
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ---------- Load the saved model, scaler and column names ----------
model   = joblib.load('ten_model.pkl')
scaler  = joblib.load('ten_scaler.pkl')
columns = joblib.load('ten_columns.pkl')

level = {'Low': 0, 'Medium': 1, 'High': 2}
peer  = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
education = {'High School': 0, 'College': 1, 'Postgraduate': 2}

# ---------- Page ----------
st.title("Student Performance Prediction")
st.write("Enter 10 details to predict the exam score.")

# ---------- Input boxes ----------
col1, col2 = st.columns(2)

with col1:
    attendance = st.number_input("Attendance (%)", 60, 100, 80)
    hours      = st.number_input("Hours Studied (per week)", 1, 44, 20)
    previous   = st.number_input("Previous Scores", 50, 100, 75)
    tutoring   = st.number_input("Tutoring Sessions (per month)", 0, 8, 1)
    income     = st.selectbox("Family Income", ['Low', 'Medium', 'High'], index=0)

with col2:
    resources  = st.selectbox("Access to Resources", ['Low', 'Medium', 'High'], index=1)
    parental   = st.selectbox("Parental Involvement", ['Low', 'Medium', 'High'], index=1)
    peer_inf   = st.selectbox("Peer Influence", ['Negative', 'Neutral', 'Positive'], index=2)
    motivation = st.selectbox("Motivation Level", ['Low', 'Medium', 'High'], index=1)
    parent_edu = st.selectbox("Parental Education Level", ['High School', 'College', 'Postgraduate'], index=1)

# ---------- Predict ----------
if st.button("Predict Score"):

    # 1. Put the inputs in a one-row table (text converted to numbers)
    student = pd.DataFrame([{
        'Attendance': attendance,
        'Hours_Studied': hours,
        'Access_to_Resources': level[resources],
        'Previous_Scores': previous,
        'Parental_Involvement': level[parental],
        'Tutoring_Sessions': tutoring,
        'Peer_Influence': peer[peer_inf],
        'Motivation_Level': level[motivation],
        'Parental_Education_Level': education[parent_edu],
        'Family_Income': level[income],
    }])

    # 2. Same column order as training
    student = student[columns]

    # 3. Scale, then predict
    score = float(np.clip(model.predict(scaler.transform(student))[0], 0, 100))

    # 4. Show result
    st.success(f"Predicted Exam Score: {score:.1f} / 100")
    if score < 65:
        st.warning("Performance level: LOW")
    elif score < 70:
        st.info("Performance level: MEDIUM")
    else:
        st.success("Performance level: HIGH")

    st.caption("Typical error is about 0.9 marks; about 97% of predictions fall within 2 marks.")

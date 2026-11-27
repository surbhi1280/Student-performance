# ===============================================
#  STUDENT PERFORMANCE PREDICTION - WEB APP (10 inputs)
#  Run with:  streamlit run app_10.py
# ===============================================
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ---------- Page settings (tab title and icon) ----------
st.set_page_config(page_title="Student Score Predictor", page_icon="🎓", layout="centered")

# ---------- Styling (CSS = colours, fonts, spacing; it does not change the model) ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
footer { visibility: hidden; }

.page-title { font-size: 2.4rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.2rem; }
.page-sub   { color: #9FB0C6; margin-bottom: 1.5rem; }
.section    { font-size: 1.1rem; font-weight: 700; margin-bottom: 0.4rem; }

.stButton > button {
    background: #2EC4B6; color: #0F1B2D; border: 0; border-radius: 10px;
    font-weight: 700; padding: 0.7rem 1rem;
}
.stButton > button:hover { background: #5AD9CD; color: #0F1B2D; }

.result      { background: #17263B; border-radius: 16px; padding: 1.6rem 1.8rem; margin-top: 1.2rem; }
.result-top  { color: #9FB0C6; font-size: 1rem; }
.result-score{ font-size: 4rem; font-weight: 700; line-height: 1.1; }
.result-score span { font-size: 1.4rem; font-weight: 400; color: #9FB0C6; }
.badge       { display: inline-block; color: #0F1B2D; font-weight: 700; border-radius: 999px;
               padding: 0.25rem 0.9rem; margin: 0.4rem 0 1.4rem 0; }

.scale   { position: relative; height: 12px; border-radius: 6px; overflow: visible; display: flex; }
.zone-low  { width: 37.5%; background: #EF6F6C; border-radius: 6px 0 0 6px; }
.zone-mid  { width: 12.5%; background: #F5A623; }
.zone-high { width: 50%;   background: #2EC4B6; border-radius: 0 6px 6px 0; }
.marker  { position: absolute; top: -6px; width: 6px; height: 24px; background: #FFFFFF;
           border-radius: 3px; transform: translateX(-50%); box-shadow: 0 0 0 3px #17263B; }
.ticks   { position: relative; height: 22px; margin-top: 10px; color: #9FB0C6; font-size: 0.85rem; }
.ticks span { position: absolute; transform: translateX(-50%); }
</style>
""", unsafe_allow_html=True)

# ---------- Load the saved model, scaler and column names ----------
model   = joblib.load('ten_model.pkl')
scaler  = joblib.load('ten_scaler.pkl')
columns = joblib.load('ten_columns.pkl')

level = {'Low': 0, 'Medium': 1, 'High': 2}
peer  = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
education = {'High School': 0, 'College': 1, 'Postgraduate': 2}

# ---------- Title ----------
st.markdown('<div class="page-title">Student Score Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Enter a student\'s details to estimate their exam score.</div>',
            unsafe_allow_html=True)

# ---------- Inputs: group 1 ----------
with st.container(border=True):
    st.markdown('<div class="section">Study habits</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        attendance = st.slider("Attendance (%)", 60, 100, 80)
        previous   = st.slider("Previous scores", 50, 100, 75)
    with c2:
        hours    = st.slider("Hours studied (per week)", 1, 44, 20)
        tutoring = st.slider("Tutoring sessions (per month)", 0, 8, 1)

# ---------- Inputs: group 2 ----------
with st.container(border=True):
    st.markdown('<div class="section">Support at home and school</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        resources  = st.selectbox("Access to resources", ['Low', 'Medium', 'High'], index=1)
        parental   = st.selectbox("Parental involvement", ['Low', 'Medium', 'High'], index=1)
        peer_inf   = st.selectbox("Peer influence", ['Negative', 'Neutral', 'Positive'], index=2)
    with c2:
        motivation = st.selectbox("Motivation level", ['Low', 'Medium', 'High'], index=1)
        parent_edu = st.selectbox("Parental education level", ['High School', 'College', 'Postgraduate'], index=1)
        income     = st.selectbox("Family income", ['Low', 'Medium', 'High'], index=0)

# ---------- Predict ----------
if st.button("Predict score", use_container_width=True):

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

    # 4. Decide the performance level and its colour
    if score < 65:
        label, colour = "Low performance", "#EF6F6C"
    elif score < 70:
        label, colour = "Medium performance", "#F5A623"
    else:
        label, colour = "High performance", "#2EC4B6"

    # 5. Position of the white marker on the bar (bar covers scores 50 to 90)
    position = min(max((score - 50) / 40 * 100, 0), 100)

    # 6. Show the result card
    st.markdown(
        '<div class="result">'
        '<div class="result-top">Predicted exam score</div>'
        f'<div class="result-score">{score:.1f}<span> / 100</span></div>'
        f'<div class="badge" style="background:{colour}">{label}</div>'
        '<div class="scale">'
        '<div class="zone-low"></div><div class="zone-mid"></div><div class="zone-high"></div>'
        f'<div class="marker" style="left:{position}%"></div>'
        '</div>'
        '<div class="ticks">'
        '<span style="left:0%">50</span><span style="left:37.5%">65</span>'
        '<span style="left:50%">70</span><span style="left:100%">90</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True)

    # 7. Accuracy note
    with st.expander("How accurate is this?"):
        st.write("On students the model had not seen, 97% of predictions were within "
                 "2 marks of the real score, and the performance level was right 86% "
                 "of the time. Treat it as a guide, not a guarantee.")

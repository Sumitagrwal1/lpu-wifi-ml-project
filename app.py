import streamlit as st
import pandas as pd
import joblib, os

st.set_page_config(page_title="LPU Wi-Fi Satisfaction Predictor", layout="centered")
st.title("LPU Wi-Fi Satisfaction Predictor")
st.markdown("This app predicts Wi-Fi satisfaction based on survey responses using a trained Random Forest model.")

MODEL_DIR = "model_outputs"
MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_lpu_wifi.pkl")
ENC_PATH = os.path.join(MODEL_DIR, "feature_encoders.pkl")
TGT_PATH = os.path.join(MODEL_DIR, "target_encoder.pkl")

@st.cache_resource
def load_artifacts():
    clf = joblib.load(MODEL_PATH)
    encs = joblib.load(ENC_PATH)
    tgt = joblib.load(TGT_PATH)
    return clf, encs, tgt

clf, encs, tgt = load_artifacts()

features = [
'2. your role at lpu',
'3. what is your year of study?',
'4. department / school / office',
'5. do you use lpu wi-fi regularly?',
'6. which wi-fi network do you connect to?',
'7. wifi_speed',
'8. at what time do you experience the worst wi-fi performance?',
'9. how often do you connect to lpu wi-fi?',
'10. what do you use wi-fi for the most?',
'11. how often do you face frequent disconnections?',
'12. location',
'13. during peak hours, how does wi-fi performance feel?',
'14. have you faced wi-fi issues during online exams/assignments?',
'15. which issue bothers you the most?',
'16. if wi-fi is down, what do you usually do?',
'18. if lpu wi-fi were an internet plan, what would you call it?',
'19. do you feel wi-fi facilities are improving over time?',
'20. if given a choice, what improvement should be top priority?'
]

st.subheader("Enter Inputs")
input_data = {}

for col in features:
    if col in encs:
        options = encs[col].classes_.tolist()
        input_data[col] = st.selectbox(col, options)
    else:
        input_data[col] = st.text_input(col)

if st.button("Predict"):
    row = {}
    for c in features:
        val = input_data[c]
        if c in encs:
            try:
                row[c] = int(encs[c].transform([val])[0])
            except:
                row[c] = -1
        else:
            try:
                row[c] = float(val)
            except:
                row[c] = 0.0
    
    X = pd.DataFrame([row], columns=features)
    pred = clf.predict(X)[0]
    label = tgt.inverse_transform([pred])[0]
    
    st.success(f"Predicted Satisfaction: {label}")

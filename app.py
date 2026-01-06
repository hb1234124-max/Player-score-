import streamlit as st
import numpy as np
import joblib

model = joblib.load("player_score_gb_model.pkl")

st.title("🏏 Cricket Player Score Prediction")

balls_faced = st.number_input("Balls Faced", 1, 120, 30)
strike_rate = st.number_input("Strike Rate", 50.0, 200.0, 130.0)
batting_position = st.selectbox("Batting Position", range(1, 12))
match_format = st.selectbox("Match Format", ["ODI", "T20"])
opponent_strength = st.slider("Opponent Strength", 60, 100, 80)

match_format_encoded = 1 if match_format == "T20" else 0

if st.button("Predict"):
    input_data = np.array([[balls_faced, strike_rate, batting_position,
                             match_format_encoded, opponent_strength]])
    prediction = model.predict(input_data)
    st.success(f"Predicted Runs: {int(prediction[0])}")

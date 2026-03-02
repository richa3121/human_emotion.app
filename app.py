import streamlit as st
import joblib
import sounddevice as sd
from scipy.io.wavfile import write
from feature_extraction import extract_features

model = joblib.load("model/emotion_model.pkl")

st.title("Emotion Detection")

if st.button("Record"):

    fs = 44100
    duration = 3

    recording = sd.rec(int(duration*fs),samplerate=fs,channels=1)
    sd.wait()

    write("voice.wav",fs,recording)

    features = extract_features("voice.wav").reshape(1,-1)

    emotion = model.predict(features)[0]

    st.success(f"Emotion: {emotion}")
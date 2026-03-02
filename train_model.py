import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import joblib
from feature_extraction import extract_features

DATASET_PATH = "dataset"

X, y = [], []

emotion_map = {
    "01":"neutral","02":"calm","03":"happy","04":"sad",
    "05":"angry","06":"fearful","07":"disgust","08":"surprised"
}

for root, _, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".wav"):

            emotion_code = file.split("-")[2]
            emotion = emotion_map[emotion_code]

            path = os.path.join(root, file)

            features = extract_features(path)

            X.append(features)
            y.append(emotion)

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

model = SVC(kernel="linear")
model.fit(X_train,y_train)

joblib.dump(model,"model/emotion_model.pkl")
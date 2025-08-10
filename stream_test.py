from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.callbacks import TensorBoard
import cv2
import mediapipe as mp
import numpy as np
import os
import time
from matplotlib import pyplot as plt

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Collecter 30 videos de 30 frames pour chaque action
DATA_PATH = os.path.join("MP_Data")
actions = np.array(['hello', 'thanks', 'iloveyou'])
no_sequences = 30
sequence_length = 30

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.load_weights('action.h5')


def mediapipe_detection(image: np.ndarray, model: mp_holistic.Holistic):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # convertir l'image en RGB
    image.flags.writeable = False  # ne pas permettre la modification de l'image
    results = model.process(image)  # traitement de l'image par le modèle
    image.flags.writeable = True  # permettre la modification de l'image
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # convertir l'image en BGR
    return image, results


def draw__styled_landmarks(image: np.ndarray, results: object):
    """Draws styled landmarks on the image."""
    mp_drawing.draw_landmarks(
        image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(
            color=(80, 110, 10), thickness=1, circle_radius=1
        ),
        connection_drawing_spec=mp_drawing.DrawingSpec(
            color=(80, 256, 121), thickness=1, circle_radius=1
        ),
    )

    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(
            color=(245, 117, 66), thickness=2, circle_radius=4
        ),
        connection_drawing_spec=mp_drawing.DrawingSpec(
            color=(245, 66, 230), thickness=2, circle_radius=2
        ),
    )

    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(
            color=(121, 22, 76), thickness=2, circle_radius=4
        ),
        connection_drawing_spec=mp_drawing.DrawingSpec(
            color=(121, 44, 250), thickness=2, circle_radius=2
        ),
    )
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(
            color=(245, 117, 66), thickness=2, circle_radius=4
        ),
        connection_drawing_spec=mp_drawing.DrawingSpec(
            color=(245, 66, 230), thickness=2, circle_radius=2
        ),
    )


def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in
                     results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 4)
    face = np.array([[res.x, res.y, res.z] for res in
                     results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468 * 3)
    lh = np.array([[res.x, res.y, res.z] for res in
                   results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in
                   results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(
        21 * 3)
    return np.concatenate([pose, face, lh, rh])


cap = cv2.VideoCapture(0)
sequence = []
sentence = []
threshold = 0.4  # seuil de confiance pour la prédiction

with mp_holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
) as holistic:
    while cap.isOpened():
        # Lecture par la caméra
        ret, frame = cap.read()

        # Traitement de l'image par le modèle de détection de mediapipe
        image, results = mediapipe_detection(frame, holistic)
        draw__styled_landmarks(image, results)
        # Logique de prédiction
        keypoints = extract_keypoints(results)
        sequence.insert(0, keypoints)
        sequence = sequence[:30]  # Garder les 30 derniers frames

        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0))[0]
            print(actions[np.argmax(res)])


        # Affichage de la video
        cv2.imshow("OpenCv feed", image)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

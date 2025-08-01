# importation des librairies
import cv2
import mediapipe as mp
import numpy as np
import os
import time
from matplotlib import pyplot as plt

# Utilisations des points cles avec MP holistic
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def mediapipe_detection(image: np.ndarray, model: mp_holistic.Holistic):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # convertir l'image en RGB
    image.flags.writeable = False  # ne pas permettre la modification de l'image
    results = model.process(image)  # traitement de l'image par le modèle
    image.flags.writeable = True  # permettre la modification de l'image
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # convertir l'image en BGR
    return image, results


def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(
        image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS
    )  # Dessiner les connexions du visage

    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS
    )  # Dessiner les connexions de la pose

    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
    )  # Dessiner les connexions des mains gauche
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
    )  # Dessiner les connexions des mains droite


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


cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
) as holistic:
    while cap.isOpened():
        # Lecture par la caméra
        ret, frame = cap.read()

        # Traitement de l'image par le modèle de détection de mediapipe
        image, results = mediapipe_detection(frame, holistic)

        print("results: ", results)
        print("image", image)
        draw__styled_landmarks(image, results)

        # Affichage de la video
        cv2.imshow("OpenCv feed", image)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

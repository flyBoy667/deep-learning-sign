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


def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # convertir l'image en RGB
    image.flags.writeable = False  # ne pas permettre la modification de l'image
    results = model.process(image)  # traitement de l'image par le modèle
    image.flags.writeable = True  # permettre la modification de l'image
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # convertir l'image en BGR
    return image, results


def draw_landmarks(image, results):
    pass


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

        # Affichage de la video
        cv2.imshow("OpenCv feed", frame)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

cap.release()
cap.destroyAllWindows()

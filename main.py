# importation des librairies
import cv2
import mediapipe as mp
import numpy as np
import os
import time
from matplotlib import pyplot as plt


# Utilisations des points cles avec MP holistic


cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    cv2.imshow("OpenCv feed", frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cap.destroyAllWindows()

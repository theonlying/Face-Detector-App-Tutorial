import cv2
from random import randrange

trainedFaceData = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

webcam = cv2.VideoCapture('FdTrial.MTS')

while True:
    successful_read_frame, frame = webcam.read()

    grayScaledImg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_coordinates = trainedFaceData.detectMultiScale(grayScaledImg)

    for (x, y, w, h) in face_coordinates:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (randrange(256), randrange(256), randrange(256)), 2)
    
    cv2.imshow('Pintrest Man', frame)
    key = cv2.waitKey(1)

    if key == 81 or key == 113:
        break
    # webcam.release()

print("Code Complemted: by Theonlying")

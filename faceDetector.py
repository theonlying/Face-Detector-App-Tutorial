import cv2

trainedFaceData = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# img = cv2.imread('face.jpg')
img = cv2.imread('trialFaces.jpg')

grayScaledImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

face_coordinates = trainedFaceData.detectMultiScale(grayScaledImg)

for (x, y, w, h) in face_coordinates:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

cv2.imshow('Pintrest Man', img)
cv2.waitKey()

print("Code Complemted: by Theonlying")

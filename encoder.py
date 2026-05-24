import cv2
import face_recognition
import pickle
import os

path = 'ImagesAttendance'
images = []
studentNames = []
myList = os.listdir(path)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    studentNames.append(os.path.splitext(cl)[0])

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # RGB conversion required
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

print("Encoding Started...")
encodeListKnown = findEncodings(images)
with open("EncodeFile.p", 'wb') as f:
    pickle.dump([encodeListKnown, studentNames], f)
print("Encodings saved to EncodeFile.p")
import cv2
import tkinter as tk
import os

root = tk.Tk()
root.geometry("400x300")
root.config(bg="indigo")
camera = cv2.VideoCapture(0)
haar_file = "haarcascade_frontalface_default.xml"

name = tk.Label(text="Name: ", bg="indigo", fg="white")
name.place()
nameentry = tk.Entry(fg="indigo")
nameentry.place()



# name
# bday
# age
# height


datasets = os.path.join(os.getcwd(), 'datasets')
sub_data = 'rania'
path = os.path.join(datasets, sub_data)

if not os.path.isdir(path):
    os.makedirs(path)

#Loading machine learning pretrained module
face_cascade = cv2.CascadeClassifier(haar_file)

if not camera.isOpened():
    print("Error! Could not open camera!")
    exit()

width = 130
height = 100
count = 1
while count <= 10:
    status,frame = camera.read()
    if not status:
        print("Error! Failed to capture frame!!!")
        break

    # Converting frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,4)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y),(x+w,y+h),(255,0,0),10)
        face = gray[y:y + h, x:x + w]
        face_resize = cv2.resize(face,(width, height))
        cv2.imwrite(f'{path}/{count}.png',face_resize)
        count += 1
        print(f"Image {count-1} saved")

    cv2.imshow("Camera", frame)
    key = cv2.waitKey(10)
    if key == 27:
        break

camera.release()

cv2.destroyAllWindows()
tk.mainloop()
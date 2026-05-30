# -*- coding: utf-8 -*-
"""
Created on Wed Jul  3 10:35:06 2024

@author: gowspyro
"""
import cv2 
import mediapipe as mp
import time 

cap=cv2.VideoCapture(0) #This creates an object and the number in VideoCapture() is the number of camera we are using
mpHands=mp.solutions.hands
hands=mpHands.Hands()  #This only takes RGB img
mpDraw=mp.solutions.drawing_utils
pTime=0
cTime=0

while True:
    success, img= cap.read()
    imgRGB=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    results=hands.process(imgRGB) #This will process the frames 
    #open the object and extract features like multiple hands
    #to check if something is detected or not
    print(results.multi_hand_landmarks) #
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            for id, lm in enumerate(handLms.landmark):
                #lm in landmark we get and id is index number is related to the no. of point 
                print(id,lm) 
                # giving ratio of image we need to get pixel value 
                h,w,c=img.shape
                cx,cy=int(lm.x*w),int(lm.y*h) #posn of centre this is a list of all of them
                if id==4:
                    cv2.circle(img,(cx,cy),15,(255,0,255),cv2.FILLED)


            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS) #This is a single hand 
            #Now we need to extract and use these points and connections
            #Get FPS 
            cTime=time.time()
            fps=1/(cTime-pTime)
            pTime=cTime
            cv2.putText(img,str(int(fps)),(10,70),cv2.FONT_HERSHEY_COMPLEX,3,(255,0,255),3)

    cv2.imshow("Image",img)
    cv2.waitKey(1)
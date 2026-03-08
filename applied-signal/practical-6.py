import cv2 as cv 
import numpy as np
import matplotlib.pyplot as plt

img = cv.cvtColor(cv.imread('./stock/bird-thumbnail.jpg'),cv.COLOR_BGR2GRAY)
plt.figure(figsize=(18,10))
plt.subplot(1,3,1) 
plt.imshow(img, cmap='gray')
plt.title('Original Image') #Linear Noise Smoothing
lsimg = cv.GaussianBlur(img,(21,21),0)
plt.subplot(1,3,2)
plt.imshow(lsimg, cmap='gray')
plt.title('Linear Smooting') #Nonlinear Noise Smoothing lsimg = 
cv.medianBlur(img,21)
plt.subplot(1,3,3)
plt.imshow(lsimg, cmap='gray')
plt.title('Non-linear Smoothing')
plt.show()

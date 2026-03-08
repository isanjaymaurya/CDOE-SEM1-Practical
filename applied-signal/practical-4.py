import numpy as np
from skimage import exposure
from skimage.color import rgb2gray
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open('./stock/bird-thumbnail.jpg')
plt.figure(figsize=(14,20))
plt.subplot(3,3,1)
plt.imshow(img,)
plt.title('Original Image')
plt.gray()
#Log Transform
plt.subplot(3,3,2)
im = img.point(lambda i: 255*np.log(1+i/255))
plt.imshow(im)
plt.title('Log Transformed')

#Power Law Transform
gamma=0.5
plt.subplot(3,3,3)
im = img.point(lambda i: 255*(i/255)**gamma)
plt.imshow(im)
plt.title('Power Transformed')
 
#Contrast Adjustments
def contrast(c):
    return 0 if c < 70 else (255 if c > 150 else (255*c - 19950)/50)
        
plt.subplot(3,3,4)              
im = img.point(contrast)
plt.imshow(im)
plt.title('Contrast stretching Transformed')

#Histogram Equalization
img_eq = exposure.equalize_hist(rgb2gray(img))
img_aeq = exposure.equalize_adapthist(rgb2gray(img),clip_limit=0.03)
plt.subplot(3,3,5)
im = img.point(lambda i: 255*np.log(1+i/255))
plt.imshow(img_eq)
plt.title('Histogram Equalized Transformed')

#Thresholding and Halftoning Operations
plt.subplot(3,3,6)
im = img.convert('L').point(lambda i: i > 90)
plt.imshow(im, cmap='pink')
plt.title('Thresholded')
plt.subplot(3,3,7)
im = img.convert('L')
im = Image.fromarray(np.clip(im+np.random.randint(- 128,128,(im.height,im.width)),0,255).astype(np.uint8)).point(lambda i : i > 200)
plt.imshow(im,cmap='pink')
plt.title('Haltoned')
plt.subplots_adjust(hspace=0.4)
plt.show()

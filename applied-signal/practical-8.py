import numpy as np 
import skimage as ski
import matplotlib.pyplot as plt

def plot_image(image, title):
    plt.imshow(image)
    plt.title(title)
    plt.axis('off')

im = ski.color.rgb2gray(ski.io.imread('./stock/bird-thumbnail.jpg'))
plt.gray()
plt.figure(figsize=(11,9))
plt.subplot(2,3,1)
plot_image(im,'Original Image') #Sobel
plt.subplot(2,3,2)
plot_image(ski.filters.sobel(im),'Sobel Operated') #Roberts
plt.subplot(2,3,3)
plot_image(ski.filters.sobel(im),'Roberts Operated') #Scharr
plt.subplot(2,3,4)
plot_image(ski.filters.sobel(im),'Scharr Operated') #Prewitt
plt.subplot(2,3,5)
plot_image(ski.filters.sobel(im),'Prewitt Operated') #Laplace
plt.subplot(2,3,6)
plot_image(np.clip(ski.filters.laplace(im),0,1),'laplace Operated')
plt.show()

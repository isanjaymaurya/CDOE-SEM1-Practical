import numpy as np 
import skimage as ski
import matplotlib.pyplot as plt 

def plot_image(image,title):
    plt.imshow(image) 
    plt.title(title)
    plt.axis('off')


im = ski.color.rgb2gray(ski.io.imread('./stock/bird-thumbnail.jpg'))
plt.gray()
plt.figure(figsize=(15,9))

plt.subplot(1,4,1) 
plot_image(im,'Original Image')

plt.subplot(1,4,2)
gausmoothim = ski.filters.gaussian(im,5) 
plot_image(gausmoothim,'Smoothing')

plt.subplot(1,4,3)
lapsharpim = np.clip(im+ski.filters.laplace(im),0,1)
plot_image(lapsharpim,'Sharpening')

plt.subplot(1,4,4)
usmaskim = np.clip(im + np.clip((im-gausmoothim),0,1)*5,0,1)
plot_image(usmaskim,'Unsharp Masking')

plt.tight_layout()
plt.show()

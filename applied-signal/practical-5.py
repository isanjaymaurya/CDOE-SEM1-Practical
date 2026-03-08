import numpy as np
import skimage as ski
import matplotlib.pyplot as plt
import scipy as sp

def plot_image(image, title):
    plt.imshow(image)
    plt.title(title, size=20)
    plt.axis('off')

plt.figure(figsize=(15,10))
plt.gray()

# Original Image
plt.subplot(2,3,1)
image = ski.color.rgb2gray(ski.io.imread('./stock/bird-thumbnail.jpg'))
plot_image(image,'Original Image')

# X-dimension gradient
plt.subplot(2,3,2)
ker_x = [[-1, 1]]
derive_x = sp.signal.convolve2d(image, ker_x, mode='same')
plot_image(derive_x,'grad_x')

# Y-dimension gradient
plt.subplot(2,3,3)
ker_y = [[-1],[1]]
derive_y = sp.signal.convolve2d(image, ker_y, mode='same')
plot_image(derive_y,'grad_y')

# Gradient Magnitude
plt.subplot(2,3,4)
im_mag = np.sqrt(derive_x**2 + derive_y**2)
plot_image(im_mag,'|grad|')

# Gradient Direction
plt.subplot(2,3,5)
im_dir = np.arctan2(derive_y, derive_x)
plot_image(im_dir,r'$\theta$')

# Laplacian
plt.subplot(2,3,6)
ker_laplace = [[0,-1,0],[-1,4,-1],[0,-1,0]]
lapim = np.clip(sp.signal.convolve2d(image, ker_laplace, mode='same'),0,1)
plot_image(lapim,'Laplacian')
plt.show()

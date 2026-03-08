import numpy as np
import skimage as ski
import matplotlib.pyplot as plt

def plot_image(image, title=""):
    plt.title(title)
    plt.imshow(image)
    plt.axis('off')

# Read and convert image to grayscale
img = ski.color.rgb2gray(ski.io.imread('./stock/bird-thumbnail.jpg'))

# Convert to binary image
imbin = img.copy()
imbin[imbin <= 0.4] = 0
imbin[imbin > 0.4] = 1

plt.gray()
plt.figure(figsize=(10,16))

# Original Image
plt.subplot(4,3,1)
plot_image(imbin, 'Original Image')

# Erosion
plt.subplot(4,3,2)
eroded = ski.morphology.binary_erosion(imbin, ski.morphology.disk(5))
plot_image(eroded, "Eroded with disk size 5")

# Dilation
plt.subplot(4,3,3)
dilated = ski.morphology.binary_dilation(imbin, ski.morphology.disk(5))
plot_image(dilated, "Dilated with disk size 5")

# Convex Hull
plt.subplot(4,3,4)
chull = ski.morphology.convex_hull_image(imbin)
plot_image(chull, "Convex Hull")

# Closing
plt.subplot(4,3,5)
closed = ski.morphology.binary_closing(imbin, ski.morphology.disk(5))
plot_image(closed, "Closing with disk size 5")

# Opening
plt.subplot(4,3,6)
opened = ski.morphology.binary_opening(imbin, ski.morphology.disk(5))
plot_image(opened, "Opening with disk size 5")

# Skeletonizing
plt.subplot(4,3,7)
skeleton = ski.morphology.skeletonize(imbin)
plot_image(skeleton, "Skeletonized")

# White TopHat
plt.subplot(4,3,8)
wth = ski.morphology.white_tophat(imbin, ski.morphology.disk(5))
plot_image(wth, "White TopHat")

# Black TopHat
plt.subplot(4,3,9)
bth = ski.morphology.black_tophat(imbin, ski.morphology.disk(5))
plot_image(bth, "Black TopHat")

# Removing Small Objects
plt.subplot(4,3,10)
rso = ski.morphology.remove_small_objects(imbin.astype(bool), 500)
plot_image(rso, "Small objects removed")

# Extract Boundary
plt.subplot(4,3,11)
be = imbin - ski.morphology.erosion(imbin)
plot_image(be, "Boundary Extracted")

# Beucher Gradient
plt.subplot(4,3,12)
mg = ski.morphology.dilation(img, ski.morphology.rectangle(3,3)) - \
     ski.morphology.erosion(img, ski.morphology.rectangle(3,3))
plot_image(mg, "Beucher Gradient")
plt.show()

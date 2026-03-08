import numpy as np
import skimage as ski
import matplotlib.pyplot as plt

def plot_image(image, title=""):
    plt.title(title)
    plt.imshow(image)
    plt.axis('off')

# Read image
img = ski.io.imread('./stock/bird-thumbnail.jpg')

# Convert to grayscale
imgray = ski.color.rgb2gray(img)

plt.figure(figsize=(10,12))
plt.gray()

# Original Image
plt.subplot(2,3,1)
plot_image(img,'Original Image')

# Harris Corner Detector
plt.subplot(2,3,2)
coordinates = ski.feature.corner_harris(imgray, k=0.001)
hcdim = img.copy()
hcdim[coordinates > 0.01 * coordinates.max()] = [255,0,0]
plot_image(hcdim,'Harris-Corner')

# Histogram of Oriented Gradients
plt.subplot(2,3,3)
fd, hog_image = ski.feature.hog(
    imgray,
    orientations=8,
    pixels_per_cell=(16,16),
    cells_per_block=(1,1),
    visualize=True
)

hog_image = ski.exposure.rescale_intensity(hog_image, in_range=(0,20))
plot_image(hog_image,"HoG")

# LoG Blob Detector
log_blobs = ski.feature.blob_log(imgray, max_sigma=30, num_sigma=10, threshold=0.1)
log_blobs[:,2] = np.sqrt(2) * log_blobs[:,2]

plt.subplot(2,3,4)
plot_image(img, 'LoG')

for blob in log_blobs:
    y, x, rad = blob
    col = plt.Circle((x,y), rad, color='red', linewidth=2, fill=False)
    plt.gca().add_patch(col)

# DoG Blob Detector
dog_blobs = ski.feature.blob_dog(imgray, max_sigma=30, threshold=0.1)
dog_blobs[:,2] = np.sqrt(2) * dog_blobs[:,2]

plt.subplot(2,3,5)
plot_image(img, 'DoG')

for blob in dog_blobs:
    y, x, rad = blob
    col = plt.Circle((x,y), rad, color='blue', linewidth=2, fill=False)
    plt.gca().add_patch(col)

# DoH Blob Detector
doh_blobs = ski.feature.blob_doh(imgray, max_sigma=30, num_sigma=10, threshold=0.005)
doh_blobs[:,2] = np.sqrt(2) * doh_blobs[:,2]

plt.subplot(2,3,6)
plot_image(img, 'DoH')

for blob in doh_blobs:
    y, x, rad = blob
    col = plt.Circle((x,y), rad, color='green', linewidth=2, fill=False)
    plt.gca().add_patch(col)

plt.show()


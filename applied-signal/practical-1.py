from PIL import Image
from skimage.io import imread, imshow, show
import numpy as np
import matplotlib.pylab as pylab
import numpy.fft as fp
from skimage.color import rgb2gray

im = Image.open('./stock/bird-thumbnail.jpg')
im1 = im.resize((im.width*5,im.height*5),Image.NEAREST)
im2 = im.resize((im.width//15,im.height//15),Image.LANCZOS)
freq = fp.fft2(rgb2gray(im))
pylab.subplot(2,2,1)
pylab.imshow(im)
pylab.title('Original Image',size=16)
pylab.subplot(2,2,2)

pylab.imshow(20*np.log10(0.01+np.abs(fp.fftshift(freq))))
pylab.title('DFT Spectrum',size=16)
pylab.subplot(2,2,3)
pylab.imshow(im1)
pylab.title('Upscaled Image',size=16)
pylab.subplot(2,2,4)
pylab.imshow(im2)
pylab.title('Downscaled Image',size=16)
pylab.subplots_adjust(hspace=0.4)
pylab.show()

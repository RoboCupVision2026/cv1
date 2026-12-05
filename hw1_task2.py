import numpy
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot

def gaussian_kernel(size = 3 , sigma = 1.0):
    ax = numpy.linspace(-(size // 2) , size // 2 , size)
    xx , yy = numpy.meshgrid(ax , ax)
    kernel = numpy.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()

params = [(5,0.8),(5,1.0),(5,2.0)]
rows = []
for size , sigma in params:
    my_kernel = gaussian_kernel(size , sigma)
    cv_gaussian_kernel = cv2.getGaussianKernel(size , sigma)
    cv_kernal = cv_gaussian_kernel @ cv_gaussian_kernel.T
    rows.append(numpy.concatenate([my_kernel , cv_kernal],axis = 1))

canvas = numpy.concatenate(rows , axis = 0)
matplotlib.pyplot.imshow(canvas , cmap='gray')

matplotlib.pyplot.savefig('task2.png')
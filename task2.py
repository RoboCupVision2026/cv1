import numpy as np
def Gaussion(x,y,sig):
    g = np.exp(-(x**2+y**2)/(2*sig**2))/(2*np.pi*sig**2)
    g = g/g.sum()
    return g
(x_1,y_1) = np.mgrid[-1:2,-1:2]
result1 = Gaussion(x_1,y_1,0.5)
(x_2,y_2) = np.mgrid[-2:3,-2:3]
result2 = Gaussion(x_2,y_2,1.0)
(x_3,y_3) = np.mgrid[-4:5,-4:5]
result3 = Gaussion(x_3,y_3,2.0)
print(result1)
print(result2)
print(result3)

import cv2
stander1 = cv2.getGaussianKernel(3,0.5)
stander2 = cv2.getGaussianKernel(5,1.0)
stander3 = cv2.getGaussianKernel(9,2.0)
stander1 = np.outer(stander1,stander1)
stander2 = np.outer(stander2,stander2)
stander3 = np.outer(stander3,stander3)
error1 = (np.abs(stander1-result1)/stander1).max()
error2 = (np.abs(stander2-result2)/stander2).max()
error3 = (np.abs(stander3-result3)/stander3).max()
print(error1)
print(error2)
print(error3)

import matplotlib.pyplot as plt
fig = plt.figure()
area_1 = fig.add_subplot(131,projection="3d")
area_2 = fig.add_subplot(132,projection="3d")
area_3 = fig.add_subplot(133,projection="3d")
area_1.plot_surface(x_1,y_1,result1)
area_2.plot_surface(x_2,y_2,result2)
area_3.plot_surface(x_3,y_3,result3)
area_1.set_title("size=3, sigma=0.5")
area_2.set_title("size=5, sigma=1.0")
area_3.set_title("size=9, sigma=2.0")
plt.show()

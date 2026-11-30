import numpy as np
(x,y) = np.mgrid[-2:3,-2:3]
print(x,y)
def Gaussion(x,y,sig):
    g = np.exp(-(x**2+y**2)/(2*sig**2))/(2*np.pi*sig**2)
    g = g/g.sum()
    return g
result1 = Gaussion(x,y,0.5)
result2 = Gaussion(x,y,1.0)
print(result1)
print(result2)

import cv2
stander1 = cv2.getGaussianKernel(5,0.5)
stander2 = cv2.getGaussianKernel(5,1.0)
stander1 = np.outer(stander1,stander1)
stander2 = np.outer(stander2,stander2)
error1 = (np.abs(stander1-result1)/stander1).max()
error2 = (np.abs(stander2-result2)/stander2).max()
print(error1)
print(error2)

import matplotlib.pyplot as plt
fig = plt.figure()
area_1 = fig.add_subplot(131,projection="3d")
area_2 = fig.add_subplot(132,projection="3d")
area_3 = fig.add_subplot(133,projection="3d")
(x,y) = np.mgrid[-1:1:31j,-1:1:31j]
result3 = Gaussion(x,y,0.5)
area_1.plot_surface(x,y,result3)
(x,y) = np.mgrid[-2:2:51j,-2:2:51j]
result4 = Gaussion(x,y,1.0)
area_2.plot_surface(x,y,result4)
(x,y) = np.mgrid[-4:4:91j,-4:4:91j]
result5 = Gaussion(x,y,2.0)
area_3.plot_surface(x,y,result5)
area_1.set_title("size=3, sigma=0.5")
area_2.set_title("size=5, sigma=1.0")
area_3.set_title("size=9, sigma=2.0")
plt.show()
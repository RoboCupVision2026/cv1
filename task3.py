import numpy as np
def Gaussion(x,y,sig):
    g = np.exp(-(x**2+y**2)/(2*sig**2))/(2*np.pi*sig**2)
    g = g/g.sum()
    return g

def mk_mgrid(size):
    h = (size-1)//2
    x,y = np.mgrid[-h:h+1,-h:h+1]
    return x,y

x_1,y_1 = mk_mgrid(3)
kernel1 = Gaussion(x_1,y_1,0.5)
x_2,y_2 = mk_mgrid(5)
kernel2 = Gaussion(x_2,y_2,1.0)
x_3,y_3 = mk_mgrid(9)
kernel3 = Gaussion(x_3,y_3,2.0)

import cv2
gray = cv2.imread("gray_small.png",0)
P,Q = gray.shape

def filtering(kernel):
    k = kernel.shape[0]
    gray_new = np.zeros((P-k+1,Q-k+1))
    for i in range(P-k+1):
        for j in range(Q-k+1):
            org = gray[i:i+k,j:j+k]
            new = np.sum(kernel*org)
            gray_new[i,j] = new
    gray_new = gray_new.astype(np.uint8)
    return gray_new

gray_1 = filtering(kernel1)
gray_2 = filtering(kernel2)
gray_3 = filtering(kernel3)

import matplotlib.pyplot as plt
plt.subplot(141); plt.imshow(gray,cmap="gray",vmin=0,vmax=255);plt.title("origin")
plt.subplot(142); plt.imshow(gray_1,cmap="gray",vmin=0,vmax=255);plt.title("3x3 sigma=0.5")
plt.subplot(143); plt.imshow(gray_2,cmap="gray",vmin=0,vmax=255);plt.title("5x5 sigma=1.0")
plt.subplot(144); plt.imshow(gray_3,cmap="gray",vmin=0,vmax=255);plt.title("9x9 sigma=2.0")
plt.axis("off")
plt.show()
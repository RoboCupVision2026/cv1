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

def filtering_zero(kernel):
    k = kernel.shape[0]
    p = (k-1)//2
    gray_zero = np.zeros((P+k-1,Q+k-1))
    gray_zero[p:P+p,p:Q+p] = gray
    gray_new = np.zeros((P,Q))
    for i in range(P):
        for j in range(Q):
            org = gray_zero[i:i+k,j:j+k]
            new = np.sum(kernel*org)
            gray_new[i,j] = new
    gray_new = gray_new.astype(np.uint8)
    return gray_new

def filtering_reflect(kernel):
    k = kernel.shape[0]
    p = (k-1)//2
    gray_reflect = np.zeros((P+k-1,Q+k-1))
    gray_reflect[p:P+p,p:Q+p] = gray

    gray_reflect[0:p,p:p+Q] = gray[p-1::-1,:]
    gray_reflect[2*p+P-1:P+p-1:-1,p:p+Q] = gray[P-p:P,:]
    gray_reflect[p:p+P,0:p] = gray[:,p-1::-1]
    gray_reflect[p:p+P,Q+2*p-1:Q+p-1:-1] = gray[:,Q-p:Q]
    gray_reflect[0:p,0:p] = gray[p-1::-1,p-1::-1]
    gray_reflect[0:p,Q+2*p-1:Q+p-1:-1] = gray[p-1::-1,Q-p:Q]
    gray_reflect[P+2*p-1:P+p-1:-1,0:p] = gray[P-p:P,p-1::-1]
    gray_reflect[P+2*p-1:P+p-1:-1,Q+2*p-1:Q+p-1:-1] = gray[P-p:P,Q-p:Q]

    gray_new = np.zeros((P,Q))
    for i in range(P):
        for j in range(Q):
            org = gray_reflect[i:i+k,j:j+k]
            new = np.sum(kernel*org)
            gray_new[i,j] = new
    gray_new = gray_new.astype(np.uint8)
    return gray_new

gray_zero = filtering_zero(kernel1)
gray_reflect = filtering_reflect(kernel1)

import matplotlib.pyplot as plt
plt.subplot(131);plt.imshow(gray,cmap="gray",vmin=0,vmax=255);plt.title("origin")
plt.subplot(132);plt.imshow(gray_zero,cmap="gray",vmin=0,vmax=255);plt.title("zero padding")
plt.subplot(133);plt.imshow(gray_reflect,cmap="gray",vmin=0,vmax=255);plt.title("reflect padding")
plt.show()



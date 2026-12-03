import numpy as np
import matplotlib.pyplot as plt
import cv2

def gaussian_kernel(ksize,sigma):
    assert ksize %2==1

    ax=np.arange(ksize)-(ksize-1)/2.0
    xx,yy=np.meshgrid(ax,ax)

    kernel=np.exp(-(xx**2+yy**2)/(2.0*sigma**2))
    kernel /= (2.0*np.pi*sigma**2)

    kernel /= kernel.sum()
    return kernel
#读照片
img=cv2.imread('row_picture.jpg',cv2.IMREAD_GRAYSCALE)

#手动滤波实现
def my_filter2d(img,kernel):
    h,w=img.shape
    k=kernel.shape[0]
    pad=(k-1)//2

    padded=np.zeros((h+2*pad,w+2*pad))
    padded[pad:pad+h,pad:pad+w]=img.astype(float)

    out=np.zeros((h,w))
    for i in range(h):
        for j in range(w): 
            region=padded[i:i+k,j:j+k]
            out[i,j]=np.sum(region*kernel)
    return np.clip(out,0,255).astype(np.uint8)

#三组数据跑一遍
kernel1=gaussian_kernel(5,1.0)
kernel2=gaussian_kernel(21,6.0)
kernel3=gaussian_kernel(51,9.0)

blur1=my_filter2d(img,kernel1)
blur2=my_filter2d(img,kernel2)
blur3=my_filter2d(img,kernel3)

fig,axes=plt.subplots(2,2,figsize=(16,10))
axes[0,0].imshow(img,cmap='gray',vmin=0,vmax=255)
axes[0,0].set_title('row picture')
axes[0,0].axis('off')

axes[0,1].imshow(blur1,cmap='gray',vmin=0,vmax=255)
axes[0,1].set_title('blur1')
axes[0,1].axis('off')

axes[1,0].imshow(blur2,cmap='gray',vmin=0,vmax=255)
axes[1,0].set_title('blur2')
axes[1,0].axis('off')

axes[1,1].imshow(blur3,cmap='gray',vmin=0,vmax=255)
axes[1,1].set_title('blur3')
axes[1,1].axis('off')








plt.tight_layout()
plt.savefig('task3_blur_compare.png', dpi=150)
plt.show()

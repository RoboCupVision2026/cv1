import numpy as np
import matplotlib.pyplot as plt
import cv2
PAD=50
#读图
img=cv2.imread('row_picture2.jpg',cv2.IMREAD_GRAYSCALE)
#生图
def copy_edge_padding(img,pad):
    h,w=img.shape
    out=np.zeros((h+2*pad,w+2*pad),dtype=img.dtype)
    out[pad:pad+h,pad:pad+w]=img

    out[:pad,pad:pad+w]=img[0,:]
    out[pad+h:,pad:pad+w]=img[-1,:]
    out[pad:pad+h,:pad]=img[:,0:1]
    out[pad:pad+h,pad+w:]=img[:,-1:]

    out[:pad,:pad]=img[0,0]
    out[:pad,pad+w:]=img[0,-1]
    out[pad+h:,:pad]=img[-1,0]
    out[pad+h:,pad+w:]=img[-1,-1]

    return out

#生图
pad_copy=copy_edge_padding(img,PAD)
fig,axes=plt.subplots(1,2,figsize=(14,6))
axes[0].imshow(img,cmap='gray',vmin=0,vmax=255)
axes[0].set_title('row picture')
axes[0].axis('off')

axes[1].imshow(pad_copy,cmap='gray',vmin=0,vmax=255)
axes[1].set_title('copy edge padding')
axes[1].axis('off')

plt.tight_layout
plt.savefig('task4_coptedge')
plt.show()

from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
def zero(img,r):
    h,w=img.shape[:2]
    out=np.zeros((h+2*r,w+2*r,3),dtype=img.dtype)
    out[r:r+h,r:r+w]=img
    return out
def edge(img,r):
    h,w=img.shape[:2]
    out=zero(img,r)
    out[:r,r:r+w]=img[0]
    out[r+h:,r:r+w]=img[-1]
    out[:,:r]=out[:,r:r+1]
    out[:,r+w:]=out[:,r+w-1:r+w]
    return out
p=Path(__file__).parent
img=plt.imread(p/'input.jpg')
img=cv2.resize(img,(432,600),interpolation=cv2.INTER_AREA)
r=40
pics=[img,zero(img,r),edge(img,r)]
names=['Original','Zero padding','Edge padding']
fig,ax=plt.subplots(1,3,figsize=(10,6))
for i,a in enumerate(pics):
    ax[i].imshow(a)
    ax[i].set_title(names[i])
    ax[i].axis('off')
plt.tight_layout()
plt.savefig(p/'padding对比.png',dpi=150)
plt.close()

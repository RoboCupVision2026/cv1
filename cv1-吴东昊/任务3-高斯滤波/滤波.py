import math
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
def gauss(n,s):
    k=np.zeros((n,n))
    r=n//2
    for i in range(n):
        for j in range(n):
            k[i,j]=math.exp(-((i-r)**2+(j-r)**2)/(2*s*s))
    return k/k.sum()
def conv(img,k):
    h,w=img.shape[:2]
    r=len(k)//2
    a=np.zeros((h+2*r,w+2*r,3))
    a[r:r+h,r:r+w]=img
    a[:r,r:r+w]=img[0]
    a[r+h:,r:r+w]=img[-1]
    a[:,:r]=a[:,r:r+1]
    a[:,r+w:]=a[:,r+w-1:r+w]
    out=np.zeros((h,w,3))
    for i in range(len(k)):
        for j in range(len(k)):
            out+=k[i,j]*a[i:i+h,j:j+w]
    return np.rint(out).clip(0,255).astype(np.uint8)
p=Path(__file__).parent
img=plt.imread(p/'input.jpg')
img=cv2.resize(img,(432,600),interpolation=cv2.INTER_AREA)
case=[(5,1),(5,3),(15,3)]
pics=[img]
names=['Original']
for n,s in case:
    pics.append(conv(img,gauss(n,s)))
    names.append(f'{n}x{n}, sigma={s}')
fig,ax=plt.subplots(2,4,figsize=(12,9))
for i,a in enumerate(pics):
    ax[0,i].imshow(a)
    ax[0,i].set_title(names[i])
    ax[1,i].imshow(a[150:280,140:290])
    ax[1,i].set_title('Crop')
for a in ax.flat:
    a.axis('off')
plt.tight_layout()
plt.savefig(p/'滤波对比.png',dpi=150)
plt.close()

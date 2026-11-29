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
p=Path(__file__).parent
case=[(3,0.8),(7,1.5),(15,3)]
fig,ax=plt.subplots(3,2,figsize=(8,10))
for i,(n,s) in enumerate(case):
    k=gauss(n,s)
    g=cv2.getGaussianKernel(n,s)
    ref=g@g.T
    print(n,s,'%.2e'%np.abs(k-ref).max())
    for j,a in enumerate([k,ref]):
        im=ax[i,j].imshow(a,cmap='viridis',vmin=0,vmax=k.max())
        name='Manual' if j==0 else 'OpenCV'
        ax[i,j].set_title(f'{name} {n}x{n}, sigma={s}')
        ax[i,j].axis('off')
        fig.colorbar(im,ax=ax[i,j],fraction=0.046)
plt.tight_layout()
plt.savefig(p/'核对比.png',dpi=150)
plt.close()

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

k=gaussian_kernel(5,1.0)
print(k)
print(f"把所有数加起来为{k.sum()}")


#cv2(冲击核)
impulse=np.zeros((21,21))
impulse[10,10]=1.0
out=cv2.GaussianBlur(impulse,(5,5),1.0)
cv_k=out[8:13,8:13]

mine=gaussian_kernel(5,1.0)
diff=np.abs(mine-cv_k).max()
print(f"手写核与冲击核：最大值={diff:.2e}")

#matplotlib做对比
fig,axes=plt.subplots(1,3,figsize=(13,12))
fig.suptitle('两种方式对比',fontsize=14)

im0=axes[0].imshow(mine,cmap='jet')
axes[0].set_title("手写核")
axes[0].axis('off')
fig.colorbar(im0,ax=axes[0],fraction=0.046)

im1=axes[1].imshow(cv_k,cmap='jet')
axes[1].set_title("cv冲击核")
axes[1].axis('off')
fig.colorbar(im0,ax=axes[1],fraction=0.046)

im2=axes[2].imshow(mine,cmap='jet')
axes[2].set_title("手写核")
axes[2].axis('off')
fig.colorbar(im2,ax=axes[2],fraction=0.046)

plt.tight_layout
plt.savefig('task2_result.png',dpi=150)
plt.show()



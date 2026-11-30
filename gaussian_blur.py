import numpy as np
import cv2
import matplotlib.pyplot as plt

def get_gaussian_kernel(ksize,sigma):
    center=ksize//2
    x=np.arange(-center,center+1)
    y=np.arange(-center,center+1)
    X,Y=np.meshgrid(x,y)
    
    kernel=np.exp(-(X**2+Y**2)/(2*sigma**2))
    return kernel/np.sum(kernel)

def replicate_padding(img,pad):
    h,w=img.shape[:2]
    
    if img.ndim==2:
        pad_img=np.zeros((h+2*pad,w+2*pad),dtype=img.dtype)
    else:
        c=img.shape[2]
        pad_img=np.zeros((h+2*pad,w+2*pad,c),dtype=img.dtype)
        
    for y in range(h+2*pad):
        for x in range(w+2*pad):
            src_y=min(max(y-pad,0),h-1)
            src_x=min(max(x-pad,0),w-1)
            pad_img[y,x]=img[src_y,src_x]
    return pad_img

def manual_convolution(img,kernel):
    h,w=img.shape[:2]
    ksize=kernel.shape[0]
    pad=ksize//2
    pad_img=replicate_padding(img,pad).astype(np.float64)  
    if img.ndim==2:
        out=np.zeros((h,w),dtype=np.float64)
    else:
        out=np.zeros((h,w,img.shape[2]),dtype=np.float64)     
    #卷积
    for y in range(h):
        for x in range(w):
            region=pad_img[y:y+ksize,x:x+ksize]
            
            if img.ndim==2:
                out[y,x]=np.sum(region*kernel)
            else:
                out[y,x]=np.sum(region*kernel[:,:,np.newaxis],axis=(0,1))               
    return np.clip(out,0,255).astype(np.uint8)

#读图
img=cv2.imread("test.jpg")
if img is None:
    raise FileNotFoundError("找不到test.jpg")

img=img[:,:,::-1]

#参数
params=[(7,3.0),(11,5.0),(15,8.0)]

#绘图
fig,ax=plt.subplots(1,4,figsize=(18,5))

ax[0].imshow(img)
ax[0].set_title("Original Image")
ax[0].axis("off")

for i,(ksize, sigma) in enumerate(params):
    #生成核and卷积
    kernel=get_gaussian_kernel(ksize,sigma)
    res=manual_convolution(img,kernel)
    
    ax[i+1].imshow(res)
    ax[i+1].set_title(f"ksize={ksize},sigma={sigma}")
    ax[i+1].axis("off")
    
    plt.imsave(f"blur_{ksize}_{sigma}.png",res)

plt.tight_layout()
plt.savefig("gaussian_blur_comparison.png",dpi=200)
plt.show()
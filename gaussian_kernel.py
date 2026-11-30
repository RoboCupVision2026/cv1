import numpy as np
import cv2
import matplotlib.pyplot as plt

def get_gaussian_kernel(ksize, sigma):
    center=ksize//2
    x=np.arange(-center,center+1)
    y=np.arange(-center,center+1)
    X,Y=np.meshgrid(x,y)
    #二维高斯公式
    kernel=np.exp(-(X**2+Y**2)/(2*sigma**2))
    return kernel/np.sum(kernel)
#测试参数
params=[(7,3.0), (11,5.0), (15,8.0)]

fig,ax=plt.subplots(3,3,figsize=(12,12))

for i,(ksize,sigma) in enumerate(params):
    #手动生成
    k_manual=get_gaussian_kernel(ksize,sigma)
    #OpenCV生成
    kernel_1d=cv2.getGaussianKernel(ksize,sigma)
    k_cv=kernel_1d @ kernel_1d.T
    
    #计算误差
    err=np.max(np.abs(k_manual-k_cv))
    
    print(f"\n--- Kernel: {ksize}x{ksize}, Sigma: {sigma} ---")
    print("Manual:\n", np.round(k_manual,5))
    print("OpenCV:\n", np.round(k_cv,5))
    print("Max Error:", err)
    
    #绘图
    ax[i,0].imshow(k_manual,cmap="viridis")
    ax[i,0].set_title(f"Manual {ksize}x{ksize} s={sigma}")
    
    ax[i,1].imshow(k_cv,cmap="viridis")
    ax[i,1].set_title(f"OpenCV {ksize}x{ksize} s={sigma}")
    
    ax[i,2].imshow(np.abs(k_manual-k_cv),cmap="hot")
    ax[i,2].set_title("Abs Error")

plt.tight_layout()
plt.savefig("gaussian_comparison.png",dpi=200)
plt.show()
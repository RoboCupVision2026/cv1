#高斯滤波函数的可视化
import numpy as np
import matplotlib.pyplot as plt
from gaussian_k import gaussian_kernel
import os

def visualize_kernel(size,sigma):

    kernel = gaussian_kernel(size,sigma)

    center = size // 2
    x = np.arange(-center, center + 1)
    y = np.arange(-center, center + 1)
    X, Y = np.meshgrid(x, y)

    #画图

    #1.热力图
    fig = plt.figure(figsize=(12,5))

    ax1 = fig.add_subplot(1,2,1)
    im = ax1.imshow(kernel,cmap="jet")#配色

    ax1.set_title(f"gaussian kernel result({size}*{size})")
    ax1.set_xlabel("c")
    ax1.set_ylabel("r")

    fig.colorbar(im,ax = ax1)

    for i in range(size):
        for j in range(size):
            ax1.text(j,i,f"{kernel[i,j]:.4f}",ha="center",va="center",color="white",fontsize=8)

    #2.曲面图
    ax2 = fig.add_subplot(1,2,2,projection="3d")

    ax2.plot_surface(X,Y,kernel,cmap = "jet")

    ax2.set_title(f"gaussian kernel result(sigma={sigma})")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Weight")

    os.makedirs("results",exist_ok = True)
    plt.savefig(
        f"results/kernel_{size}_{sigma}.png", dpi = 300,bbox_inches="tight"
    )
    

if __name__=="__main__":
    examples = [(3,0.5),(5,1.0),(7,2.0)]
    for size,sigma in examples:
        visualize_kernel(size,sigma)


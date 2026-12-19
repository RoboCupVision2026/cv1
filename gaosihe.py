import math
import pathlib
import cv2
import matplotlib
import numpy
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def gaussian_kernel(size,sigma):
    radius=size//2
    kernel=numpy.zeros((size,size),dtype=numpy.float64)
    for row in range(size):
        y=(row-radius)/sigma
        for col in range(size):
            x=(col-radius)/sigma
            kernel[row,col]=math.exp(-0.5*(x*x+y*y))
    return kernel/kernel.sum()

def opencv_reference(size,sigma):
    g=cv2.getGaussianKernel(size, sigma, cv2.CV_64F)
    return g@g.T

cases=[(3,0.8),(5,1.5),(7,2.0)]
comparisons=[]
for size,sigma in cases:
    manual = gaussian_kernel(size, sigma)
    reference = opencv_reference(size, sigma)
    wucha = numpy.max(numpy.abs(manual - reference))
    print(f"{size} x {size}, sigma={sigma:g}: "
        f"sum={manual.sum():.6f}, wucha={wucha:.3e}")
    comparisons.append((manual, reference, sigma))
print("\n第一组手写核如下")
print(numpy.array2string(comparisons[0][0],precision=6))
zui_max=max(float(kernel.max())
for manual, reference, _ in comparisons
for kernel in (manual, reference))
fig,axes=plt.subplots(2,len(comparisons),squeeze=False,figsize=(3.5*len(comparisons)+0.9,6.5),layout="constrained")
fig.suptitle("gaussian kernels comparisons",fontsize=17)
for col, (manual, reference, sigma) in enumerate(comparisons):
    size=manual.shape[0]
    radius=size//2
    for row,(label,kernel)in enumerate([("Manual",manual),("opencv",reference)]):
        ax=axes[row,col]
        image=ax.imshow(kernel, cmap="viridis", interpolation="nearest",vmin=0,vmax=zui_max,extent=(-radius-0.5,radius+0.5,radius+0.5,-radius-0.5))
        ax.set_title(rf"{label}|{size}*{size},sigma={sigma:g}")
        step = max(1,(radius+3)//4)
        ticks = range(-(radius//step)*step,radius+1,step)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("x (column offset)")
        ax.set_ylabel("y (row offset)")
fig.colorbar(image, ax=axes, shrink=0.85)
output=pathlib.Path(__file__).resolve().with_name("guassian kernel comparison.png")
fig.savefig(output,dpi=160)
plt.close(fig)
print(f"\n结果图保存到了：{output}")
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

plt.rcParams["font.family"]=["DejaVu Sans","Noto Sans CJK SC"]
CONFIGURATIONS=[(5,0.5),(9,2.0),(13,6.0)]

def gaussian(size,variance):
    radius=size//2
    coordinates=np.arange(-radius,radius+1,dtype=np.float64)
    x,y=np.meshgrid(coordinates,coordinates)
    weights=np.exp(-(x**2+y**2)/(2*variance))
    return weights/weights.sum()

def opencv_gaussian(size, variance):
    column=cv2.getGaussianKernel(size,np.sqrt(variance),cv2.CV_64F)
    return column@column.T

def image(image_path,kernels,output):
    image=cv2.imread(str(image_path),cv2.IMREAD_COLOR)
    source=image.astype(np.float64)
    border=cv2.BORDER_REFLECT_101
    fig,axes=plt.subplots(len(kernels),4,figsize=(12, 8),layout="constrained")
    fig.suptitle("高斯滤波对比")
    for axis,title in zip(axes[0],("原图","手算核滤波","OpenCV GaussianBlur","像素绝对差")):
        axis.set_title(title)

    for row,(size,variance,kernel) in zip(axes,kernels):
        manual=cv2.filter2D(source,cv2.CV_64F,kernel,borderType=border)
        sigma=np.sqrt(variance)
        opencv=cv2.GaussianBlur(source,(size,size),sigmaX=sigma,sigmaY=sigma,borderType=border)
        difference=np.abs(manual-opencv).max(axis=2)
        print(f"{size}×{size}  方差 {variance:g}  最大像素差 {difference.max():.3e}")

        for axis,bgr in zip(row[:3],(image,manual,opencv)):
            rgb=np.rint(bgr[...,::-1]).astype(np.uint8)
            axis.imshow(rgb)
        errors=row[3].imshow(difference,cmap="magma",vmin=0)
        fig.colorbar(errors,ax=row[3],shrink=0.8,format="%.1e")
        for axis in row:
            axis.set(xticks=[],yticks=[])
        row[0].set_ylabel(f"{size}×{size}\nσ²={variance:g}")

    fig.savefig(output, dpi=200)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description="比较手算和OpenCV生成的二维高斯滤波核。")
    parser.add_argument("--image",type=Path,default=Path.home()/"下载"/"lena.jpg")
    parser.add_argument("--image-output",type=Path)
    args=parser.parse_args()

    kernels=[]
    for size,variance in CONFIGURATIONS:
        manual=gaussian(size,variance)
        opencv=opencv_gaussian(size,variance)
        error_max=np.abs(manual-opencv).max()
        print(f"{size}×{size}  方差 {variance:g}  核权重最大差 {error_max:.3e}")
        kernels.append((size,variance,manual))

    output = args.image_output or Path(__file__).with_name(f"gaussian_{args.image.stem}.png")
    image(args.image,kernels,output)
    print(f"图像滤波对比图已保存到{output.resolve()}")

if __name__ == "__main__":
    main()
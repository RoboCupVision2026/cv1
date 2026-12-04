import argparse
from pathlib import Path
import matplotlib
import numpy as np
from PIL import Image
matplotlib.use("Agg")
from matplotlib import pyplot as plt

KERNEL_SIZES=(3,9,21)
SIGMAS=(0.8,2.0,4.0)

def gaussian_kernel(size:int,sigma:float)->np.ndarray:
    radius=size//2
    coordinates=np.arange(-radius,radius+1,dtype=np.float64)
    scaled=coordinates/sigma
    weights=np.exp(-0.5*(scaled[:,None]**2+scaled[None,:]**2))
    return weights/weights.sum()

def convolve_rgb(image:np.ndarray,kernel:np.ndarray)->np.ndarray:
    height,width,_ =image.shape
    radius=kernel.shape[0] // 2
    padded=np.pad(image.astype(np.float64),((radius,radius),(radius,radius),(0,0)),mode="reflect",)
    result=np.zeros(image.shape,dtype=np.float64)
    flipped_kernel=kernel[::-1,::-1]
    for row,kernel_row in enumerate(flipped_kernel):
        for col,weight in enumerate(kernel_row):
            result+=weight*padded[row:row+height,col:col+width]
    return result

def draw_comparison(original:np.ndarray,blurred:dict,output:Path)->None:
    plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","Microsoft YaHei","PingFang SC","DejaVu Sans",]
    figure=plt.figure(figsize=(11.6,8),facecolor="white")
    original_axis=figure.add_axes((0.035,0.035,0.235,0.88))
    original_axis.imshow(original,interpolation="nearest")
    original_axis.set_axis_off()
    original_axis.set_title("原图",fontsize=15,pad=9)
    grid=figure.add_gridspec(3,3,left=0.345,right=0.975,bottom=0.035,top=0.915,wspace=0.05,hspace=0.06,)
    for row,size in enumerate(KERNEL_SIZES):
        for col,sigma in enumerate(SIGMAS):
            axis=figure.add_subplot(grid[row,col])
            axis.imshow(blurred[size,sigma],interpolation="nearest")
            axis.set_axis_off()
            if row==0:
                axis.set_title(f"σ = {sigma:.1f}",fontsize=15,pad=9)
            if col==0:
                axis.text(-0.075,0.5,f"{size} × {size}",transform=axis.transAxes,ha="right",va="center",fontsize=12,)
    figure.savefig(output,dpi=160)
    plt.close(figure)

def main()->None:
    parser=argparse.ArgumentParser(description="不同高斯核进行高斯模糊的对比")
    parser.add_argument("input",type=Path,nargs="?",default=Path("/home/tianyi/下载/lena.jpg"))
    parser.add_argument("--output","-o",type=Path,default=Path(__file__).with_name("gaussian_comparison.png"),)
    args=parser.parse_args()
    with Image.open(args.input) as source:
        original=np.array(source.convert("RGB"))
    blurred={}
    for size in KERNEL_SIZES:
        for sigma in SIGMAS:
            filtered=convolve_rgb(original,gaussian_kernel(size,sigma))
            blurred[size,sigma]=np.rint(filtered).astype(np.uint8)
    draw_comparison(original,blurred,args.output)

if __name__=="__main__":
    main()
import cv2
import math
import numpy as np

def generate_gaussian(k,sigma):
    kenerel=[[0.0]*k for _ in range(k)]
    total=0
    for i in range(k):
        for j in range(k):
            y=i-k//2
            x=j-k//2
            kenerel[i][j]=math.exp(-(x**2+y**2)/(2*sigma*sigma))
            total=total+kenerel[i][j]
    for i in range(k):
        for j in range(k):
            kenerel[i][j]=kenerel[i][j]/total
    print(f"{total=}")
    print(f'{k=} , {sigma=}')
    return kenerel
if __name__=="main":
    kenerel1=generate_gaussian(3,0.01)
    print(kenerel1)
    print()
    kenerel2=generate_gaussian(3,0.5)
    print(kenerel2)
    print()
    kenerel3=generate_gaussian(3,2.0)
    print(kenerel3)
    kenerel4=generate_gaussian(k=7,sigma=1.4)
    for i in range(7):
        print(kenerel4[i])
    # total = sum(sum(row) for row in kernel)
    # print(f"总和 = {total:.4f}")
    # kernel = [[v / total for v in row] for row in kernel]

#这一步主要是用于 初步理解高斯函数和高斯滤波核的作用及实现原理+简单实现一个3*3的不同标准差的高斯滤波核




#change to use numpy:
def gen_gau(k,sigma):
    r=k//2
    y,x=np.mgrid[-r:r+1:1,-r:r+1:1] #注意区间是左开右闭，返回行号和列号，但x，y分别是距离
    #or:
    #y=np.arange(-r,r+1,dtype=np.float64)
    #x=np.arange(-r,r+1,dtype=np.float64)
    #y=y[:,None]
    #x=x[None,:]
    kenerel=np.exp(-(x**2+y**2)/(2*sigma*sigma))
    kenerel=kenerel/kenerel.sum()
    print(f'total_mine={kenerel.sum()}')
    return kenerel

# compare with opencv:
def opencv_gen(k,sigma):
    kenerel_1=cv2.getGaussianKernel(k,sigma).ravel()
    kenerel_2=np.outer(kenerel_1,kenerel_1)
    print(f'total_opencv={kenerel_2.sum()}')
    return kenerel_2

for k,sigma in [(3,0.5),(7,1.4),(15,3.0)]:
    mine=gen_gau(k,sigma)
    open_cv=opencv_gen(k,sigma)
    print(f'k={k:<2}| sigma={sigma:<4}| shape={mine.shape}| mine_sum_of_kenerel={mine.sum():.10f}| difference_max={np.abs(mine-open_cv).max():.3e}| difference_average={np.abs(mine-open_cv).mean()}')
    print()





#用matplotlib可视化：
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os 
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.dirname(HERE)
os.makedirs(os.path.join(HERE,"outputs"),exist_ok=True)

plt.rcParams["font.sans-serif"]=["Noto Sans CJK JP","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False

def generate_x_y(k):
    r=k//2
    yy,xx=np.mgrid[-r:r+1:1,-r:r+1:1]
    return xx,yy

for num,(k,sigma) in enumerate([(3,0.5),(7,1.4),(15,3.0)]):
    mines=gen_gau(k,sigma)
    open_cvs=opencv_gen(k,sigma)
    xx,yy=generate_x_y(k)
    fig=plt.figure(figsize=(5,4))
    ax=fig.add_subplot(111,projection="3d")
    ax.plot_surface(xx,yy,mines,cmap="viridis",edgecolor="k",linewidth=0.3,shade=False)
    ax.set_title(f"手写高斯核{k=},{sigma=}")
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('权重')

    fig.tight_layout()
    fig.savefig(os.path.join(HERE,f"outputs/k{k}_sigma{sigma}_surface.png"),dpi=120)
    plt.close(fig)
    print(f"已保存到{os.path.join(HERE,'outputs')}中")
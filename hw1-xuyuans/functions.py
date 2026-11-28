import math
import numpy as np
import cv2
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

def opencv_gen(k,sigma):
    kenerel_1=cv2.getGaussianKernel(k,sigma).ravel()
    kenerel_2=np.outer(kenerel_1,kenerel_1)
    print(f'total_opencv={kenerel_2.sum()}')
    return kenerel_2

def generate_x_y(k):
    r=k//2
    yy,xx=np.mgrid[-r:r+1:1,-r:r+1:1]
    return xx,yy

def conv2d_same(img,kenerel):
    padding=kenerel.shape[0]//2
    ih,iw=img.shape
    kh,kw=kenerel.shape
    out=np.zeros((ih-2*padding,iw-2*padding),dtype=np.float64)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i,j]=(img[i:i+kh,j:j+kw]*kenerel).sum()
    return out

def padding_img(img,padding_size,value=0.0):
    h,w=img.shape[:2]
    out=np.full((h+2*padding_size,w+2*padding_size),value,dtype=np.float64)
    out[padding_size:h+padding_size,padding_size:w+padding_size]=img
    return out
# #初始个人编写复杂版
def reflect_padding(img,padding_size,value=None):
    out=np.full((img.shape[0]+padding_size*2,img.shape[1]+padding_size*2),0.0,dtype=np.float64)
    out[padding_size:padding_size+img.shape[0],padding_size:padding_size+img.shape[1]]=img
    if padding_size<=max(img.shape[0],img.shape[1]):
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                if i<padding_size:
                    if j<padding_size:
                        out[i,j]=out[padding_size*2-i,padding_size*2-j]
                    elif j>=padding_size+img.shape[1]:
                        out[i,j]=out[padding_size*2-i,(padding_size+img.shape[1]-1)*2-j]
                    else:
                        out[i,j]=out[padding_size*2-i,j]
                elif i>=padding_size+img.shape[0]:
                    if j<padding_size:
                        out[i,j]=out[(padding_size+img.shape[0]-1)*2-i,padding_size*2-j]
                    elif j>=padding_size+img.shape[1]:
                        out[i,j]=out[(padding_size+img.shape[0]-1)*2-i,(padding_size+img.shape[1]-1)*2-j]
                    else:
                        out[i,j]=out[(padding_size+img.shape[0]-1)*2-i,j]
                else:
                    if j<padding_size:
                        out[i,j]=out[i,padding_size*2-j]
                    elif j>=padding_size+img.shape[1]:
                        out[i,j]=out[i,(padding_size+img.shape[1]-1)*2-j]
    return out

#简化版：
def reflect_index(x, n):
    x = abs(x)
    if x >= n:
        x = 2 * n - 2 - x
    return x

def reflect_padding(img, padding_size,value=None):
    h, w = img.shape[:2]
    out = np.zeros((h + 2 * padding_size, w + 2 * padding_size), dtype=np.float64)
    for i in range(h + 2 * padding_size):
        for j in range(w + 2 * padding_size):
            out[i, j] = img[reflect_index(i - padding_size, h), reflect_index(j - padding_size, w)]
    return out

#去掉循环简化版：
def reflect_padding_fast(img, padding_size,value=None):
    h, w = img.shape[:2]

    iy = np.arange(-padding_size, h + padding_size)                  # [-1, 0, 1, 2, 3, 4, 5]
    iy = np.abs(iy)
    iy[iy >= h] = 2 * h - 2 - iy[iy >= h]      # [1, 0, 1, 2, 3, 4, 3]

    ix = np.arange(-padding_size, w + padding_size)
    ix = np.abs(ix)
    ix[ix >= w] = 2 * w - 2 - ix[ix >= w]

    return img[np.ix_(iy, ix)]#笛卡尔积

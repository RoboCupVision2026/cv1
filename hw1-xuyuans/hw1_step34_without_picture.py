import numpy as np
from functions import gen_gau
def padding_img(img,padding_size,value=0.0):
    h,w=img.shape[:2]
    out=np.full((h+2*padding_size,w+2*padding_size),value,dtype=np.float64)
    out[padding_size:h+padding_size,padding_size:w+padding_size]=img
    return out
# #初始个人编写复杂版
# def reflect_padding(img,padding_size,value=None):
#     out=np.full((img.shape[0]+padding_size*2,img.shape[1]+padding_size*2),0.0,dtype=np.float64)
#     out[padding_size:padding_size+img.shape[0],padding_size:padding_size+img.shape[1]]=img
#     if padding_size<=max(img.shape[0],img.shape[1]):
#         for i in range(out.shape[0]):
#             for j in range(out.shape[1]):
#                 if i<padding_size:
#                     if j<padding_size:
#                         out[i,j]=out[padding_size*2-i,padding_size*2-j]
#                     elif j>=padding_size+img.shape[1]:
#                         out[i,j]=out[padding_size*2-i,(padding_size+img.shape[1]-1)*2-j]
#                     else:
#                         out[i,j]=out[padding_size*2-i,j]
#                 elif i>=padding_size+img.shape[0]:
#                     if j<padding_size:
#                         out[i,j]=out[(padding_size+img.shape[0]-1)*2-i,padding_size*2-j]
#                     elif j>=padding_size+img.shape[1]:
#                         out[i,j]=out[(padding_size+img.shape[0]-1)*2-i,(padding_size+img.shape[1]-1)*2-j]
#                     else:
#                         out[i,j]=out[(padding_size+img.shape[0]-1)*2-i,j]
#                 else:
#                     if j<padding_size:
#                         out[i,j]=out[i,padding_size*2-j]
#                     elif j>=padding_size+img.shape[1]:
#                         out[i,j]=out[i,(padding_size+img.shape[1]-1)*2-j]
#     return out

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

def conv2d_same(img,kenerel):
    padding=kenerel.shape[0]//2
    ih,iw=img.shape
    kh,kw=kenerel.shape
    out=np.zeros((ih-2*padding,iw-2*padding),dtype=np.float64)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i,j]=(img[i:i+kh,j:j+kw]*kenerel).sum()
    return out

img=np.arange(25,dtype=np.float64).reshape(5,5)
kenerel=gen_gau(3,0.5)
img=reflect_padding_fast(img,padding_size=kenerel.shape[0]//2,value=0.0)
output=conv2d_same(img,kenerel)
print(img)
print(f'kenerel:\n{kenerel}\nshape={kenerel.shape}')
print(output)
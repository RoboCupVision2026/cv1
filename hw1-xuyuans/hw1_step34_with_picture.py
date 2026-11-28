import os
import numpy as np
import cv2
from functions import gen_gau,reflect_index,reflect_padding,reflect_padding_fast,padding_img,conv2d_same
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.dirname(HERE)
PICTURE=os.path.join(HERE,"pictures")
#处理图片：
img=cv2.imread(os.path.join(PICTURE,"my_milk_long.png"),cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileExistsError(f'读不到:{os.path.join(PICTURE,"my_milk_long.png")}')
h,w=img.shape[:2]
if w>400:
    scale=400/w
    img=cv2.resize(img,(400,int(h*scale)),interpolation=cv2.INTER_AREA)

imgf=img.astype(np.float64)
print(f"图像:{imgf.shape},范围：{imgf.min()},{imgf.max()}")

#滤波器出结果
k=gen_gau(k=100,sigma=25)
img1=reflect_padding_fast(imgf,padding_size=k.shape[0]//2,value=None)
img2=padding_img(imgf,padding_size=k.shape[0]//2,value=0.0)
output1=conv2d_same(img1,k)
output2=conv2d_same(img2,k)

#存图展示：
output1=np.clip(output1,0,255).astype(np.uint8)
output2=np.clip(output2,0,255).astype(np.uint8)
cv2.imwrite(os.path.join(PICTURE,"milk_long_output1.png"),output1)
cv2.imwrite(os.path.join(PICTURE,"milk_long_output2.png"),output2)
cv2.imwrite(os.path.join(PICTURE,"milk_long_just_padding1.png"),img1)
cv2.imwrite(os.path.join(PICTURE,"milk_long_just_padding2.png"),img2)
print("已保存")